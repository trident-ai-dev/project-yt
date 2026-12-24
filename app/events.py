"""Event bus + persistent journal.

Structured live events power the UI (SSE) while the persistent project
state remains authoritative. The journal gives projects an activity
history that survives restarts.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from . import logs
from .paths import events_path

logger = logs.get_logger("events")

JOURNAL_MAX_LINES = 6000
# Keep each append and its optional compaction as one critical section so a
# concurrent event cannot be overwritten by a stale compaction snapshot.
_JOURNAL_LOCK = threading.RLock()


@dataclass
class Event:
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    project_id: str | None = None
    ts: float = 0.0
    seq: int = 0

    def to_dict(self) -> dict:
        return {
            "seq": self.seq,
            "ts": round(self.ts, 3),
            "type": self.type,
            "project_id": self.project_id,
            "data": self.data,
        }


class EventBus:
    """Thread-safe pub/sub. SSE clients attach plain queues and drain them."""

    def __init__(self) -> None:
        self._subs: list[queue.Queue] = []
        self._lock = threading.Lock()
        self._seq = 0

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=2000)
        with self._lock:
            self._subs.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            try:
                self._subs.remove(q)
            except ValueError:
                pass

    def emit(
        self,
        type_: str,
        data: dict[str, Any] | None = None,
        project_id: str | None = None,
    ) -> Event:
        with self._lock:
            self._seq += 1
            seq = self._seq
        ev = Event(type=type_, data=data or {}, project_id=project_id, ts=time.time(), seq=seq)
        payload = json.dumps(ev.to_dict(), ensure_ascii=False, default=str)
        if project_id:
            _journal_append(project_id, ev)
        dead: list[queue.Queue] = []
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    dead.append(q)
            except Exception:
                dead.append(q)
        for q in dead:
            self.unsubscribe(q)
        return ev


def _journal_append(project_id: str, ev: Event) -> None:
    """Append event to the project journal (bounded size, atomic-ish)."""
    try:
        path = events_path(project_id)
        if not path.parent.exists():
            return
        line = json.dumps(ev.to_dict(), ensure_ascii=False, default=str) + "\n"
        with _JOURNAL_LOCK:
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line)
            # periodic compaction to bound journal size
            if ev.seq % 200 == 0:
                _compact_journal(path)
    except OSError:
        pass


def _compact_journal(path) -> None:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        if len(lines) > JOURNAL_MAX_LINES:
            with open(path, "w", encoding="utf-8") as fh:
                fh.writelines(lines[-JOURNAL_MAX_LINES:])
    except OSError:
        pass


def read_journal(project_id: str, limit: int = 200) -> list[dict]:
    try:
        path = events_path(project_id)
        if not path.exists():
            return []
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        out = []
        for line in lines[-limit:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out
    except OSError:
        return []


# singleton bus for the whole application
bus = EventBus()
