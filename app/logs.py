"""Logging with secret redaction.

API keys and other secrets must never reach log files, the journal or
the UI. Redaction is applied at the logging formatter level plus a
helper used by every place that echoes external text.
"""
from __future__ import annotations

import logging
import re
import threading

_SECRET_PATTERNS = [
    re.compile(r"(?:sk-[A-Za-z0-9_\-]{6,})", re.I),                  # openai-style; never capture the secret
    re.compile(r"(api[_-]?key[\"'=:\s]+)([A-Za-z0-9_\-\.]{8,})", re.I),
    re.compile(r"(authorization[\"'=:\s]+bearer\s+)([A-Za-z0-9_\-\.]+)", re.I),
    re.compile(r"(x-api-key[\"'=:\s]+)([A-Za-z0-9_\-\.]{8,})", re.I),
]

_known_secrets: list[str] = []
_lock = threading.Lock()


def register_secret(value: str | None) -> None:
    """Register a live secret so it is redacted from every log line."""
    if not value or len(value) < 6:
        return
    with _lock:
        if value not in _known_secrets:
            _known_secrets.append(value)


def unregister_secret(value: str | None) -> None:
    if not value:
        return
    with _lock:
        if value in _known_secrets:
            _known_secrets.remove(value)


def redact(text: str) -> str:
    if not text:
        return text
    try:
        for secret in list(_known_secrets):
            text = text.replace(secret, "***REDACTED***")
        for pat in _SECRET_PATTERNS:
            text = pat.sub(lambda m: m.group(1) + "***REDACTED***" if m.lastindex else "***REDACTED***", text)
    except Exception:
        # Fail CLOSED. `pass` here returned the half-processed original, so a
        # failing pattern wrote the live secret to the log - the exact thing
        # this module exists to prevent. Losing one log line is recoverable;
        # a key in the journal is not.
        return "***REDACTED (redaction failed)***"
    return text


class RedactingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        msg = super().format(record)
        try:
            return redact(msg)
        except Exception:
            # Never fall back to the original message: it may contain a live API key.
            return "***REDACTED (redaction failed)***"


_ROOT = logging.getLogger("project_yt")
_ROOT.setLevel(logging.INFO)
_ROOT.propagate = False
_configured = False


def configure(level: int = logging.INFO, log_file: str | None = None) -> logging.Logger:
    global _configured
    if _configured:
        return _ROOT
    _configured = True
    fmt = RedactingFormatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    handler: logging.Handler = logging.StreamHandler()
    handler.setFormatter(fmt)
    _ROOT.addHandler(handler)
    if log_file:
        try:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            _ROOT.addHandler(fh)
        except OSError:
            pass
    _ROOT.setLevel(level)
    return _ROOT


def get_logger(name: str) -> logging.Logger:
    return _ROOT.getChild(name)
