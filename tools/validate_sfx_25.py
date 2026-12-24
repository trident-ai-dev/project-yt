#!/usr/bin/env python3
"""Live regression gate for Project YT SFX retrieval.

Every query must produce a real, semantically relevant audio candidate through
RetrievalDirector + choose_audio. Synthetic/offline candidates are rejected.
"""
from __future__ import annotations
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ytv2 import media, retrieval

QUERIES = [
    "door creak sound effect",
    "wooden door knock sound effect",
    "distant footsteps walking sound effect",
    "old telephone ring sound effect",
    "whisper breathing horror sound effect",
    "eerie wind sound effect",
    "window creak sound effect",
    "wooden stairs creak sound effect",
    "mirror glass chime sound effect",
    "heartbeat pounding sound effect",
    "old clock ticking sound effect",
    "light switch click sound effect",
    "electrical buzz sound effect",
    "radio static interference sound effect",
    "television static sound effect",
    "heavy rain sound effect",
    "thunder rumble sound effect",
    "metal clang sound effect",
    "chain rattle sound effect",
    "key turning lock sound effect",
    "water dripping sound effect",
    "floorboard creak sound effect",
    "camera shutter click sound effect",
    "chair scrape sound effect",
    "fabric rustle sound effect",
]


def run_one(query: str) -> tuple[str, bool, str, str, float | None, int, float]:
    started = time.monotonic()
    candidates = retrieval.search(query, "sfx", 10, style="horror")
    pick = media.choose_audio(
        candidates, 1.2, set(), False, "horror",
        allow_reuse=True, requested_query=query,
    )
    ok = bool(pick) and not bool(pick.get("synthetic"))
    return (
        query, ok,
        str(pick.get("source") or "") if pick else "",
        str(pick.get("title") or "") if pick else "",
        float(pick.get("sfx_match_score")) if pick and pick.get("sfx_match_score") is not None else None,
        len(candidates), round(time.monotonic() - started, 2),
    )


def main() -> int:
    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run_one, q): q for q in QUERIES}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            q, ok, src, title, score, count, elapsed = result
            print(
                f"{'PASS' if ok else 'FAIL'} | {q} | {src} | "
                f"{title[:120]} | score={score} | candidates={count} | {elapsed}s",
                flush=True,
            )
    passed = sum(1 for result in results if result[1])
    print(f"SUMMARY {passed}/{len(QUERIES)} PASSED", flush=True)
    return 0 if passed == len(QUERIES) else 1


if __name__ == "__main__":
    sys.exit(main())
