"""Plan building/validation: chapters, chunks, scenes (spec §22 validation rules)."""
from __future__ import annotations


from .. import logs
from ..ids import chapter_id, chunk_id, scene_id

logger = logs.get_logger("pipeline.plans")

CHUNK_TARGET_S = 70.0
CHUNK_MIN_S = 20.0
CHUNK_MAX_S = 110.0


def transcript_summary(transcript: dict, limit: int = 60) -> dict:
    words = transcript.get("words") or []
    segments = transcript.get("segments") or []
    from collections import Counter
    stop = set("""a an and are as at be but by for from has have he her his i in is it
    its of on or she that the their them they this to was we were what when where which
    who will with you your it's that's don't can't isn't won't just about more most very
    also so if than then now only out over under again our us into up down off my me am""".split())
    counter: Counter = Counter()
    for w in words:
        word = str(w.get("word", "")).lower().strip(".,!?;:()\"'")
        if len(word) > 2 and word not in stop and word.isalpha():
            counter[word] += 1
    # even sampling across the WHOLE duration (first-60-only biases the end)
    if len(segments) > limit:
        step = len(segments) / limit
        sampled = [segments[int(i * step)] for i in range(limit)]
    else:
        sampled = segments
    return {
        "top_keywords": [w for w, _ in counter.most_common(20)],
        "word_count": len(words),
        "segment_count": len(segments),
        "sentences": [
            {"start": s.get("start"), "end": s.get("end"), "text": s.get("text")}
            for s in sampled
        ],
    }


def build_chapters(proj: dict, blueprint: dict, transcript: dict) -> list[dict]:
    """Convert blueprint chapter_arc into chapter records with word ranges."""
    words = transcript["words"]
    duration = transcript["duration"]
    arc = blueprint.get("chapter_arc") or []
    chapters: list[dict] = []
    for i, entry in enumerate(sorted(arc, key=lambda c: c.get("start_s", 0))):
        start = max(0.0, float(entry.get("start_s") or 0))
        end = min(duration, float(entry.get("end_s") or duration))
        if end <= start:
            continue
        ws = _word_at_or_after(words, start)
        we = _word_at_or_before(words, end)
        chapters.append({
            "id": chapter_id(i + 1),
            "index": i + 1,
            "title": str(entry.get("title") or f"Part {i + 1}"),
            "start_s": round(start, 3),
            "end_s": round(end, 3),
            "mood": str(entry.get("mood") or ""),
            "keywords": [str(k) for k in (entry.get("keywords") or [])],
            "word_start": ws, "word_end": we,
        })
    # fill any leading/trailing gap
    if chapters:
        if chapters[0]["word_start"] > 0:
            chapters[0]["word_start"] = 0
        if chapters[-1]["word_end"] < len(words) - 1:
            chapters[-1]["word_end"] = len(words) - 1
    # clamp chapter time spans to the actual word coverage (a chapter must
    # never end before the words it owns)
    for ch in chapters:
        ch["start_s"] = min(ch["start_s"], float(words[ch["word_start"]]["start"]))
        ch["end_s"] = max(ch["end_s"], float(words[ch["word_end"]]["end"]))
    if chapters:
        chapters[-1]["end_s"] = round(max(chapters[-1]["end_s"], duration), 3)

    # ---- pathological tiny chapters ---------------------------------
    # LLMs sometimes slice a short narration into many 4-5s chapters;
    # every chapter spawns chunks and each chunk costs ~6 LLM calls
    # (no-useless-calls: a 30s video must not cost 42). Merge chapters
    # whose starts are < MIN_CHAPTER_S apart — deterministic, and real
    # long-form videos (30s+ apart) are untouched.
    MIN_CHAPTER_S = 8.0
    if len(chapters) > 1:
        merged_chapters: list[dict] = []
        for ch in chapters:
            ch_span = ch["end_s"] - ch["start_s"]
            # merge only PATHOLOGICALLY TINY chapters that sit right next
            # to the previous one: a <8s pause between two long chapters
            # is normal structure and must be preserved
            if (merged_chapters
                    and (ch["start_s"] - merged_chapters[-1]["end_s"]) < MIN_CHAPTER_S
                    and ch_span < MIN_CHAPTER_S * 2):
                m = merged_chapters[-1]
                m["end_s"] = ch["end_s"]
                m["word_end"] = ch["word_end"]
                m["title"] = str(m.get("title") or "Part").strip()
                m["keywords"] = list(dict.fromkeys(m["keywords"] + ch["keywords"]))[:12]
                if ch.get("mood") and not m.get("mood"):
                    m["mood"] = ch["mood"]
                continue
            merged_chapters.append(ch)
        for i, ch in enumerate(merged_chapters):
            ch["id"] = chapter_id(i + 1)
            ch["index"] = i + 1
        chapters = merged_chapters

    if not chapters:
        chapters = [{
            "id": chapter_id(1), "index": 1, "title": "Full Video",
            "start_s": 0.0, "end_s": duration, "mood": "",
            "keywords": [], "word_start": 0, "word_end": max(0, len(words) - 1),
        }]
    return chapters


def build_chunks(chapters: list[dict], transcript: dict) -> list[dict]:
    """Split chapters into bounded chunks — OPTIMAL boundaries by dynamic
    programming.

    Cost of a chunk [i..j]:
      C(i,j) = ((dur - TARGET) / 40)^2            — duration deviance
             + split_penalty(j)                    — cutting a breath pause
    split_penalty(j) rewards boundaries that land in a PAUSE (the narrator
    breathes there — an acoustically natural cut) and penalizes cuts that
    slice between tightly-packed words. The DP minimizes total cost over
    the chapter with a bounded lookahead (O(n·window))."""
    words = transcript["words"]
    chunks: list[dict] = []
    TARGET = CHUNK_TARGET_S
    MIN_WORDS = 8
    # The lookahead must exceed the TARGET chunk length in words, or the
    # DP degenerates into minimum-size chunks. Words per second ≈ 2.5 →
    # 70s ≈ 175 words; 240 words (~96s) leaves slack for slow narration.
    LOOKAHEAD = 240          # max words ahead to consider a boundary

    for ch in chapters:
        ws, we = ch["word_start"], ch["word_end"]
        n = we - ws + 1
        if n <= 0:
            continue

        def gap_before(i: int) -> float:
            """Pause before word i (relative to the previous word)."""
            if i <= ws:
                return 0.3            # chapter start: free breath point
            return float(words[i]["start"]) - float(words[i - 1]["end"])

        def cost(i: int, j: int) -> float:
            """Chunk covering words i..j (absolute indices)."""
            dur = float(words[j]["end"]) - float(words[i]["start"])
            if dur < CHUNK_MIN_S or dur > CHUNK_MAX_S:
                return 1e6
            dev = ((dur - TARGET) / 40.0) ** 2
            gap = gap_before(i)
            split = 0.0 if gap >= 0.18 else (0.18 - gap) * 3.0
            # tiny trailing-chunk guard (prefer swallowing the rest)
            if we - j < MIN_WORDS and j != we:
                return 1e6
            return dev + split

        # DP over words [ws..we]; dp[j] = min cost ending a chunk at j
        INF = float("inf")
        dp = [INF] * (we + 2)
        prev = [-1] * (we + 2)
        dp[ws - 1] = 0.0
        for i in range(ws, we + 1):
            best = dp[i - 1]          # cost of chunks ending before i
            if best >= 1e9:
                continue
            for j in range(i + MIN_WORDS - 1, min(we, i + LOOKAHEAD) + 1):
                c = cost(i, j)
                if c >= 1e6:
                    continue
                total = best + c
                if total < dp[j]:
                    dp[j] = total
                    prev[j] = i - 1   # previous boundary word index

        # traceback
        boundaries: list[int] = []
        j = we
        while j >= ws:
            boundaries.append(j)
            pj = prev[j]
            if pj < ws - 1 or pj == -1:
                break
            j = pj
        boundaries = boundaries[::-1]

        c_idx = 0
        start_w = ws
        for end_w in boundaries:
            if end_w < start_w:
                end_w = start_w + MIN_WORDS - 1
                if end_w > we:
                    end_w = we
            cid = chunk_id(ch["index"], c_idx)
            chunks.append({
                "id": cid,
                "chapter_id": ch["id"],
                "chapter_index": ch["index"],
                "chapter_title": ch["title"],
                "index": c_idx,
                "word_start": start_w,
                "word_end": end_w,
                "start_s": round(float(words[start_w]["start"]), 3),
                "end_s": round(float(words[end_w]["end"]), 3),
                "status": "pending",
                "scenes": [],
                "timeline": None,
                "audio": None,
            })
            c_idx += 1
            start_w = end_w + 1
            if start_w > we:
                break
        # safety: anything uncovered (DP corner case) → one final chunk
        if start_w <= we:
            cid = chunk_id(ch["index"], c_idx)
            chunks.append({
                "id": cid, "chapter_id": ch["id"], "chapter_index": ch["index"],
                "chapter_title": ch["title"], "index": c_idx,
                "word_start": start_w, "word_end": we,
                "start_s": round(float(words[start_w]["start"]), 3),
                "end_s": round(float(words[we]["end"]), 3),
                "status": "pending", "scenes": [], "timeline": None, "audio": None,
            })
    return chunks


def fill_scene_gaps(chunk: dict, scenes: list[dict]) -> list[dict]:
    """Deterministic gap-fill so every word in the chunk is covered."""
    words_total = chunk["word_end"] - chunk["word_start"] + 1
    covered = [False] * words_total
    for sc in scenes:
        lo = max(0, sc["word_start"] - chunk["word_start"])
        hi = min(words_total - 1, sc["word_end"] - chunk["word_start"])
        for i in range(lo, hi + 1):
            covered[i] = True
    filled = list(scenes)
    idx = len(filled)
    i = 0
    while i < words_total:
        if covered[i]:
            i += 1
            continue
        j = i
        while j < words_total and not covered[j]:
            j += 1
        filled.append({
            "id": scene_id(chunk["id"], idx),
            "chunk_id": chunk["id"],
            "index": idx,
            "intent": "Bridge visual for narration continuity",
            "visual_subject": "",
            "keywords": [chunk.get("theme", "")] if chunk.get("theme") else ["ambient"],
            "style": chunk.get("style", "cinematic"),
            "min_duration": 3.0,
            "max_duration": 14.0,
            "word_start": chunk["word_start"] + i,
            "word_end": chunk["word_start"] + j - 1,
            "transition_in": "cut",
            "notes": "deterministic gap fill",
        })
        for k in range(i, j):
            covered[k] = True
        idx += 1
        i = j
    return sorted(filled, key=lambda s: s["word_start"])


def _word_at_or_after(words: list[dict], t: float) -> int:
    for i, w in enumerate(words):
        if float(w.get("start", 0)) >= t:
            return i
    return max(0, len(words) - 1)


def _word_at_or_before(words: list[dict], t: float, lo: int = 0) -> int:
    best = lo
    for i in range(lo, len(words)):
        if float(words[i].get("start", 0)) <= t:
            best = i
        else:
            break
    return best


def validate_scenes(chunk: dict, scenes: list[dict], word_count: int) -> list[str]:
    """Coverage/range validation for a chunk's scene plan."""
    errors: list[str] = []
    words_total = chunk["word_end"] - chunk["word_start"] + 1
    covered = [False] * words_total
    for sc in scenes:
        ws, we = int(sc.get("word_start", 0)), int(sc.get("word_end", 0))
        if we < ws:
            errors.append(f"scene {sc.get('id')}: word_end < word_start")
            continue
        if ws < chunk["word_start"] or we > chunk["word_end"]:
            errors.append(f"scene {sc.get('id')}: word range [{ws},{we}] outside chunk")
        lo = max(0, ws - chunk["word_start"])
        hi = min(words_total - 1, we - chunk["word_start"])
        for i in range(lo, hi + 1):
            covered[i] = True
    if not all(covered):
        missing = [i for i, c in enumerate(covered) if not c]
        errors.append(f"{len(missing)} words uncovered: {missing[:10]}")
    return errors
