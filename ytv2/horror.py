from __future__ import annotations
import math
import re

from . import llm

MOTIFS = (
    ("door", ("door", "knock", "knocking", "entry", "entrance")),
    ("mirror", ("mirror", "reflection", "reflect", "bathroom")),
    ("hallway", ("hallway", "corridor", "passage")),
    ("window", ("window", "curtain", "outside")),
    ("stairs", ("stairs", "staircase", "basement")),
    ("shadow", ("shadow", "silhouette", "figure", "shape")),
    ("phone", ("phone", "ring", "notification", "call")),
    ("clock", ("clock", "time", "minute", "watch")),
    ("room", ("bedroom", "kitchen", "room", "house")),
)
CALM = ("safe", "normal", "calm", "relaxed", "nothing", "fine", "returned")
UNEASE = ("strange", "odd", "wrong", "noticed", "watched", "felt", "uneasy",
          "silent", "whisper", "breathing", "shadow")
ANTICIPATION = ("approach", "approaching", "footsteps", "knock", "turn",
                "waiting", "hear", "heard", "behind", "door")
ESCALATION = ("running", "chase", "closer", "faster", "scream", "screamed",
              "panic", "escape", "suddenly", "attacked", "trapped")
REVEAL = ("appeared", "revealed", "saw", "figure", "face", "standing",
          "there was", "behind me", "looked back")
AFTERMATH = ("gone", "disappeared", "after", "afterward", "afterwards", "following",
             "silence", "stopped", "empty", "quiet", "morning", "later", "never again")
def is_horror(style: object) -> bool:
    s = str(style or "").strip().lower()
    return s in {"horror", "scary", "spooky", "creepy", "thriller", "paranormal"} or "horror" in s

def _words(text: str) -> set[str]:
    return {x for x in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(x) > 2}

def _scene_text(scene: dict, transcript: dict) -> str:
    bits = [scene.get("intent", "")]
    for v in scene.get("visuals") or []:
        bits.extend([v.get("query", ""), v.get("shot_intent", "")])
    a, b = float(scene.get("start", 0)), float(scene.get("end", 0))
    for seg in transcript.get("segments", []):
        if float(seg.get("end", 0)) > a and float(seg.get("start", 0)) < b:
            bits.append(seg.get("text", ""))
    return " ".join(str(x) for x in bits if x)

def _contains(text: str, terms: tuple[str, ...]) -> int:
    low = str(text).lower()
    return sum(1 for t in terms if re.search(r"\b" + re.escape(t) + r"\b", low))

def _motif(text: str) -> str:
    low = str(text).lower()
    scores = []
    for name, terms in MOTIFS:
        scores.append((sum(1 for t in terms if re.search(r"\b" + re.escape(t) + r"\b", low)), name))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return scores[0][1] if scores and scores[0][0] else "environment"

def _kind(i: int, n: int, text: str, explicit_beat: str = "") -> str:
    beat_map = {
        "hook": "hook", "grounding": "normal", "unease": "unease",
        "false_release": "false_release",
        "anomaly": "suspicion", "anticipation": "anticipation",
        "escalation": "escalation", "reveal": "reveal",
        "aftermath": "aftermath",
    }
    mapped = beat_map.get(str(explicit_beat or "").strip().lower())
    if mapped:
        return mapped
    low = str(text).lower()
    if _contains(low, AFTERMATH) and i >= max(1, n - 2):
        return "aftermath"
    if _contains(low, REVEAL) >= 1:
        return "reveal"
    if _contains(low, ESCALATION) >= 1:
        return "escalation"
    if _contains(low, ANTICIPATION) >= 1:
        return "anticipation"
    if _contains(low, UNEASE) >= 1:
        return "suspicion"
    if _contains(low, CALM) >= 1:
        return "false_release"
    frac = i / max(1, n - 1)
    if frac < 0.16:
        return "normal"
    if frac < 0.36:
        return "unease"
    if frac < 0.62:
        return "suspicion"
    if frac < 0.78:
        return "anticipation"
    if frac < 0.91:
        return "escalation"
    return "aftermath"

def _tension(kind: str, i: int, n: int) -> float:
    base = {
        "normal": .18, "hook": .56, "unease": .35, "suspicion": .48, "anticipation": .64,
        "false_release": .22, "escalation": .82, "reveal": .95, "aftermath": .30,
    }.get(kind, .40)
    wobble = 0.06 * math.sin((i + 1) * 1.7)
    return round(max(0.08, min(1.0, base + wobble)), 3)

def _motion(kind: str, tension: float) -> str:
    # Camera motion is deliberately disabled at the planning layer. The old
    # synthetic pan/handheld curves were deterministic, but they could create
    # visible zig-zag motion on otherwise steady stock footage. Suspense now
    # comes from shot selection, timing, transitions, and sound instead.
    return "locked"

def _visibility(kind: str) -> str:
    return {
        "normal": "none", "hook": "hint", "unease": "hint", "suspicion": "hidden",
        "anticipation": "hidden", "false_release": "none",
        "escalation": "partial", "reveal": "partial", "aftermath": "none",
    }.get(kind, "hidden")

def _shot_suffix(kind: str, motif: str, visibility: str) -> tuple[str, str]:
    lead = {
        "normal": "ordinary lived-in",
        "hook": "unsettling opening detail",
        "unease": "quiet unsettling",
        "suspicion": "empty unsettling",
        "anticipation": "waiting tense",
        "false_release": "apparently safe",
        "escalation": "urgent unstable",
        "reveal": "partial silhouette",
        "aftermath": "empty aftermath",
    }.get(kind, "unsettling")
    v = {
        "none": "no threat visible",
        "hint": "subtle anomaly",
        "hidden": "threat unseen",
        "partial": "threat partly obscured",
    }[visibility]
    return f"{lead} {motif} {v} stock footage", f"{lead} {motif} {v}"

def search_variants(query: str, kind: str, motif: str, scene_kind: str,
                    visibility: str) -> list[str]:
    base = " ".join(str(query or "").split())
    base = re.sub(r"\b(stock footage|sound effect|background music)\b", "", base,
                  flags=re.I).strip()
    if kind != "video":
        return [base]
    a, b = _shot_suffix(scene_kind, motif, visibility)
    variants = [f"{base} {a}", f"{motif} {b} stock footage"]
    if visibility == "hidden":
        variants.append(f"empty {motif} shadow unseen threat stock footage")
    elif visibility == "partial":
        variants.append(f"{motif} partial silhouette shadow stock footage")
    else:
        variants.append(f"{motif} quiet night interior stock footage")
    out, seen = [], set()
    for q in variants:
        q = re.sub(r"\s+", " ", q).strip()[:180]
        if q and q.lower() not in seen:
            seen.add(q.lower())
            out.append(q)
    return out[:3]
def _music_regions(scene_rows: list[dict], duration: float) -> list[dict]:
    regions = []
    for s in scene_rows:
        h = s["horror"]
        regions.append({
            "start": round(float(s["start"]), 3),
            "end": round(float(s["end"]), 3),
            "enabled": bool(h["music_enabled"]),
            "gain_db": float(h["music_db"]),
            "intensity": float(h["tension"]),
        })
    if not regions:
        regions = [{"start": 0.0, "end": round(duration, 3),
                    "enabled": True, "gain_db": -28.0, "intensity": .2}]
    return regions

def _cue_time_from_transcript(scene: dict, text: str, cue_terms: tuple[str, ...],
                           segments: list[dict] | None) -> float | None:
    """Estimate the spoken-word timestamp for an SFX cue inside a scene.
    Whisper provides segment timestamps, so use the relative token position
    of the matching cue term rather than a fixed percentage of scene length.
    """
    if not segments:
        return None
    ss, se = float(scene.get("start", 0)), float(scene.get("end", 0))
    best = None
    for seg in segments:
        try:
            a, b = float(seg.get("start", 0)), float(seg.get("end", 0))
        except (TypeError, ValueError):
            continue
        if b <= ss or a >= se:
            continue
        words = re.findall(r"[a-z0-9']+", str(seg.get("text", "")).lower())
        if not words:
            continue
        hits = [i for i, w in enumerate(words)
                if any(w == t or w.startswith(t) for t in cue_terms)]
        if not hits:
            continue
        pos = hits[0]
        frac = (pos + 0.45) / max(1, len(words))
        stamp = a + max(0.0, min(1.0, frac)) * max(0.0, b - a)
        stamp = max(ss + 0.12, min(se - 0.12, stamp))
        # Prefer the earliest matching segment in this scene.
        if best is None or stamp < best:
            best = stamp
    return best


def _sfx_for_scene(scene: dict, text: str, kind: str, tension: float,
                   segments: list[dict] | None = None) -> list[dict]:
    """Return only the SFX cues authored by the whole-video LLM blueprint."""
    out = []
    for event in scene.get("sfx") or []:
        if not isinstance(event, dict):
            continue
        cue = dict(event)
        cue.setdefault("duration", 1.0)
        cue.setdefault("offset", 0.0)
        cue.setdefault("gain_db", -18.0)
        cue.setdefault("pan", 0.0)
        cue.setdefault("duck", 1.0)
        cue.setdefault("pre_roll", 0.0)
        cue.setdefault("role", "threat_cue")
        out.append(cue)
    return out

def _ambience_query(text: str) -> str:
    """Choose a real low-level environment bed that matches the actual setting."""
    low = str(text or "").lower()
    if re.search(r"\b(woods|woodland|forest|tree|trees|oak|cabin|lake|clearing)\b", low):
        return "quiet night forest ambience soft wind distant insects no voices"
    if re.search(r"\b(rain|storm|thunder|wet road)\b", low):
        return "soft distant rain wind ambience no thunder hits no voices"
    if re.search(r"\b(car|truck|highway|road|driveway|parking)\b", low):
        return "distant night roadside ambience soft air traffic bed no horns"
    if re.search(r"\b(ocean|beach|waves|shore)\b", low):
        return "quiet night ocean shore ambience low waves no voices"
    if re.search(r"\b(hospital|clinic|medical)\b", low):
        return "quiet hospital corridor room tone ambience distant ventilation"
    if re.search(r"\b(motel|hotel|lobby|room|hallway|house|apartment|door|stairs)\b", low):
        return "quiet indoor night room tone soft ventilation no voices"
    return "quiet low-level environmental room tone ambience no voices"

def build_plan(transcript: dict, blueprint: dict, duration: float,
               aspect: str = "16:9"):
    slow_burn_visuals = llm.is_long_form_visual_mode(duration)
    scenes = []
    source = list(blueprint.get("scenes") or [])
    segments = list(transcript.get("segments") or transcript.get("transcription") or [])
    n = max(1, len(source))
    motifs_seen = []
    current_story_id = None
    story_rows: dict[str, list[dict]] = {}
    for raw in source:
        sid = str(raw.get("story_id") or "story_1")
        story_rows.setdefault(sid, []).append(raw)
    story_positions = {
        id(raw): (idx, len(rows), str(raw.get("story_id") or "story_1"))
        for rows in story_rows.values()
        for idx, raw in enumerate(rows)
    }
    story_titles = {}
    for raw in source:
        sid = str(raw.get("story_id") or "story_1")
        story_titles.setdefault(sid, str(raw.get("story_title") or sid.replace("_", " ").title()))
    for i, raw in enumerate(source):
        text = _scene_text(raw, transcript)
        local_i, local_n, story_id = story_positions[id(raw)]
        if story_id != current_story_id:
            # Motifs must never bleed from the previous viewer story into this one.
            motifs_seen = []
            current_story_id = story_id
        explicit_beat = str(raw.get("beat") or "").strip().lower()
        kind = _kind(local_i, local_n, text, explicit_beat)
        tension = _tension(kind, local_i, local_n)
        motif = _motif(text)
        if motif == "environment" and motifs_seen:
            motif = motifs_seen[-1] if kind in {"unease", "suspicion", "anticipation"} else "environment"
        motifs_seen.append(motif)
        visibility = _visibility(kind)
        motion = _motion(kind, tension)
        # Keep each LLM visual query paired with its own search variants.
        # Flattening variants from all queries caused shot 2 to become a
        # synonym of shot 1, so a notebook scene could turn into a corridor shot.
        source_visuals = []
        for v in raw.get("visuals") or []:
            if not isinstance(v, dict):
                continue
            base_query = " ".join(str(v.get("query") or "").split())
            if not base_query:
                continue
            source_visuals.append({
                "query": base_query,
                "query_variants": search_variants(base_query, "video", motif, kind, visibility),
                "duration": max(0.1, float(v.get("duration", 1.0) or 1.0)),
                "shot_intent": str(v.get("shot_intent") or "").strip(),
                "motion": str(v.get("motion") or motion),
            })
        if not source_visuals:
            fallback_query = " ".join(str(raw.get("intent") or motif).split())
            source_visuals = [{
                "query": fallback_query or motif,
                "query_variants": search_variants(fallback_query or motif, "video", motif, kind, visibility),
                "duration": max(0.5, float(raw.get("end", 0)) - float(raw.get("start", 0))),
                "shot_intent": motif + " " + visibility,
                "motion": motion,
            }]
        visuals = []
        scene_len = max(.5, float(raw.get("end", 0)) - float(raw.get("start", 0)))
        # Shorts retain the original faster visual rhythm. Long-form horror
        # holds one meaningful shot through the consolidated story block;
        # only an explicit two-shot LLM plan can introduce a change there.
        split = (not slow_burn_visuals) and scene_len >= 7.0 and (
            tension >= .45 or kind in {"anticipation", "escalation", "reveal"}
        )
        if len(source_visuals) >= 2:
            # Honour both LLM-selected shots regardless of tension phase.
            # Their durations follow the LLM proportions but exactly cover the scene.
            raw_durations = [max(0.1, float(v.get("duration", 1.0))) for v in source_visuals[:2]]
            raw_total = sum(raw_durations)
            d1 = round(scene_len * raw_durations[0] / raw_total, 3)
            d2 = round(scene_len - d1, 3)
            for source_visual, shot_duration, shot_name in (
                (source_visuals[0], d1, "first planned shot"),
                (source_visuals[1], d2, "second planned shot"),
            ):
                visuals.append({
                    "duration": shot_duration,
                    "query": source_visual["query"],
                    "query_variants": source_visual["query_variants"][:3],
                    "shot_intent": source_visual["shot_intent"] or (shot_name + " " + motif),
                    "motion": source_visual["motion"] or motion,
                })
        elif split:
            # With one LLM query, split the same subject into two distinct real
            # source shots; do not replace the subject with a generic motif query.
            d1 = round(scene_len * .58, 3)
            d2 = round(scene_len - d1, 3)
            source_visual = source_visuals[0]
            visuals = [
                {"duration": d1, "query": source_visual["query"],
                 "query_variants": source_visual["query_variants"][:3],
                 "shot_intent": "establish " + motif, "motion": motion},
                {"duration": d2, "query": source_visual["query"],
                 "query_variants": source_visual["query_variants"][:3],
                 "shot_intent": "second view of " + motif,
                 "motion": "locked" if kind == "reveal" else motion},
            ]
        else:
            source_visual = source_visuals[0]
            visuals = [{
                "duration": scene_len,
                "query": source_visual["query"],
                "query_variants": source_visual["query_variants"][:3],
                "shot_intent": source_visual["shot_intent"] or (motif + " " + visibility),
                "motion": source_visual["motion"] or motion,
            }]
        h = {
            "kind": kind, "tension": tension, "motif": motif,
            "story_id": story_id, "story_title": story_titles[story_id],
            "story_beat": explicit_beat or "neutral",
            "story_scene_index": local_i + 1, "story_scene_count": local_n,
            "threat_visibility": visibility,
            "negative_space": kind in {"unease","suspicion","anticipation","reveal"},
            "motion": motion,
            "transition": "blackout" if kind == "reveal" and i + 1 < n else "cut",
            "music_enabled": kind not in {"false_release"} or tension > .35,
            # Keep a continuous audible horror bed under narration; reserve
            # near-silence for the explicit contrast region below.
            # Music stays clearly audible beneath narration. High-tension/reveal
            # scenes get the strongest bed; the deliberate quiet region remains silent.
            "music_db": -18.0 if kind in {"normal","aftermath"} else (-22.0 if kind == "false_release" else
                         (-9.0 if tension >= .78 else (-12.0 if tension >= .45 else -15.0))),
        }
        out_sfx = _sfx_for_scene(raw, text, kind, tension, segments)
        scenes.append({**raw, "visuals": visuals, "sfx": out_sfx,
                       "horror": h, "source_text": text[:500]})
    story_structure = []
    for sid, rows in story_rows.items():
        first_scene, last_scene = rows[0], rows[-1]
        story_structure.append({
            "story_id": sid,
            "story_title": story_titles[sid],
            "start": round(float(first_scene.get("start", 0)), 3),
            "end": round(float(last_scene.get("end", 0)), 3),
            "scene_count": len(rows),
            "beats": list(dict.fromkeys(str(row.get("beat") or "neutral") for row in rows)),
        })
    tension_curve = [{"t": 0.0, "v": scenes[0]["horror"]["tension"]}]
    for s in scenes:
        tension_curve.append({"t": round(float(s["end"]), 3),
                              "v": s["horror"]["tension"]})
    return {
        "version": 1, "style": "horror", "aspect": aspect,
        "duration": round(float(duration), 3),
        "slow_burn_visuals": bool(slow_burn_visuals),
        "story_structure": story_structure,
        "visual_pacing_profile": "long_form_slow_burn" if slow_burn_visuals else "short_form_faster",
        "profile": {
            "tone": "dread, uncertainty, anticipation, restraint",
            "substyle": "narrative horror",
            "threat_visibility": "withhold first, reveal partially",
            "sound_philosophy": "silence and off-screen cues before payoff",
            "grade": {"contrast": 1.10, "saturation": .88, "brightness": -.015,
                      "vignette": .18},
        },
        "continuity": {
            "location": _motif(" ".join(s.get("source_text","") for s in scenes)),
            "recurring_motifs": list(dict.fromkeys(motifs_seen))[:5],
            "character_continuity": "preserve inferred character presence and viewpoint",
            "lighting": "low-key but detail-preserving",
            "weather": "preserve recurring environmental conditions",
        },
        "tension_curve": tension_curve,
        "music_control": _music_regions(scenes, duration),
        "ambience": [{"start": 0.0, "end": round(duration, 3),
                      "query": _ambience_query(" ".join(s.get("source_text", "") for s in scenes)),
                      "gain_db": -34.0}],
        "scenes": scenes,
    }
def audio_query(plan: dict) -> str:
    # Keep horror retrieval semantically explicit so generic background music
    # does not win merely because it is ambient.
    return "dark ominous horror music soundtrack instrumental score no vocals"

def scene_directive(plan: dict, scene_id: str) -> dict:
    for s in plan.get("scenes") or []:
        if str(s.get("id")) == str(scene_id):
            return s.get("horror") or {}
    return {}

def music_expression(plan: dict) -> str:
    regions = plan.get("music_control") or []
    expr = "0"
    for r in regions:
        a, b = float(r["start"]), float(r["end"])
        gain = 10 ** (float(r.get("gain_db", -30)) / 20.0) if r.get("enabled") else 0.0
        expr += f"+if(between(t,{a:.3f},{b:.3f}),{gain:.7f},0)"
    return expr

def max_music_gap(plan: dict) -> float:
    regs = [r for r in plan.get("music_control") or [] if r.get("enabled")]
    if not regs:
        return float(plan.get("duration", 0) or 0)
    regs = sorted(regs, key=lambda x: float(x["start"]))
    longest = 0.0
    prev = 0.0
    for r in regs:
        longest = max(longest, float(r["start"]) - prev)
        prev = float(r["end"])
    return longest

def qc(plan: dict, manifest: dict, output: str, media_module) -> dict:
    issues = []
    scenes = list(plan.get("scenes") or [])
    if len(scenes) < 3:
        issues.append("horror plan has too few scenes")
    kinds = [str(s.get("horror", {}).get("kind", "")) for s in scenes]
    if "anticipation" not in kinds:
        issues.append("no anticipation phase")
    if "reveal" not in kinds and "escalation" not in kinds:
        issues.append("no payoff/escalation phase")
    if "aftermath" not in kinds:
        issues.append("no aftermath phase")
    tensions = [float(s.get("horror", {}).get("tension", 0)) for s in scenes]
    if tensions and max(tensions) - min(tensions) < .35:
        issues.append("tension range too flat")
    # Music coverage/quiet intervals are owned by the LLM blueprint schedule;
    # deterministic horror-phase metadata must not reject a valid music plan.
    assets = (manifest.get("assets") or {}).get("video") or []
    ids = [str(x.get("id")) for x in assets if x.get("id")]
    if len(ids) != len(set(ids)):
        issues.append("duplicate video source ids selected")
    titles = [re.sub(r"[^a-z0-9]+", " ", str(x.get("title","")).lower()).strip()
              for x in assets]
    if titles:
        dup = len(titles) - len(set(titles))
        if dup > max(1, len(titles) // 5):
            issues.append("too many repeated video titles")
    try:
        ok, reason, _meta = media_module.assess_video_file(
            output, style="horror", require_source_floor=False)
        if not ok:
            issues.append("final visual quality: " + reason)
    except Exception as exc:
        issues.append("final visual quality check failed: " + str(exc)[:100])
    return {"pass": not issues, "issues": issues,
            "scene_count": len(scenes), "tension_range":
            round((max(tensions) - min(tensions)) if tensions else 0, 3)}
