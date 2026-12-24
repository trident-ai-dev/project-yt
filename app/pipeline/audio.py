"""Audio blueprint + deterministic audio executor (spec §24).

v1.1 (math & physics upgrade):
  • LOUDNESS NORMALIZATION — the narration's integrated loudness is
    measured once (EBU R128); every chunk applies the same gain toward a
    configurable target, so chapters sound uniform without pumping
  • BREATHING AMBIENCE — ambience beds get a slow LFO volume swing
  • CONFIDENCE-SCALED SFX — emphasis effects land stronger on words
    Whisper heard clearly (probability-weighted energy)
Voice/narration always stays the primary signal.
"""
from __future__ import annotations

import os

from .. import logs
from ..media import ffmpeg

logger = logs.get_logger("pipeline.audio")

SAMPLE_RATE = 44100


# The music bed level. Two measured endpoints bracket this:
#   0.16 -> ducked bed at -33.9 dB, ~23.5 dB under the narration. Inaudible;
#           finished videos sounded like they had no soundtrack at all.
#   0.34 -> tuned to land ~-21 dB (about 10 dB under the voice) and correct
#           AT THE TIME. But the arc envelope (music_arc_filter) was added
#           afterwards and MULTIPLIES this value, peaking above 1.0 at the
#           climax - so the bed reached ~0.4+ and covered the narration. That
#           is the reported "song too loud" defect: the constant was never
#           re-tuned after the arc went in.
# 0.24 is the midpoint of the two measured endpoints, and MAX is a hard
# ceiling so a model-written plan cannot push the bed back over the voice.
MUSIC_VOLUME = 0.24
MUSIC_VOLUME_MAX = 0.28
AMBIENCE_VOLUME = 0.10
SFX_VOLUME = 0.45   # default when a placement has no computed volume
SFX_VOLUME_MAX = 2.0


def plan_defaults(chunk_duration: float, style: str | None = None) -> dict:
    from ..mcp.audio_styles import default_mood
    return {
        "music": {"use": chunk_duration >= 10, "mood": default_mood(style),
                  "volume": MUSIC_VOLUME,
                  "duck": True, "fade_in": 2.0, "fade_out": 3.0, "keep_track": True},
        "sfx": [],
        "ambience": {"use": False, "mood": "", "volume": AMBIENCE_VOLUME},
        "silent_sections": [], "notes": "",
    }


def extract_narration(source_audio: str, start_s: float, duration: float,
                      out_path: str) -> None:
    ffmpeg.run_ffmpeg([
        *ffmpeg.audio_decoder_args(source_audio),
        "-ss", f"{start_s:.3f}", "-i", source_audio,
        "-t", f"{duration:.3f}",
        "-ac", "2", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_s16le", out_path,
    ], timeout=600)


def music_arc_filter(duration: float, style: str | None) -> str:
    """Volume envelope giving the music bed a narrative arc.

    The bed was a constant level with only fade-in/out, so the finished mix
    had almost no loudness range: measured LRA 1.4-2.2 LU on a 52 s horror
    video, which reads as flat and monotone. Styles that ask for dynamics
    (horror declares want_dynamics=True, min_loudness_range=6.0) got nothing
    that acted on it. This opens quiet, builds to a climax around 72-90% of
    the chunk, then resolves - real sound design, and it moves LRA.

    Returns "" when the style does not want dynamics, so the bed stays flat.
    """
    if duration is None or duration <= 1.0:
        return ""
    try:
        from ..mcp.audio_styles import profile_for
        prof = profile_for(style) or {}
    except Exception:
        prof = {}
    if not prof.get("want_dynamics"):
        return ""
    d = float(duration)
    # Depth is DERIVED, not guessed. Sweeping the ratio on a real
    # build_chunk_audio mix gave LRA = 1.13 + 5.26*log10(hi/lo):
    #   2.17x -> 2.90 LU   3.33x -> 4.20 LU
    #   5.31x -> 5.30 LU   8.41x -> 6.00 LU
    # so invert it to hit the range the style actually asks for. The bed sits
    # under the narration, which is why a 2.17x swing only moves the mix 2.9 LU.
    target = float(prof.get("min_loudness_range") or 6.0)
    target = max(3.5, min(10.0, target))
    ratio = 10.0 ** ((target - 1.13) / 5.26)
    ratio = max(1.5, min(12.0, ratio))
    # Asymmetric on purpose: cap the boost and let the quiet end go lower.
    # A loud bed risks clipping against the narration; a quiet one cannot.
    hi = 1.85
    lo = max(0.15, hi / ratio)
    mid = (lo + hi) / 2.0
    t1 = d * 0.22
    t2 = max(t1 + 0.5, d * 0.72)
    t3 = max(t2 + 0.5, d * 0.90)
    t4 = max(t3 + 0.5, d)
    expr = (f"if(lt(t,{t1:.3f}),{lo:.3f},"
            f"if(lt(t,{t2:.3f}),{lo:.3f}+({hi:.3f}-{lo:.3f})*(t-{t1:.3f})/{max(t2-t1,0.5):.3f},"
            f"if(lt(t,{t3:.3f}),{hi:.3f},"
            f"{hi:.3f}+({mid:.3f}-{hi:.3f})*(t-{t3:.3f})/{max(t4-t3,0.5):.3f})))")
    return f"volume='{expr}':eval=frame"


def build_chunk_audio(chunk: dict, plan: dict, narration_audio: str,
                      chunk_audio_start: float, assets: dict,
                      out_path: str) -> dict:
    """Mix narration + SFX + music (+ducking) into the chunk audio track.

    assets: {music: {file, candidate}, sfx: [{file, t_start, volume, ...}],
             ambience: {file, candidate}}
    """
    inputs: list[str] = [*ffmpeg.audio_decoder_args(narration_audio), "-i", narration_audio]
    filters: list[str] = []
    idx = 1

    def add_input(path: str) -> tuple[int, str]:
        nonlocal inputs, idx
        inputs += [*ffmpeg.audio_decoder_args(path), "-i", path]
        label = f"{idx}:a"
        idx += 1
        return idx - 1, label

    # narration with loudness-compensating gain (EBU R128 target)
    gain_db = float(chunk.get("_nar_gain_db") or 0.0)
    filters.append(
        f"[0:a]aformat=sample_rates=44100:channel_layouts=stereo,"
        f"volume={gain_db:.2f}dB,volume=1.0[nar]")
    mix_inputs = ["[nar]"]

    # ---- the mix is deliberately dumb ----
    # No ducking, no fades, no arc envelope, no LFO, no per-layer automation.
    # Narration at unity; music and ambience as flat beds at fixed levels; SFX
    # at one fixed level, placed at their planned times.
    #
    # Each of those removed features was individually defensible, and together
    # they made audio the most complicated path in the pipeline. The arc was
    # also an active bug source: it MULTIPLIED MUSIC_VOLUME and peaked above
    # 1.0, so a bed tuned to sit 10 dB under the voice ended up covering it.
    # Flat levels are predictable - what the constant says is what you hear.
    mix_inputs = ["[nar]"]

    music = assets.get("music")
    mplan = plan.get("music") or {}
    if music and music.get("file") and mplan.get("use"):
        _, mlab = add_input(music["file"])
        # Ceiling because the plan is model-written: treat its volume as a
        # request, never a command.
        vol = min(max(float(mplan.get("volume", MUSIC_VOLUME)), 0.0),
                  MUSIC_VOLUME_MAX)
        filters.append(
            f"[{mlab}]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={vol:.3f}[mus]")
        mix_inputs.append("[mus]")

    amb = assets.get("ambience")
    aplan = plan.get("ambience") or {}
    if amb and amb.get("file") and aplan.get("use"):
        _, alab = add_input(amb["file"])
        vol = min(max(float(aplan.get("volume", AMBIENCE_VOLUME)), 0.0),
                  AMBIENCE_VOLUME)
        filters.append(
            f"[{alab}]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={vol:.3f}[ambx]")
        mix_inputs.append("[ambx]")

    for i, sfx in enumerate(assets.get("sfx", [])):
        if not sfx.get("file"):
            continue
        _, slab = add_input(sfx["file"])
        delay_ms = max(0, int(round(float(sfx.get("t_start", 0)) * 1000)))
        vol = min(max(float(sfx.get("volume", SFX_VOLUME)), 0.0),
                  SFX_VOLUME_MAX)
        filters.append(
            f"[{slab}]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"adelay={delay_ms}|{delay_ms},volume={vol:.3f}[sfx{i}]")
        mix_inputs.append(f"[sfx{i}]")

    n = len(mix_inputs)
    if n == 1:
        filters.append("[nar]anull[out]")
    else:
        filters.append("".join(mix_inputs) + f"amix=inputs={n}:normalize=0,alimiter=limit=0.95[out]")

    dur = float(chunk["_audio_duration"])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    ffmpeg.run_ffmpeg([
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[out]",
        "-t", f"{dur:.3f}",
        # Codec follows the container the caller asked for. Hardcoding aac
        # meant any caller passing a .wav path got an AAC-in-WAV file that
        # decoders reject ("Pulse data corrupt"); the pipeline itself passes
        # .m4a, so this is hardening rather than a live-bug fix.
        *(["-c:a", "aac", "-b:a", "192k"]
          if out_path.lower().endswith((".m4a", ".mp4", ".aac"))
          else ["-c:a", "pcm_s16le"]),
        "-ar", str(SAMPLE_RATE),
        out_path,
    ], timeout=1200)
    info = ffmpeg.probe(out_path)
    return {"path": out_path, "duration": info["duration"], "inputs": n}


def sfx_placements(plan: dict, chunk: dict, words: list[dict],
                   chunk_audio_start: float) -> list[dict]:
    """Deterministic SFX times from word timestamps, with energy scaled by
    Whisper word confidence (louder where the model heard the word clearly)."""
    out = []
    for spec in plan.get("sfx", []):
        ws = int(spec.get("word_start", 0))
        we = int(spec.get("word_end", ws))
        if (ws < chunk["word_start"] or ws > chunk["word_end"] or
                we < ws or we > chunk["word_end"] or
                ws >= len(words) or we >= len(words)):
            continue
        timing = spec.get("timing", "at_word_start")
        if timing == "at_word_end":
            t = float(words[we]["end"]) - chunk_audio_start
        else:
            t = float(words[ws]["start"]) - chunk_audio_start
        base = float(spec.get("volume", 0.5))
        conf = words[ws].get("conf") if ws < len(words) else None
        energy = base * (0.85 + 0.3 * float(conf)) if conf is not None else base
        out.append({"kind": spec.get("kind", "whoosh"),
                    "word_start": ws, "word_end": we,
                    "t_start": max(0.0, round(t, 3)),
                    "volume": round(min(2.0, energy), 3),
                    "timing": timing})
    return out
