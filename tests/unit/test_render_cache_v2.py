from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from ytv2 import audio_director, config, pipeline
from ytv2 import retrieval


def test_segment_fingerprint_uses_content_not_absolute_path(tmp_path: Path):
    original = tmp_path / "original.mp4"
    alias = tmp_path / "alias.mp4"
    payload = b"same video bytes" * 200
    original.write_bytes(payload)
    alias.write_bytes(payload)

    clips_a = [{"path": str(original), "duration": 3.0, "scene_id": "s01"}]
    clips_b = [{"path": str(alias), "duration": 3.0, "scene_id": "s01"}]
    frames = [72]

    first = pipeline._render_segment_cache_fingerprint(
        "profile", 0, 0, 1, clips_a, frames, None
    )
    same_content = pipeline._render_segment_cache_fingerprint(
        "profile", 0, 0, 1, clips_b, frames, None
    )
    assert first == same_content

    changed = bytearray(payload)
    changed[-1] ^= 0x01
    alias.write_bytes(changed)
    os.utime(alias, ns=(original.stat().st_atime_ns, original.stat().st_mtime_ns))
    changed_content = pipeline._render_segment_cache_fingerprint(
        "profile", 0, 0, 1, clips_b, frames, None
    )
    assert changed_content != first


def test_segment_sidecar_rejects_corrupted_cache_even_when_size_and_mtime_match(
    tmp_path: Path,
):
    segment = tmp_path / "seg-000.mp4"
    segment.write_bytes(b"validated h264 segment" * 100)
    fingerprint = hashlib.sha256(b"render inputs").hexdigest()
    pipeline._write_render_segment_cache_sidecar(
        segment, fingerprint, 0, 0, 6, 1440, 24, 1920, 1080
    )
    assert pipeline._render_segment_cache_matches(segment, fingerprint)

    before = segment.stat()
    content = bytearray(segment.read_bytes())
    content[len(content) // 2] ^= 0x01
    segment.write_bytes(content)
    os.utime(segment, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert not pipeline._render_segment_cache_matches(segment, fingerprint)


def test_generic_render_artifact_sidecar_detects_corruption(tmp_path: Path):
    artifact = tmp_path / "audio-stem.bin"
    artifact.write_bytes(b"lossless audio test data" * 100)
    fingerprint = "audio-fingerprint"

    assert pipeline._write_render_cache_artifact(
        artifact, fingerprint, "audio-mix-stem-wav-f32le"
    )
    assert pipeline._render_cache_artifact_matches(
        artifact, fingerprint, "audio-mix-stem-wav-f32le"
    )

    artifact.write_bytes(b"X" + artifact.read_bytes()[1:])
    assert not pipeline._render_cache_artifact_matches(
        artifact, fingerprint, "audio-mix-stem-wav-f32le"
    )


def test_audio_mix_fingerprint_does_not_depend_on_video_clips(tmp_path: Path):
    narration = tmp_path / "narration.wav"
    music_path = tmp_path / "music.wav"
    sfx_path = tmp_path / "sfx.wav"
    clip_a = tmp_path / "clip-a.mp4"
    clip_b = tmp_path / "clip-b.mp4"
    narration.write_bytes(b"narration")
    music_path.write_bytes(b"music")
    sfx_path.write_bytes(b"sfx")
    clip_a.write_bytes(b"video-a")
    clip_b.write_bytes(b"video-b")

    manifest = {
        "inputs": {"style": "horror", "duration": 8.0},
        "audio_director": {"version": "audio-director-3.9.0", "music_points": []},
        "assets": {"video": [{"path": str(clip_a)}]},
    }
    music = {"id": "music-1", "path": str(music_path)}
    sfx = [{"id": "sfx-1", "path": str(sfx_path), "start": 2.0, "duration": 1.0}]
    sfx_fingerprint = pipeline._render_sfx_stem_fingerprint(sfx, 8.0)

    first = pipeline._render_audio_mix_fingerprint(
        manifest, music, sfx, None, 8.0, "[0:a]anull[aout]",
        sfx_fingerprint, str(narration), str(music_path),
    )
    manifest["assets"]["video"][0]["path"] = str(clip_b)
    second = pipeline._render_audio_mix_fingerprint(
        manifest, music, sfx, None, 8.0, "[0:a]anull[aout]",
        sfx_fingerprint, str(narration), str(music_path),
    )
    assert first == second


def _audio_signature(manifest: dict, music: dict, sfx: list[dict], ambience):
    music_path = str(music.get("path") or "")
    mtime = os.stat(music_path).st_mtime_ns if music_path else None
    return hashlib.sha256(json.dumps({
        "style": manifest.get("inputs", {}).get("style"),
        "narration": manifest.get("inputs", {}).get("audio_path"),
        "music": {"id": music.get("id"), "path": music_path, "mtime_ns": mtime},
        "music_tracks": [
            (x.get("index"), x.get("id"), x.get("query"), x.get("start"),
             x.get("end"), x.get("gain_db"))
            for x in (music.get("tracks") or [music])
        ],
        "sfx": [
            (x.get("id"), x.get("start"), x.get("duration"),
             x.get("path"), x.get("anchor_text"))
            for x in sfx
        ],
        "ambience": (ambience or {}).get("id") or (ambience or {}).get("path"),
    }, sort_keys=True).encode()).hexdigest()[:24]


def test_legacy_audio_plan_migrates_only_with_matching_signature(
    monkeypatch, tmp_path: Path
):
    music_path = tmp_path / "music.wav"
    narration_path = tmp_path / "narration.wav"
    music_path.write_bytes(b"music")
    narration_path.write_bytes(b"narration")
    sidecar = Path(str(music_path) + ".meta.json")
    sidecar.write_text(json.dumps({
        "music_vocal_screen": {
            "status": "no_vocals",
            "human_voice": "NO",
            "singing_or_humming": "NO",
        },
        "music_vocal_screen_fingerprint": {"sha256": "known"},
    }))
    music = {"id": "music-1", "path": str(music_path)}
    sfx = []
    ambience = None
    duration = 8.0
    manifest = {
        "inputs": {"style": "horror", "audio_path": str(narration_path),
                   "duration": duration},
        "transcript": {},
        "audio_director": {
            "version": "audio-director-3.8.0",
            "sfx_events": [],
            "music_points": [],
            "spectral_overlap": 0.0,
        },
    }
    signature = _audio_signature(manifest, music, sfx, ambience)
    manifest["audio_director"]["signature"] = signature

    monkeypatch.setattr(
        retrieval, "_music_vocal_metadata_guard", lambda _pick: (True, "ok")
    )
    monkeypatch.setattr(
        pipeline, "_music_vocal_screen_fingerprint_matches",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(
        config, "work_dir", lambda _pid: tmp_path / "work"
    )
    monkeypatch.setattr(pipeline, "_save", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pipeline, "_log", lambda *_args, **_kwargs: None)

    def forbidden_prepare(*_args, **_kwargs):
        raise AssertionError("compatible migration must not repeat audio analysis")

    monkeypatch.setattr(audio_director, "prepare", forbidden_prepare)
    plan, events = pipeline._prepare_audio_director(
        "legacy-plan-test", manifest, music, sfx, ambience
    )
    assert plan["version"] == audio_director.ANALYZER_VERSION
    assert plan["signature"] == signature
    assert events == []

    # Changing the input identity invalidates the old signature; it must not migrate.
    changed_music = dict(music)
    changed_music["path"] = str(tmp_path / "replacement.wav")
    replacement = Path(changed_music["path"])
    replacement.write_bytes(b"replacement")
    new_signature = _audio_signature(manifest, changed_music, sfx, ambience)
    assert new_signature != signature
