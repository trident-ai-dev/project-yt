"""Focused v5 tests for the lightweight Project YT god healer."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.mcp import universal_source
from ytv2 import god_healer, media


@pytest.fixture(autouse=True)
def fresh_healer(monkeypatch):
    god_healer.reset_runtime()
    god_healer._state_path().unlink(missing_ok=True)
    god_healer.reset_runtime()
    try:
        from app.mcp import healer as legacy
        legacy.reset_fast_media()
    except Exception:
        pass
    yield
    god_healer.reset_runtime()


def test_diagnosis_covers_transport_extractor_and_quality():
    cases = {
        "HTTP Error 429 Too Many Requests": "rate_limit",
        "403 Forbidden": "blocked",
        "404 Not Found": "not_found",
        "HTTP 503 Service Unavailable": "server",
        "socket timeout": "timeout",
        "connection reset by peer": "network",
        "Requested format is not available": "format",
        "moov atom not found": "corrupt",
        "No space left on device": "disk",
        "out of memory": "memory",
        "watermark-risk": "quality",
    }
    for message, expected in cases.items():
        assert god_healer.diagnose(message, "download") == expected


def test_recovery_queries_are_deterministic_and_kind_aware():
    video = god_healer.recovery_queries(
        "person walking through dark hallway",
        "video",
        "horror",
        {"motif": "door"},
    )
    sfx = god_healer.recovery_queries("heavy door closing", "sfx", "horror")
    music = god_healer.recovery_queries("dark tension", "music", "horror")
    assert video
    assert sfx
    assert music
    assert len(video) == len(set(x.lower() for x in video))
    assert any("door" in q.lower() for q in video)
    assert any("sound effect" in q.lower() or "foley" in q.lower() for q in sfx)
    assert any("instrumental" in q.lower() or "underscore" in q.lower() for q in music)


def test_candidate_quarantine_blocks_reuse():
    c = {"id": "bad-1", "source": "mixkit", "url": "https://cdn.example/x.mp4"}
    assert not god_healer.candidate_quarantined(c)
    god_healer.quarantine_candidate(c, "video", "corrupt", ttl=20)
    assert god_healer.candidate_quarantined(c)
    assert not god_healer.replacement_allowed(c)


def test_strategy_ladder_changes_after_failures():
    a0 = god_healer.attempt_strategy("video", "unknown", 0, True)
    a1 = god_healer.attempt_strategy("video", "timeout", 1, True)
    a2 = god_healer.attempt_strategy("video", "format", 2, False)
    assert a0["selector"] != a2["selector"]
    assert a1["concurrent_fragments"] == 1
    assert a1["socket_timeout"] < a0["socket_timeout"]
    assert a2["selector"]


def test_resource_guard_is_lightweight(monkeypatch):
    monkeypatch.setattr(
        god_healer,
        "resource_snapshot",
        lambda: {"mem_available_mb": 300.0, "disk_free_mb": 5000.0},
    )
    assert god_healer.recommended_workers(4) == 1
    monkeypatch.setattr(
        god_healer,
        "resource_snapshot",
        lambda: {"mem_available_mb": 650.0, "disk_free_mb": 5000.0},
    )
    assert god_healer.recommended_workers(4) == 2
    monkeypatch.setattr(
        god_healer,
        "resource_snapshot",
        lambda: {"mem_available_mb": 2000.0, "disk_free_mb": 300.0},
    )
    assert god_healer.recommended_workers(4) == 1


def _ok_probe():
    return {
        "duration": 12.0,
        "size": 10000,
        "video": True,
        "audio": True,
        "width": 1920,
        "height": 1080,
        "bit_rate": 1000000,
        "fps": "30/1",
    }


def test_download_video_retries_same_api_candidate_without_second_search(tmp_path, monkeypatch):
    candidate = {
        "id": "v1", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/1/v1.mp4",
        "direct_url": "https://videos.pexels.com/video-files/1/v1.mp4",
        "title": "dark hallway", "duration": 8.0,
        "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"},
    }
    out = tmp_path / "video.mp4"
    attempts = []
    def fake_http(c, url, destination, target, kind, style, start, length, timeout):
        attempts.append((url, timeout))
        if len(attempts) == 1:
            return None, "direct HTTP fallback: connection reset"
        destination.write_bytes(b"verified api video" * 100)
        return destination, "ok"
    monkeypatch.setattr(media, "_download_direct_http_asset", fake_http)
    monkeypatch.setattr(media, "probe", lambda _p: _ok_probe())
    from ytv2 import visual_verify
    monkeypatch.setattr(visual_verify, "verify_video_scene", lambda *_a, **_k: {"decision": "pass"})
    monkeypatch.setattr(media, "search", lambda *a, **k: pytest.fail("replacement search not expected"))
    result = media.download_video(candidate, out, 8.0, "horror", {"v1"},
                                  requested_query="dark hallway")
    assert result == out and out.is_file()
    assert len(attempts) == 2

def test_music_replacement_runs_spectral_preflight(tmp_path, monkeypatch):
    failed = {
        "id": "music-bad",
        "source": "youtube",
        "url": "https://example.com/bad",
        "title": "dark ambience",
        "query": "dark ambience instrumental",
    }
    replacement = {
        "id": "music-good",
        "source": "youtube",
        "url": "https://example.com/good",
        "title": "dark ambient instrumental",
        "duration": 20.0,
    }
    calls = {"n": 0}

    def fake_search(*args, **kwargs):
        calls["n"] += 1
        return [replacement]

    monkeypatch.setattr(media, "search", fake_search)

    from ytv2 import audio_director
    monkeypatch.setattr(
        audio_director, "rank_music_candidates",
        lambda *a, **k: pytest.fail("music recovery must not re-analyze the entire narration"),
    )
    rows = media._replacement_candidates(
        failed, "music", 12.0, "horror", {"music-bad"},
        str(tmp_path / "narration.wav"), tmp_path / "analysis",
    )
    assert rows and rows[0]["id"] == "music-good"
    assert calls["n"] >= 1


def test_download_video_does_not_silently_switch_api_source_on_block(tmp_path, monkeypatch):
    first = {
        "id": "blocked", "source": "pexels",
        "url": "https://videos.pexels.com/video-files/1/blocked.mp4",
        "direct_url": "https://videos.pexels.com/video-files/1/blocked.mp4",
        "title": "dark hallway", "duration": 8.0,
        "ytv2_visual_verified": True, "visual_qc": {"decision": "pass"},
    }
    out = tmp_path / "video.mp4"
    calls = []
    def fail_http(c, url, *args):
        calls.append(url)
        return None, "direct HTTP fallback: HTTP Error 403 Forbidden"
    monkeypatch.setattr(media, "_download_direct_http_asset", fail_http)
    monkeypatch.setattr(media, "search", lambda *a, **k: pytest.fail("pipeline owns current-query source switching"))
    with pytest.raises(media.MediaError, match="media-api-download-failed"):
        media.download_video(first, out, 8.0, "horror", {"blocked"},
                             requested_query="dark hallway")
    assert calls == [first["direct_url"]]
    assert god_healer.candidate_quarantined(first)

def test_silent_audio_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(
        media,
        "probe",
        lambda p: {"audio": True, "duration": 10.0, "video": False,
                   "width": 0, "height": 0, "size": 1000, "bit_rate": 0, "fps": "0/1"},
    )
    monkeypatch.setattr(
        media,
        "_run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout="", stderr="mean_volume: -inf dB"
        ),
    )
    ok, reason = media._audio_signal_ok(tmp_path / "silent.wav", 5.0, False)
    assert ok is False
    assert reason == "silent-audio"


def test_choose_video_skips_quarantined_candidate(monkeypatch):
    bad = {"id": "bad-q", "source": "x", "url": "https://x/b.mp4",
           "title": "bad", "duration": 10}
    good = {"id": "good-q", "source": "y", "url": "https://y/g.mp4",
            "title": "good", "duration": 10}
    god_healer.quarantine_candidate(bad, "video", "watermark", ttl=100)
    monkeypatch.setattr(
        media,
        "inspect_candidate",
        lambda c, style=None: {
            "ok": True, "duration": 10.0, "width": 1920, "height": 1080,
            "vbr": 1000.0,
        },
    )
    chosen = media.choose_video([bad, good], 8.0, set(), style="horror")
    assert chosen["id"] == "good-q"


def test_universal_acquire_wrapper_changes_attempt_and_can_replace(monkeypatch, tmp_path):
    src = universal_source.UniversalSource(timeout=10)
    hit = universal_source.Hit(
        url="https://bad.example/a.mp4",
        source="coverr",
        kind="video",
        title="dark hallway",
    )
    replacement = universal_source.Hit(
        url="https://good.example/b.mp4",
        source="mixkit",
        kind="video",
        title="dark hallway",
    )
    calls = []

    def fake_once(h, *args, **kwargs):
        calls.append((h.url, kwargs.get("_attempt")))
        if h.url.endswith("/a.mp4") and kwargs.get("_attempt") == 0:
            return None
        return str(tmp_path / "ok.mp4")

    monkeypatch.setattr(src, "_acquire_once", fake_once)
    monkeypatch.setattr(src, "find", lambda *a, **k: [replacement])
    out = src.acquire(hit, str(tmp_path))
    assert out.endswith("ok.mp4")
    assert calls[0][1] == 0
    assert calls[1][1] == 1
    assert calls[1][0].endswith("/a.mp4")
    assert len(calls) == 2



def test_sfx_replacement_filters_out_unrelated_music_url(monkeypatch):
    unrelated_music = {
        "id": "bad-music-as-sfx", "source": "ytsearch",
        "title": "Atmospheric Gothic Horror Reading Music Instrumental Soundtrack",
        "url": "https://www.youtube.com/watch?v=music-page",
        "page_url": "https://www.youtube.com/watch?v=music-page", "duration": 2339,
    }
    relevant_sfx = {
        "id": "real-light-switch-click", "source": "ytsearch",
        "title": "Light Switch Click Sound Effect",
        "url": "https://www.youtube.com/watch?v=light-click",
        "page_url": "https://www.youtube.com/watch?v=light-click", "duration": 6,
    }
    monkeypatch.setattr(god_healer, "preferred_good_candidates", lambda *a, **k: [])
    monkeypatch.setattr(god_healer, "candidate_quarantined", lambda candidate: False)
    monkeypatch.setattr(media, "search", lambda *a, **k: [unrelated_music, relevant_sfx])
    rows = media._replacement_candidates(
        {"id": "bad-original", "source": "youtube", "url": "https://invalid.test/original",
         "title": "light switch click", "query": "light switch click sound effect"},
        "sfx", 1.0, "horror", {"bad-original"},
    )
    assert rows
    assert all(row["id"] != "bad-music-as-sfx" for row in rows)
    assert any(row["id"] == "real-light-switch-click" for row in rows)
