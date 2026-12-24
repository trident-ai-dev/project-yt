from __future__ import annotations

from pathlib import Path

import pytest
import requests
import httpx

from app.transcription import engine


class _Response:
    def __init__(self, status, payload=None, bad_json=False):
        self.status_code = status
        self._payload = payload
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("invalid JSON")
        return self._payload


def _provider(i):
    return {
        "id": f"nvidia-{i}",
        "name": f"NVIDIA NIM #{i}",
        "type": "openai_compatible",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "priority": i,
        "enabled": True,
    }


def _patch_asr(monkeypatch, tmp_path, provider_count=4):
    source = tmp_path / "audio.mp3"
    source.write_bytes(b"test-input")
    providers = [_provider(i) for i in range(1, provider_count + 1)]
    monkeypatch.setattr(engine.config, "load", lambda: {"providers": providers})
    monkeypatch.setattr(engine.config, "get_secret",
                        lambda pid: f"test-key-{pid}")
    monkeypatch.setattr(engine.ffmpeg, "audio_duration", lambda _path: 2.0)

    def fake_convert(args, timeout=1800, **kwargs):
        Path(args[-1]).write_bytes(b"RIFF" + b"\0" * 128)
        return None

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_convert)
    return source


def test_parakeet_fails_over_every_saved_nvidia_provider(monkeypatch, tmp_path):
    source = _patch_asr(monkeypatch, tmp_path, 4)
    calls = []
    responses = [
        _Response(503, {"error": "temporary service error"}),
        _Response(401, {"error": "invalid key"}),
        _Response(200, {"text": "truncated", "words": []}),
        _Response(200, {
            "text": "Hello world.",
            "words": [
                {"word": "Hello", "start": 100, "end": 600},
                {"word": "world.", "start": 800, "end": 1500},
            ],
        }),
    ]

    class FakeClient:
        def __init__(self, *, timeout, follow_redirects):
            assert timeout.connect > 0 and timeout.write >= 900 and timeout.read >= 900
            assert follow_redirects is True
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def post(self, url, *, headers, data, files):
            calls.append(headers["Authorization"])
            assert url == engine.PARAKEET_ENDPOINT
            assert data["language"] == "en-US"
            assert data["word_time_offsets"] == "True"
            assert files["file"][2] == "audio/flac"
            return responses.pop(0)

    monkeypatch.setattr(engine.httpx, "Client", FakeClient)
    result = engine.transcribe_auto(str(source), model_name="nvidia/other-model")

    assert calls == [f"Bearer test-key-nvidia-{i}" for i in range(1, 5)]
    assert result["model"] == "nvidia/parakeet-ctc-1.1b-asr"
    assert result["provider_id"] == "nvidia-4"
    assert result["providers_tried"] == 4
    assert result["word_count"] == 2
    assert result["words"][0]["start"] == 0.1
    assert result["words"][-1]["end"] == 1.5
    assert result["segments"][0]["text"] == "Hello world."
    assert result["validation"]["ok"] is True


def test_no_saved_nvidia_key_fails_without_local_fallback(monkeypatch, tmp_path):
    source = tmp_path / "audio.mp3"
    source.write_bytes(b"test-input")
    monkeypatch.setattr(engine.config, "load", lambda: {"providers": [_provider(1)]})
    monkeypatch.setattr(engine.config, "get_secret", lambda _pid: None)
    called = []
    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", lambda *a, **k: called.append(True))

    with pytest.raises(RuntimeError, match="No enabled NVIDIA provider"):
        engine.transcribe_auto(str(source))
    assert called == []


def test_master_plan_model_name_does_not_change_asr_model(monkeypatch, tmp_path):
    source = _patch_asr(monkeypatch, tmp_path, 1)
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def post(self, *args, **kwargs):
            return _Response(200, {
                "text": "Hello world.",
                "words": [
                    {"word": "Hello", "start": 100, "end": 600},
                    {"word": "world.", "start": 800, "end": 1500},
                ],
            })
    monkeypatch.setattr(engine.httpx, "Client", FakeClient)
    result = engine.transcribe_auto(str(source), model_name="some-master-plan-model")
    assert result["model"] == engine.PARAKEET_MODEL


def test_parakeet_retries_transient_write_timeout(monkeypatch, tmp_path):
    source = _patch_asr(monkeypatch, tmp_path, 1)
    calls = []
    delays = []
    class FakeClient:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def post(self, url, *, headers, data, files):
            calls.append((url, files["file"][0], files["file"][2]))
            if len(calls) == 1:
                raise httpx.WriteTimeout("simulated socket write timeout")
            return _Response(200, {
                "text": "Hello world.",
                "words": [
                    {"word": "Hello", "start": 100, "end": 600},
                    {"word": "world.", "start": 800, "end": 1500},
                ],
            })
    monkeypatch.setattr(engine.httpx, "Client", FakeClient)
    monkeypatch.setattr(engine.time, "sleep", lambda delay: delays.append(delay))
    result = engine.transcribe_auto(str(source))
    assert len(calls) == 2  # same complete file re-sent, never divided into chunks
    assert all(url == engine.PARAKEET_ENDPOINT for url, _, _ in calls)
    assert all(name == "audio_16k_mono.flac" and mime == "audio/flac" for _, name, mime in calls)
    assert delays == [engine.ASR_RETRY_DELAYS_S[0]]
    assert result["provider_id"] == "nvidia-1"
    assert result["word_count"] == 2


def test_parakeet_zero_width_first_word_timestamp_is_repaired():
    provider = _provider(1)
    result = engine._normalise_response({
        "text": "The house was quiet.",
        "words": [
            {"word": "The", "start": 0, "end": 0},
            {"word": "house", "start": 80, "end": 320},
            {"word": "was", "start": 400, "end": 520},
            {"word": "quiet.", "start": 560, "end": 950},
        ],
    }, 2.0, "fixture.wav", 0.1, provider, ["nvidia-1"])
    assert result["validation"]["ok"] is True
    assert result["words"][0]["word"] == "The"
    assert result["words"][0]["start"] == 0.0
    assert result["words"][0]["end"] == 0.08
