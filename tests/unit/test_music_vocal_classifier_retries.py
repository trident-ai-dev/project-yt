from pathlib import Path

from app.transcription import engine


def test_uncertain_music_classifier_result_is_retried_on_resume(monkeypatch, tmp_path):
    source = tmp_path / "track.mp3"
    source.write_bytes(b"source audio")
    cache = tmp_path / "cache"
    monkeypatch.setattr(engine.ffmpeg, "audio_duration", lambda _path: 4.0)

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 256)
        return None

    outcomes = iter([
        {"status": "uncertain", "human_voice": "NO", "singing_or_humming": "UNCERTAIN"},
        {"status": "no_vocals", "human_voice": "NO", "singing_or_humming": "NO"},
    ])
    calls = {"count": 0}

    def fake_decision(_sample):
        calls["count"] += 1
        return next(outcomes)

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(engine, "_music_vocal_decision", fake_decision)

    first = engine.screen_music_for_vocals(str(source), cache, "resume-retry-track")
    second = engine.screen_music_for_vocals(str(source), cache, "resume-retry-track")
    third = engine.screen_music_for_vocals(str(source), cache, "resume-retry-track")

    assert first["status"] == "uncertain"
    assert second["status"] == "no_vocals"
    assert third == second
    assert calls["count"] == 2
    cached = list(cache.glob("music-vocal-screen-v5-*.json"))
    assert len(cached) == 1


def test_audio_flamingo_inference_allows_longer_queued_read(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"audio sample")

    class Response:
        def __init__(self, status_code, payload=None, lines=None):
            self.status_code = status_code
            self._payload = payload
            self._lines = lines or []

        def json(self):
            return self._payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def iter_lines(self, decode_unicode=True):
            yield from self._lines

    posts = [
        Response(200, ["/tmp/gradio/sample.wav"]),
        Response(200, {"event_id": "test-event"}),
    ]
    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: posts.pop(0))
    captured = {}

    def fake_get(*args, **kwargs):
        captured.update(kwargs)
        return Response(200, lines=[
            'data: ["HUMAN_VOICE: NO\\nSINGING_OR_HUMMING: NO\\nEVIDENCE: instrumental tones"]'
        ])

    monkeypatch.setattr(engine.requests, "get", fake_get)
    result = engine._audio_flamingo_vocal_decision(sample)

    assert result["status"] == "no_vocals"
    assert captured["timeout"] == (8, 60)



def test_nemotron_music_screen_disables_thinking_and_returns_classification(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"source audio")

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 512)
        return None

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(
        engine,
        "_provider_candidates",
        lambda: [({"id": "nvidia-nim", "base_url": "https://integrate.api.nvidia.com/v1"}, "test-key")],
    )

    captured = {}

    class Response:
        status_code = 200

        def json(self):
            return {
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "HUMAN_VOICE: NO\n"
                            "SINGING_OR_HUMMING: NO\n"
                            "EVIDENCE: instrumental ambience only."
                        ),
                    },
                }]
            }

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(engine.requests, "post", fake_post)

    result = engine._nvidia_omni_vocal_decision(sample)

    assert result["status"] == "no_vocals"
    assert captured["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert captured["json"]["max_tokens"] >= 256
    assert captured["json"]["stream"] is False


def test_nemotron_empty_truncated_completion_never_passes_as_no_vocals(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"source audio")

    def fake_ffmpeg(args, timeout=None):
        Path(args[-1]).write_bytes(b"\0" * 512)
        return None

    monkeypatch.setattr(engine.ffmpeg, "run_ffmpeg", fake_ffmpeg)
    monkeypatch.setattr(
        engine,
        "_provider_candidates",
        lambda: [({"id": "nvidia-nim", "base_url": "https://integrate.api.nvidia.com/v1"}, "test-key")],
    )

    class Response:
        status_code = 200

        def json(self):
            return {
                "choices": [{
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": None},
                }]
            }

    monkeypatch.setattr(engine.requests, "post", lambda *a, **k: Response())

    result = engine._nvidia_omni_vocal_decision(sample)

    assert result["status"] == "inconclusive"
    assert result["reason"] == "nvidia_nim_failover_exhausted"
