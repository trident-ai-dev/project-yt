import time

import pytest

from app.mcp import healer


@pytest.fixture(autouse=True)
def fresh_fast():
    healer.reset_fast_media()
    yield
    healer.reset_fast_media()


def test_first_admit_is_o1_and_consumes_one_token():
    out = healer.media_admit("pexels", "stock")
    assert out["known"] is False
    assert out["allowed"] is True
    rec = healer._FAST_MEDIA[out["key"]]
    assert rec["tokens"] == pytest.approx(healer.FAST_BUCKET_CAP - 1.0)


def test_nonlimiting_server_error_does_not_cool_and_healthy_success_stays_admitted():
    healer.media_failure("youtube", "music", "HTTP 503", "search")
    assert healer.media_admit("youtube", "music")["allowed"] is True
    healer.reset_fast_media()
    healer.media_success("youtube", "music")
    out = healer.media_admit("youtube", "music")
    assert out["allowed"] is True


def test_rate_limit_is_immediate_source_skip():
    out = healer.media_failure("pixabay", "stock", "HTTP 429 Too Many Requests")
    assert out["cause"] == "rate_limit"
    assert out["action"] == "skip_source"
    assert out["failures"] == 1
    assert healer.media_admit("pixabay", "stock")["allowed"] is False


def test_blocked_is_immediate_source_skip():
    out = healer.media_failure("freesound", "sfx", "403 Forbidden")
    assert out["cause"] == "blocked"
    assert out["action"] == "skip_source"


def test_transient_recovery_is_bounded():
    a = healer.media_failure("coverr", "stock", "connection reset", "download")
    assert a["action"] == "retry_once"
    healer.reset_fast_media()
    healer.media_failure("coverr", "stock", "connection reset", "download")
    b = healer.media_failure("coverr", "stock", "connection reset", "download")
    assert b["action"] == "retry_once"
    c = healer.media_failure("coverr", "stock", "connection reset", "download")
    assert c["action"] == "next_candidate"


def test_parser_drift_is_rescue_for_search():
    out = healer.media_failure("pexels", "stock", "parser drift", "search")
    assert out["action"] == "rescue_search"


def test_invalid_media_is_parser_drift():
    assert healer.classify_error("moov atom not found") == "parser_drift"
    assert healer.classify_error("Requested format is not available") == "parser_drift"
    assert healer.classify_error("no video stream") == "parser_drift"
    assert healer.classify_error("HTTP 404 Not Found") == "parser_drift"


def test_fast_admission_does_not_sleep_when_healthy():
    healer.media_success("youtube", "music")
    t0 = time.perf_counter()
    for _ in range(1000):
        healer.media_admit("youtube", "music")
    assert time.perf_counter() - t0 < 0.05
