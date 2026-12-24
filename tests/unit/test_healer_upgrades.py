"""Retry budget: a global cap on retry traffic.

Per-scraper backoff cannot see several scrapers failing at once, which is the
realistic outage mode. These tests pin the token bucket's behaviour under
concurrency, which is the only way it can be wrong.
"""
import threading
import time

from app.mcp import healer


class TestRetryBudget:
    def setup_method(self):
        healer.retry_budget_reset()

    def test_burst_is_allowed_then_exhausted(self):
        import time as _t
        rate, cap = healer._budget_rate()
        t0 = _t.time()
        n = sum(healer.retry_budget_allow() for _ in range(500))
        refill = (_t.time() - t0) * rate
        # tokens are granted whole, so the count is floor(cap) plus whatever
        # refilled while the loop ran - NOT cap itself
        assert int(cap) - 1 <= n <= cap + refill + 1, (n, cap, refill)
        assert healer.retry_budget_allow() is False

    def test_concurrent_threads_cannot_exceed_the_budget(self):
        """8 threads x 40 attempts: the whole point is that this is bounded."""
        rate, cap = healer._budget_rate()
        granted = []
        lock = threading.Lock()

        def worker():
            local = 0
            for _ in range(40):
                if healer.retry_budget_allow():
                    local += 1
            with lock:
                granted.append(local)

        ts = [threading.Thread(target=worker) for _ in range(8)]
        t0 = time.time()
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        elapsed = time.time() - t0
        total = sum(granted)
        ceiling = cap + rate * elapsed + 1
        assert total <= ceiling, (total, ceiling)
        assert total < 320, "no throttling happened at all"

    def test_budget_refills_over_time(self):
        for _ in range(500):
            healer.retry_budget_allow()
        assert healer.retry_budget_allow() is False
        rate, _ = healer._budget_rate()
        time.sleep(min(1.5, 1.2 / rate))
        assert healer.retry_budget_allow() is True, "budget never refilled"

    def test_config_drives_the_rate(self, monkeypatch):
        from app import config as app_config
        healer.retry_budget_reset()
        cfg = app_config.load()
        cfg.setdefault("limits", {})["retry_budget_per_min"] = 600
        monkeypatch.setattr(app_config, "load", lambda: cfg)
        rate, cap = healer._budget_rate()
        assert abs(rate - 10.0) < 1e-9
        assert cap == 100.0
