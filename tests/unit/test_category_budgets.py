"""Category-aware politeness budgets (found by the 4-min acceptance run).

Stock and music scrapers share domains (mixkit.co) — the per-SITE
budget was exhausted by stock searches and every music search was
skipped, silently removing the soundtrack. Budgets are now keyed by
site|category.
"""
from __future__ import annotations

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.mcp import heal_intel  # noqa: E402
from app.mcp import healer  # noqa: E402


class _FakeScraper:
    def __init__(self, base: str, category: str):
        self.BASE = base
        self.category = category


class TestCategoryBudgets:
    def test_stock_searches_do_not_starve_music(self, monkeypatch, home):
        stock = _FakeScraper("https://mixkit.co", "stock")
        music = _FakeScraper("https://mixkit.co", "music")

        # exhaust the STOCK budget for the site
        for _ in range(20):
            healer.budget_consume(stock)
        assert healer.politeness_wait(stock) > 0, "stock must be throttled"

        # music on the SAME domain keeps its own budget
        assert healer.politeness_wait(music) == 0.0, (
            "music must not be starved by stock traffic")

    def test_site_key_categories(self):
        s = _FakeScraper("https://coverr.co", "stock")
        m = _FakeScraper("https://coverr.co", "music")
        assert healer._site_key(s) == "coverr.co|stock"
        assert healer._site_key(m) == "coverr.co|music"

    def test_no_site_no_budget(self):
        class _NoSite:
            category = "stock"

        assert healer._site_key(_NoSite()) is None
        assert healer.politeness_wait(_NoSite()) == 0.0

    def test_budget_records_are_category_isolated(self, monkeypatch, home):
        stock = _FakeScraper("https://example-sfx.com", "stock")
        healer.budget_consume(stock)
        healer.budget_consume(stock)
        st = heal_intel.budget_state("example-sfx.com|stock")
        mu = heal_intel.budget_state("example-sfx.com|music")
        assert st["used"] == 2.0
        assert mu["used"] == 0.0
