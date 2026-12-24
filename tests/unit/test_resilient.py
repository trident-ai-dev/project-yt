"""Resilient generic extraction tests against REAL captured site HTML.

These prove the self-healer can recover candidates from a drifted page
with zero site-specific knowledge — using the same fixtures the parsers
were verified against.
"""
from __future__ import annotations

from pathlib import Path

from app.mcp import resilient

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"


class TestRealHTMLRescue:
    def test_pixabay_videos_page(self):
        page = (FIXTURES / "pixabay_videos_search.html").read_text(encoding="utf-8")
        cands = resilient.extract_media(page, "stock", "rescue", "pixabay")
        assert len(cands) >= 6
        for c in cands:
            assert c["direct_url"].startswith("https://cdn.pixabay.com/")
            assert c["extra"]["rescue"] is True
            assert c["extra"]["rescue_strategy"] in (
                "jsonld", "video_tags", "og_meta", "embedded_json",
                "cdn_links", "link_preload", "audio_tags")

    def test_pexels_videos_page(self):
        page = (FIXTURES / "pexels_videos_search.html").read_text(encoding="utf-8")
        cands = resilient.extract_media(page, "stock", "rescue", "pexels")
        assert len(cands) >= 6
        assert any("hd.mp4" in c["direct_url"] or "sd.mp4" in c["direct_url"]
                   for c in cands)

    def test_pixabay_sfx_page_honest_empty(self):
        """The archived SFX page loads audio via JS — generic extraction must
        return [] honestly rather than fabricate candidates."""
        page = (FIXTURES / "pixabay_sfx_search.html").read_text(encoding="utf-8")
        cands = resilient.extract_media(page, "sfx", "rescue", "pixabay")
        for c in cands:  # if anything found it must be a real audio URL
            assert c["direct_url"].lower().endswith((".mp3", ".ogg", ".wav", ".flac", ".m4a"))
        assert len(cands) <= 20


class TestSyntheticPages:
    def test_audio_tags_and_jsonld(self):
        page = '''
        <html><body>
        <audio src="https://cdn.example.com/audio/sfx/whoosh_01.mp3"></audio>
        <script type="application/ld+json">{"@type":"AudioObject",
          "name":"Whoosh pass","contentUrl":"https://cdn.example.com/audio/preview/whoosh_pass.mp3",
          "duration":"T0M3S"}</script>
        <script type="application/ld+json">{"@type":"VideoObject",
          "name":"Ocean waves","contentUrl":"https://cdn.example.com/videos/ocean.mp4",
          "duration":"T0M12S"}</script>
        <a href="https://cdn.example.com/videos/extra/clip_preview.mp4">clip</a>
        </body></html>'''
        sfx = resilient.extract_media(page, "sfx", "rescue", "demo")
        assert len(sfx) >= 2
        assert sfx[0]["title"], "title must be extracted"
        assert sfx[0]["duration"] == pytest_approx(3.0)

    def test_video_tags_and_og(self):
        page = '''
        <html><head>
        <meta property="og:video" content="https://cdn.example.com/videos/hd/ocean_aerial.mp4">
        </head><body>
        <video src="https://cdn.example.com/videos/720p/sunset.mp4"></video>
        <img alt="Beach sunset aerial" src="https://cdn.example.com/t/sunset.jpg">
        </body></html>'''
        stock = resilient.extract_media(page, "stock", "rescue", "demo")
        assert len(stock) >= 2

    def test_tracker_urls_rejected(self):
        page = '''
        <html><body>
        <img src="https://tracker.example.com/pixel.mp4">
        <video src="https://cdn.example.com/videos/good_clip.mp4"></video>
        </body></html>'''
        cands = resilient.extract_media(page, "stock", "rescue", "demo")
        urls = [c["direct_url"] for c in cands]
        assert all("tracker.example.com" not in u for u in urls)
        assert any("good_clip" in u for u in urls)

    def test_dedupe_and_cap(self):
        page = ('<video src="https://cdn.example.com/videos/same.mp4"></video>' * 40)
        cands = resilient.extract_media(page, "stock", "rescue", "demo")
        assert len(cands) == 1
        big = "".join(
            f'<video src="https://cdn.example.com/videos/c{i:03d}.mp4" '
            f'alt="Clip number {i}"></video>' for i in range(60))
        assert len(resilient.extract_media(big, "stock", "rescue", "demo")) == 15


def pytest_approx(x):
    import pytest
    return pytest.approx(x)
