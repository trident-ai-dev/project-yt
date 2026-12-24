"""Regression tests for multi-source, real SFX discovery."""
from app.mcp import freesources
from app.mcp import universal_source


def test_zapsplat_parser_keeps_real_result_title_and_license_note(monkeypatch):
    media_url = "https://www.zapsplat.com/wp-content/uploads/2026/10/vintage-rotary-phone-ringing.mp3"
    page = (
        "<html><body><h3>Vintage Rotary Phone Ringing</h3>"
        f'<audio><source src="{media_url}"></audio></body></html>'
    ).encode()
    monkeypatch.setattr(freesources, "_get", lambda *args, **kwargs: page)

    rows = freesources.zapsplat("phone ringing", limit=3)

    assert rows
    assert rows[0]["url"] == media_url
    assert "phone" in rows[0]["title"].lower()
    assert rows[0]["source"] == "zapsplat"
    assert rows[0]["license_note"]


def test_archive_sfx_adapter_accepts_only_declared_reusable_license(monkeypatch):
    monkeypatch.setattr(universal_source, "_throttle", lambda *args, **kwargs: True)
    monkeypatch.setattr(universal_source, "_report", lambda *args, **kwargs: None)
    engine = universal_source.UniversalSource()
    license_url = "https://creativecommons.org/licenses/by/4.0/"

    def fake_get(url, site=None, kind="video"):
        if "advancedsearch.php" in url:
            return {"response": {"docs": [
                {"identifier": "phone-sfx-test", "title": "Rotary phone ringing"},
            ]}}
        if "/metadata/phone-sfx-test" in url:
            return {
                "metadata": {
                    "title": "Rotary Phone Ringing",
                    "licenseurl": license_url,
                    "description": "A short telephone bell sound.",
                    "subject": ["telephone", "ringing"],
                },
                "files": [
                    {"name": "phone-ring.mp3", "length": "2.4", "size": "12000"},
                ],
            }
        raise AssertionError(f"unexpected test URL: {url}")

    monkeypatch.setattr(engine, "_get", fake_get)
    hits = engine._archive_sfx("rotary phone ring", n=2)

    assert len(hits) == 1
    assert hits[0].source == "archive"
    assert hits[0].kind == "sfx"
    assert hits[0].title == "Rotary Phone Ringing"
    assert hits[0].duration == 2.4
    assert hits[0].license == license_url
    assert hits[0].url.endswith("/phone-ring.mp3")


def test_archive_sfx_rejects_unknown_license_and_unbounded_audio(monkeypatch):
    monkeypatch.setattr(universal_source, "_throttle", lambda *args, **kwargs: True)
    monkeypatch.setattr(universal_source, "_report", lambda *args, **kwargs: None)
    engine = universal_source.UniversalSource()

    def fake_get(url, site=None, kind="video"):
        if "advancedsearch.php" in url:
            return {"response": {"docs": [
                {"identifier": "unlicensed-test", "title": "Telephone ambience"},
            ]}}
        if "/metadata/unlicensed-test" in url:
            return {
                "metadata": {
                    "title": "Telephone ambience",
                    "licenseurl": "",
                },
                "files": [
                    {"name": "long.mp3", "length": "7200", "size": "12000"},
                ],
            }
        raise AssertionError(f"unexpected test URL: {url}")

    monkeypatch.setattr(engine, "_get", fake_get)
    assert engine._archive_sfx("telephone ambience", n=2) == []
