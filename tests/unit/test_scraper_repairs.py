"""Repairs to scrapers that were silently returning unusable candidates, and
the audit that makes such a failure visible.

Every one of these bugs produced candidates that *looked* fine: a healthy
count, valid URLs, status "ok". What was missing was the content, and nothing
in the system was measuring content.
"""

# NOTE: classes that imported app.mcp.scrapers.{stock_pexels,stock_pixabay,
# audio_mixkit,sfx_freesound,stock_vidsplay} were removed here. Those modules do not exist;
# the per-site scraper layer was replaced by app/mcp/universal_source.py, the
# yt-dlp stocksearch plugin and app/mcp/resilient.py. The tests could not
# import, so they asserted nothing while inflating apparent coverage. The live
# replacements are covered by test_source_selection.py and test_bugscan_detectors.py.

from app.mcp.base import audit_candidates


# ------------------------------------------------------------------ auditing

class TestAuditCandidates:
    def test_empty_set(self):
        a = audit_candidates([])
        assert a == {"n": 0, "richness": 0.0, "missing": {}, "implausible": []}

    def test_fully_populated_scores_one(self):
        a = audit_candidates([{"candidate_id": "a", "category": "sfx",
                               "title": "t", "direct_url": "u",
                               "duration": 5.0, "keywords": ["x"]}])
        assert a["richness"] == 1.0 and not a["missing"]

    def test_skeletal_result_is_scored_low_not_one(self):
        """The freesound/mixkit state: items arrive, fields do not."""
        a = audit_candidates([{"candidate_id": "a", "category": "sfx",
                               "title": "", "direct_url": "u",
                               "duration": None, "keywords": []}])
        assert a["richness"] < 0.5
        assert set(a["missing"]) >= {"title", "duration", "keywords"}

    def test_unit_error_is_flagged(self):
        """Milliseconds published as seconds: a 7s gate reading as 7337s."""
        a = audit_candidates([{"candidate_id": "x", "category": "sfx",
                               "title": "t", "direct_url": "u",
                               "duration": 7337.0, "keywords": ["k"]}])
        assert a["implausible"] and "7337.0" in a["implausible"][0]

    def test_a_short_item_in_music_results_is_not_an_error(self):
        """Openverse's audio endpoint does not separate music from SFX and
        legitimately returns 3-second items to a music query."""
        a = audit_candidates([{"candidate_id": "x", "category": "music",
                               "title": "t", "direct_url": "u",
                               "duration": 3.0, "keywords": ["k"]}])
        assert not a["implausible"]

    def test_absurd_pixel_dimension_is_flagged(self):
        a = audit_candidates([{"candidate_id": "x", "category": "stock",
                               "title": "t", "direct_url": "u",
                               "duration": 5.0, "keywords": ["k"],
                               "width": 99999}])
        assert a["implausible"]


# --------------------------------------------------------------- mixkit fixes

FS_BLOCK_ORDER_LATE = '''
<div class="bw-player" data-sound-id="1" data-username="bob"
     data-title="Horror Drone" data-duration="92.2002"
     data-samplerate="44100.0" data-mp3="https://freesound.org/a.mp3"></div>
<div class="bw-player" data-sound-id="2" data-username="ann"
     data-title="Second Sound" data-duration="41.5"
     data-samplerate="48000.0" data-mp3="https://freesound.org/b.mp3"></div>
'''
# same data, attributes in the OLD order the parser was written against
FS_BLOCK_ORDER_EARLY = FS_BLOCK_ORDER_LATE.replace(
    'data-title="Horror Drone" data-duration="92.2002"\n     data-samplerate="44100.0" data-mp3="https://freesound.org/a.mp3"',
    'data-mp3="https://freesound.org/a.mp3" data-duration="92.2002"\n     '
    'data-samplerate="44100.0" data-title="Horror Drone"')




class _SparseScraper:
    """A scraper whose parser has silently stopped populating fields."""
    id = "sparse_probe"
    name = "sparse"
    category = "sfx"
    is_synthetic = False

    def search(self, query, opts=None):
        return [{"candidate_id": "c%d" % i, "category": "sfx",
                 "title": "", "direct_url": "https://x/%d.mp3" % i,
                 "duration": None, "keywords": []} for i in range(6)]


class _RichScraper(_SparseScraper):
    id = "rich_probe"

    def search(self, query, opts=None):
        return [{"candidate_id": "c%d" % i, "category": "sfx",
                 "title": "Sound %d" % i, "direct_url": "https://x/%d.mp3" % i,
                 "duration": 5.0 + i, "keywords": ["a"]} for i in range(6)]


class _BrokenScraper(_SparseScraper):
    id = "broken_probe"

    def search(self, query, opts=None):
        raise RuntimeError("403 blocked")


class TestParsedHealth:
    def _probe(self, scraper):
        from app.mcp.base import BaseScraper
        return BaseScraper.parsed_health(scraper, "whoosh", "sounds")

    def test_sparse_parse_is_degraded_not_ok(self):
        """The whole point: this used to report ok with a healthy count."""
        h = self._probe(_SparseScraper())
        assert h["status"] == "degraded"
        assert "fields populated" in h["message"]

    def test_rich_parse_is_ok(self):
        h = self._probe(_RichScraper())
        assert h["status"] == "ok"
        assert "100% fields populated" in h["message"]

    def test_a_search_that_raises_is_degraded(self):
        h = self._probe(_BrokenScraper())
        assert h["status"] == "degraded"
        assert "403" in h["message"]

    def test_zero_results_is_degraded(self):
        class _Empty(_SparseScraper):
            id = "empty_probe"

            def search(self, query, opts=None):
                return []
        h = self._probe(_Empty())
        assert h["status"] == "degraded"


# ------------------------------------------------------------- vidsplay fix
