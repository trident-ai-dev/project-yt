"""Meta-search engine for yt-dlp.

The problem: 1,751 extractors, only 10 can search. The other 1,741 are
URL-only -- they can download from a site but cannot find anything on it.

The insight: a *web* search engine can find URLs on those sites. So:

    query -> DuckDuckGo HTML -> URLs -> keep only the ones yt-dlp's own
    extractor registry says it can handle -> yt-dlp downloads them

That turns 10 searchable sources into as many as the web index knows about,
with no API key and no anti-bot evasion. DuckDuckGo's HTML endpoint is
public and documented; the `ddgs` package does exactly this, but is a
dependency that may not build on Termux, so this uses the stdlib only.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import logging
import re
import threading
import time
import urllib.parse
import urllib.request

logger = logging.getLogger(__name__)

UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64; rv:132.0) "
                    "Gecko/20100101 Firefox/132.0",
      "Accept-Language": "en-US,en;q=0.9"}

# Search endpoints, in the order they are tried. Measured from this machine:
#   bing        200  125114B  135 external links   <-- works
#   startpage   200   22057B    1 external link
#   marginalia  200   37485B    7 external links
#   mojeek      403 Forbidden
#   duckduckgo  202 anti-bot interstitial, 0 results
# So Bing is primary. DuckDuckGo is kept last because it works from
# residential IPs (a phone on mobile data) even though it blocks datacenters.
ENGINES = (
    ("https://www.bing.com/search?q=", None),
    ("https://search.marginalia.nu/search?query=", None),
    ("https://html.duckduckgo.com/html/", "post"),
)

# Search refinements that bias a general web index toward downloadable media.
# Each is appended to the user's query as a separate search.
REFINERS = {
    "video": ["stock footage", "free stock video", "video",
              "filetype:mp4", "archive video"],
    "sfx": ["sound effect", "sfx download", "free sound effect wav",
            "foley sound"],
    "music": ["royalty free music", "free music track", "instrumental",
              "cc music download"],
}

_HREF = re.compile(rb'href="([^"]+)"')
# Bing hides result URLs behind bing.com/ck/a tracking redirects, but prints
# the real one in the <cite> tag as "https://host › path › seg". Rebuild it.
_CITE = re.compile(rb"<cite[^>]*>(.*?)</cite>", re.S)
_TAG = re.compile(rb"<[^>]+>")
_UDDG = re.compile(rb'uddg=([^&"]+)')


# ------------------------------------------------------------- search cache
#
# A healthy search engine answers in 1-3 s, so 25 s is ~10x too long: it is
# pure loss multiplied by every query string in every scene of every attempt.
SEARCH_TIMEOUT_S = 6
# TTL is long because the cache only hits on a byte-identical query string, so
# its value is almost entirely on repeat runs of the same project.
SEARCH_CACHE_TTL_S = 24 * 3600
SEARCH_CACHE_MAX_ENTRIES = 4000

_search_cache: dict[str, tuple[float, list]] = {}
_search_cache_lock = threading.Lock()
_search_cache_loaded = False


def _search_cache_file():
    from .. import paths
    return paths.cache_dir() / "web_search_cache.json"


_search_cache_home: str | None = None


def _search_cache_load() -> None:
    """Load the on-disk search cache once per home (see prerate for why the
    guard is keyed on the path rather than a boolean)."""
    global _search_cache_loaded, _search_cache_home
    here = str(_search_cache_file())
    if _search_cache_loaded and _search_cache_home == here:
        return
    if _search_cache_home != here:
        _search_cache.clear()
    _search_cache_loaded = True
    _search_cache_home = here
    try:
        import json as _json
        raw = _json.loads(_search_cache_file().read_text())
        now = time.time()
        for k, v in (raw or {}).items():
            ts, entries = v
            if now - float(ts) < SEARCH_CACHE_TTL_S:
                _search_cache[k] = (float(ts), entries)
    except FileNotFoundError:
        pass                                    # first run: nothing to load
    except Exception as exc:
        logger.debug("search cache load failed: %s", exc)


def _search_cache_save() -> None:
    try:
        import json as _json
        f = _search_cache_file()
        f.parent.mkdir(parents=True, exist_ok=True)
        items = sorted(_search_cache.items(), key=lambda kv: kv[1][0],
                       reverse=True)[:SEARCH_CACHE_MAX_ENTRIES]
        f.write_text(_json.dumps({k: v for k, v in items}))
    except OSError:
        pass


def _search_cache_get(key: str):
    with _search_cache_lock:
        _search_cache_load()
        hit = _search_cache.get(key)
        if not hit:
            return None
        ts, entries = hit
        if time.time() - ts >= SEARCH_CACHE_TTL_S:
            _search_cache.pop(key, None)
            return None
        return entries


def _search_cache_put(key: str, entries: list) -> None:
    with _search_cache_lock:
        _search_cache_load()
        _search_cache[key] = (time.time(), list(entries))
        if len(_search_cache) % 20 == 0:      # amortise the disk write
            _search_cache_save()


def search_cache_flush() -> None:
    """Persist pending entries. Called at the end of a run."""
    with _search_cache_lock:
        _search_cache_save()


def _decode(raw: bytes) -> str:
    """DuckDuckGo wraps result URLs in a redirect with the target in uddg."""
    if b"uddg=" in raw:
        m = _UDDG.search(raw)
        if m:
            return urllib.parse.unquote(m.group(1).decode("utf-8", "replace"))
    return urllib.parse.unquote(raw.decode("utf-8", "replace"))


def _post(url: str, query: str, timeout: int = 25) -> bytes:
    data = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode()
    req = urllib.request.Request(url, data=data, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _get(url: str, timeout: int) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def web_search(query: str, max_results: int = 30,
               timeout: int | None = None,
               use_cache: bool = True) -> list[tuple[str, str]]:
    """Plain web search. Returns [(url, title)]. No API key.

    Engines are queried CONCURRENTLY, not serially. The old `for endpoint in
    ENGINES` loop meant one hung engine cost a full timeout before the next
    was even tried: 3 engines x 25 s = 75 s of dead wall-clock for a single
    query string. Fanning out with a short per-engine deadline means a hung
    engine costs nothing when another answers.

    Results are cached by exact query string for SEARCH_CACHE_TTL_S. A cache
    keyed on the query string only hits on a BYTE-IDENTICAL query - two
    phrasings that return the same clips are separate misses. That bounds the
    benefit to repeat runs, which is why the TTL is long.
    """
    if timeout is None:
        timeout = SEARCH_TIMEOUT_S
    # Collapse internal whitespace: "foggy  harbour" and "foggy harbour"
    # are the same query to every engine, so they must share a key.
    norm = " ".join(query.split()).lower()
    key = hashlib.sha256(norm.encode()).hexdigest()
    if use_cache:
        cached = _search_cache_get(key)
        if cached is not None:
            return [tuple(x) for x in cached]

    def _fetch(endpoint: str, mode):
        try:
            if mode == "post":
                return _post(endpoint, query, timeout)
            return _get(endpoint + urllib.parse.quote(query), timeout)
        except Exception as exc:
            logger.debug("%s failed: %s", endpoint, exc)
            return None

    pages_by_engine: dict[int, bytes] = {}
    ex = cf.ThreadPoolExecutor(max_workers=len(ENGINES))
    try:
        futs = {ex.submit(_fetch, ep, mode): i
                for i, (ep, mode) in enumerate(ENGINES)}
        deadline = time.monotonic() + float(timeout)
        pending = set(futs)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            done, pending = cf.wait(pending, timeout=remaining,
                                    return_when=cf.FIRST_COMPLETED)
            if not done:
                break
            for fut in done:
                try:
                    html = fut.result()
                except Exception:
                    html = None
                if html:
                    pages_by_engine[futs[fut]] = html
    finally:
        # Do not join a slow search engine after its deadline; pending engine
        # work is abandoned and never blocks the caller.
        ex.shutdown(wait=False, cancel_futures=True)
    pages = [pages_by_engine[i] for i in range(len(ENGINES))
             if i in pages_by_engine]

    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for html in pages:
        for raw in _CITE.findall(html):
            txt = _TAG.sub(b"", raw).decode("utf-8", "replace").strip()
            # Bing joins segments with U+203A (single right angle quote).
            # Split on that ONLY -- splitting on "/" eats the "https://".
            # Bing prints "https://host \u203a seg \u203a seg". Split on the
            # separator, strip each part, rejoin with a single slash. Splitting
            # on "/" instead would eat the "https://".
            txt = txt.replace("\xa0", " ")
            for sep in ("\u203a", "\xbb", "|"):
                if sep in txt:
                    parts = [x.strip() for x in txt.split(sep)]
                    txt = "/".join(x for x in parts if x)
                    break
            if not txt.startswith("http"):
                continue
            u = txt.rstrip("/").replace(" ", "%20")
            if not u.startswith("http") or u in seen:
                continue
            seen.add(u)
            out.append((u, u))
            if len(out) >= max_results:
                break
        if not out:
            for m in _HREF.finditer(html):
                href = m.group(1)
                if href.startswith(b"/") or b"bing.com" in href \
                        or b"microsoft.com" in href:
                    continue
                u = _decode(href)
                if not u.startswith("http") or u in seen:
                    continue
                seen.add(u)
                out.append((u, u))
                if len(out) >= max_results:
                    break
        if len(out) >= max_results:
            break

    if out and use_cache:
        _search_cache_put(key, out)
    return out


class MetaSearch:
    """Find media URLs the web knows about, keep those yt-dlp can handle."""

    def __init__(self, timeout: int = 30, workers: int = 6):
        self.timeout = timeout
        self.workers = workers
        self._ies = None

    def _extractors(self):
        """Every registered extractor, including plugins. Cached."""
        if self._ies is None:
            try:
                from yt_dlp.extractor import gen_extractor_classes
                self._ies = [ie for ie in gen_extractor_classes()
                             if getattr(ie, "_VALID_URL", None)
                             and ie.ie_key() != "Generic"]
            except Exception as exc:
                logger.warning("extractor registry unavailable: %s", exc)
                self._ies = []
        return self._ies

    def who_can_handle(self, url: str) -> str | None:
        """Name the extractor that claims this URL, or None.

        This is the whole point: yt-dlp's own registry decides, so a URL is
        only accepted if something real can download it.
        """
        for ie in self._extractors():
            # _VALID_URL is usually a str but some extractors use a tuple of
            # alternatives; re.match cannot hash a list, so normalise first.
            pat = ie._VALID_URL
            pats = pat if isinstance(pat, (tuple, list)) else (pat,)
            for one in pats:
                if not isinstance(one, str):
                    continue
                try:
                    if re.match(one, url):
                        return ie.ie_key()
                except re.error:
                    continue
        return None

    def search(self, query: str, kind: str = "video",
               limit: int = 20) -> list[dict]:
        """Search the web for `query`, keep URLs yt-dlp can download."""
        refiners = REFINERS.get(kind, [""])
        queries = [f"{query} {r}".strip() for r in refiners]
        raw: list[str] = []
        ex = cf.ThreadPoolExecutor(max_workers=self.workers)
        try:
            futs = {ex.submit(web_search, q, 25, self.timeout): q
                    for q in queries}
            try:
                for fut in cf.as_completed(futs, timeout=self.timeout * 3):
                    try:
                        raw.extend(u for u, _t in fut.result())
                    except Exception as exc:
                        logger.debug("refiner failed: %s", exc)
            except cf.TimeoutError:
                # Same class of bug: a refiner deadline must not abort the
                # caller, it should just mean fewer refined queries.
                logger.debug("refiner budget reached; using %d url(s) so far",
                             len(raw))
        finally:
            ex.shutdown(wait=False, cancel_futures=True)

        hits: list[dict] = []
        seen: set[str] = set()
        for url in raw:
            if url in seen:
                continue
            seen.add(url)
            ie = self.who_can_handle(url)
            if not ie:
                continue
            host = urllib.parse.urlparse(url).netloc
            hits.append({"url": url, "extractor": ie, "host": host,
                         "kind": kind, "query": query})
            if len(hits) >= limit:
                break
        return hits


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    q = " ".join(sys.argv[1:]) or "foggy harbour"
    ms = MetaSearch()
    print(f"extractors in registry: {len(ms._extractors())}")
    for kind in ("video", "sfx", "music"):
        r = ms.search(q, kind=kind, limit=15)
        print(f"\n=== {kind}: {len(r)} yt-dlp-downloadable URLs for {q!r}")
        for x in r[:10]:
            print(f"  {x['extractor']:<22}{x['host']:<26}{x['url'][:52]}")
