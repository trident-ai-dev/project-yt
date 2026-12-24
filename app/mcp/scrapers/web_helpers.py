"""Robust HTML fetching for the scraper layer.

This module did not exist, which broke two things at once:

  * healer.rescue_empty() imports it to re-fetch a page whose tailored parser
    has drifted, so parser-drift rescue could never run;
  * tests/unit/test_gzip_robust_fetch.py failed at collection with
    ModuleNotFoundError, so the gzip handling it was written to pin down was
    never tested at all.

Two failure modes matter on this device:

  1. Servers that lie about encoding -- a body gzip-compressed but served as
     identity, or the reverse. A naive urlopen().read().decode() raises
     UnicodeDecodeError and the whole scrape is lost.
  2. Cloudflare-style fingerprinting that returns 403 to a plain urllib client
     but 200 to a real browser TLS fingerprint. curl_cffi with impersonation
     is what gets through it from the phone.

So: try stdlib first, tolerate a wrong Content-Encoding, then fall back to
curl_cffi if it is installed. Never raise for a decodable body.
"""
from __future__ import annotations

import gzip
import io
import logging
import zlib

logger = logging.getLogger("mcp.scrapers.web_helpers")

DEFAULT_TIMEOUT = 20

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")


def _decode_body(raw: bytes, content_encoding: str = "") -> str:
    """Decode bytes to text, tolerating a lying or missing Content-Encoding.

    Tries the declared encoding, then sniffs the gzip/zlib magic bytes, then
    falls back to a lossy UTF-8 decode. Returning mangled text beats raising:
    a generic extractor can still find media URLs in it.
    """
    if not raw:
        return ""
    ce = (content_encoding or "").lower()
    attempts: list[bytes] = []
    if "gzip" in ce:
        attempts.append(raw)
    if raw[:2] == b"\x1f\x8b":
        attempts.append(raw)
    if "deflate" in ce or raw[:1] in (b"\x78",):
        attempts.append(raw)
    attempts.append(raw)

    for candidate in attempts:
        for transform in ("gzip", "zlib", "none"):
            try:
                if transform == "gzip":
                    data = gzip.GzipFile(fileobj=io.BytesIO(candidate)).read()
                elif transform == "zlib":
                    data = zlib.decompress(candidate)
                else:
                    data = candidate
            except Exception as exc:
                # Expected: we are probing transforms, most will not apply.
                # Logged at debug so a body that fails every transform is
                # still diagnosable rather than silently mangled.
                logger.debug("%s decode failed: %s", transform, str(exc)[:90])
                continue
            for enc in ("utf-8", "latin-1"):
                try:
                    return data.decode(enc)
                except UnicodeDecodeError:
                    continue
            return data.decode("utf-8", errors="replace")
    return raw.decode("utf-8", errors="replace")


def fetch(url: str, timeout: int = DEFAULT_TIMEOUT,
          headers: dict | None = None) -> str:
    """Fetch a URL and return its body as text. Returns '' on total failure.

    healer.rescue_empty and the parsers depend on this never raising: a failed
    rescue must degrade to "no candidates", not abort the search.
    """
    if not url:
        return ""
    hdrs = {"User-Agent": _UA, "Accept": "text/html,application/xhtml+xml",
            "Accept-Encoding": "gzip, deflate"}
    if headers:
        hdrs.update(headers)

    # stdlib first: no extra dependency, and it works for anything that is not
    # fingerprinting us.
    try:
        import urllib.request
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = _decode_body(r.read(), r.headers.get("Content-Encoding", ""))
            if body:
                return body
    except Exception as exc:
        logger.debug("urllib fetch failed for %s: %s", url, str(exc)[:120])

    # curl_cffi with a browser TLS fingerprint: this is what turns Pexels 403
    # into 200 and Pixabay into a usable page from the phone.
    try:
        from curl_cffi import requests as cffi_requests
        resp = cffi_requests.get(url, headers=hdrs, timeout=timeout,
                                 impersonate="chrome124")
        if resp.status_code == 200:
            return _decode_body(resp.content,
                                resp.headers.get("Content-Encoding", ""))
        logger.debug("curl_cffi fetch %s -> %s", url, resp.status_code)
    except ImportError:
        pass
    except Exception as exc:
        logger.debug("curl_cffi fetch failed for %s: %s", url, str(exc)[:120])
    return ""
