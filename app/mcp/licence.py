"""Licence filtering for footage, SFX and music candidates.

Why exact strings and not a prefix match: the installed yt-dlp YouTube
extractor emits exactly two values. I grepped them out of
`yt_dlp/extractor/youtube/_video.py` and `_tab.py`:

    'Creative Commons Attribution license (reuse allowed)'
    'Standard YouTube License'

So the check is an exact set membership test. A `startswith("Creative
Commons")` heuristic would also accept a hypothetical future string the
extractor invents, which is precisely the case we want to notice.

Fail-closed PER VIDEO, never per scene. An unknown licence value means the
extractor changed under us; that one candidate is dropped and the rest of the
batch proceeds. Aborting the batch would turn one upstream rename into a scene
with no footage at all.

Flat entries carry NO `license` key (verified: a real `ytsearch8:` flat entry
has 21 keys and `license` is not among them). `match_filter` against a missing
field is fail-OPEN - measured 5/5 entries kept - so a licence filter applied at
the flat stage is a silent no-op. That is why this module is a plain Python
predicate over the candidate dict, applied after the metadata that actually
contains a licence is in hand, and not a `match_filter` argument.
"""
from __future__ import annotations

import logging

logger = logging.getLogger("mcp.licence")

#: The only licence value that permits reuse in a published video.
REUSABLE: frozenset[str] = frozenset({
    "Creative Commons Attribution license (reuse allowed)",
})

#: Known, deliberately rejected. Reaching this branch is normal, not an error.
KNOWN_REJECTED: frozenset[str] = frozenset({
    "Standard YouTube License",
})

__all__ = ["REUSABLE", "KNOWN_REJECTED", "is_reusable", "filter_by_licence",
           "licence_verdict"]


def licence_verdict(licence: object) -> str:
    """Classify one licence value.

    Returns "reusable", "rejected" or "unknown". "unknown" is the interesting
    case: the extractor produced a string this build has never seen, so the
    caller should drop the candidate AND log it, because the known-value set
    needs updating.
    """
    if not isinstance(licence, str) or not licence.strip():
        return "unknown"
    if licence in REUSABLE:
        return "reusable"
    if licence in KNOWN_REJECTED:
        return "rejected"
    return "unknown"


def is_reusable(licence: object) -> bool:
    """True only for an exact match against the reusable set."""
    return licence_verdict(licence) == "reusable"


def filter_by_licence(candidates: list[dict], *,
                      key: str = "license",
                      require_known: bool = True,
                      ) -> tuple[list[dict], list[dict]]:
    """Split candidates into (reusable, dropped). Fail closed per video.

    A candidate with no licence information at all is treated as unknown. With
    `require_known` (the default) unknown candidates are dropped - publishing
    an asset whose licence nobody verified is the failure this module exists
    to prevent. Pass `require_known=False` for sources that are licence-clean
    by construction and do not expose the field (archive.org is the example:
    its `/metadata/{id}` response had no `licenseurl` on the item tested).

    Every unknown value is logged at WARNING so a renamed upstream licence
    shows up in the log instead of silently emptying the pool.
    """
    kept: list[dict] = []
    dropped: list[dict] = []
    for c in candidates:
        verdict = licence_verdict(c.get(key))
        if verdict == "reusable":
            kept.append(c)
            continue
        if verdict == "unknown" and not require_known:
            kept.append(c)
            continue
        if verdict == "unknown":
            logger.warning(
                "unrecognised licence value %r on %s - dropping this "
                "candidate only; if this repeats, REUSABLE/KNOWN_REJECTED in "
                "app/mcp/licence.py need updating",
                c.get(key), c.get("url") or c.get("id") or "?")
        dropped.append(c)
    return kept, dropped
