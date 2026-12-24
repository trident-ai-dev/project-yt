"""Media Control Plane (MCP): scraper plugins for stock footage, SFX and music.
Extensible registry — adding a new scraper requires no changes anywhere
else in the system.

This module is deliberately LAZY (PEP 562).

Why: the previous version ran `from .universal import ...` in the module body,
which executed `import yt_dlp` at package-initialisation time and registered
all 1751 extractors. Every `app.mcp.*` import paid for it — measured 1487
modules, 80 MB RSS and 1.63 s, including `app.mcp.heal_math`, which is pure
stdlib and needs none of it.

Measured after this change (with `universal_source`'s deferred search-key
assertion): `import app.mcp.heal_math` loads 108 modules, 16 MB, 0.098 s, and
`yt_dlp` is absent from `sys.modules` entirely.

Rules for editing this file:
  * Never put an eager `from .submodule import Name` in the body. That
    reintroduces the whole cost this file exists to avoid.
  * Resolve submodules with `importlib.import_module(".x", __name__)`. Using
    `from . import x` here re-enters `__getattr__` and raises RecursionError
    (measured).
  * Every public name must appear in `_REEXPORTS`. An unknown attribute must
    raise AttributeError immediately — scanning every submodule to resolve a
    typo would import all of them, including yt_dlp.
"""
from __future__ import annotations

import importlib
import sys
from typing import Any

# Two kinds of lazy name, and conflating them is a real bug:
#
#   _SUBMODULES  `from app.mcp import rank` must give the MODULE. Returning
#                `getattr(module, "rank")` instead would hand back the `rank`
#                FUNCTION that lives inside the rank module - measured, this
#                broke 90 tests with "'function' object has no attribute
#                'score_candidate'".
#   _REEXPORTS   `from app.mcp import BaseScraper` must give the object the
#                named submodule defines.
_SUBMODULES: dict[str, str] = {
    "base": ".base",
    "heal_intel": ".heal_intel",
    "heal_math": ".heal_math",
    "heal_synth": ".heal_synth",
    "healer": ".healer",
    "meta_search": ".meta_search",
    "normalize": ".normalize",
    "prerate": ".prerate",
    "rank": ".rank",
    "registry": ".registry",
    "resilient": ".resilient",
    "audio_styles": ".audio_styles",
    "feedparse": ".feedparse",
    "select": ".select",
    "universal": ".universal",
    "universal_source": ".universal_source",
    "reach": ".reach",
    "licence": ".licence",
    "freesources": ".freesources",
}

_REEXPORTS: dict[str, str] = {
    # .base
    "BaseScraper": ".base",
    "CATEGORIES": ".base",
    "make_candidate": ".base",
    # .registry
    "check_health": ".registry",
    "get": ".registry",
    "health_all": ".registry",
    "health_snapshot": ".registry",
    "is_enabled": ".registry",
    "list_scrapers": ".registry",
    "parallel_search": ".registry",
    "register": ".registry",
    "set_enabled": ".registry",
    # scrapers
    "SyntheticStockScraper": ".scrapers.stock_synthetic",
    "SyntheticSfxScraper": ".scrapers.sfx_synthetic",
    "SyntheticMusicScraper": ".scrapers.music_synthetic",
    "UniversalMusicScraper": ".universal",
    "UniversalStockScraper": ".universal",
    "UniversalSfxScraper": ".universal",
}


def __getattr__(name: str) -> Any:
    # Submodule first: `app.mcp.rank` is the module, even though the module
    # also defines a `rank` attribute.
    mod_name = _SUBMODULES.get(name)
    if mod_name is not None:
        module = importlib.import_module(mod_name, __name__)
        globals()[name] = module
        return module
    mod_name = _REEXPORTS.get(name)
    if mod_name is not None:
        module = importlib.import_module(mod_name, __name__)
        value = getattr(module, name)
        globals()[name] = value
        return value
    # Fail loudly and cheaply. Do NOT scan submodules: that would import every
    # one of them, including the yt_dlp-backed ones.
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(list(_SUBMODULES) + list(_REEXPORTS)
                      + ["load_builtin_scrapers", "__all__"]))


def load_builtin_scrapers() -> None:
    """Register all bundled scrapers (idempotent).

    Resolves the scraper classes through `__getattr__` rather than by bare
    name: PEP 562 module `__getattr__` fires only on *attribute access from
    outside* the module. A bare `SyntheticStockScraper` reference inside this
    function is a normal global lookup, which would raise NameError now that
    the eager imports are gone.
    """
    _mod = sys.modules[__name__]
    for name in (
        "SyntheticStockScraper", "SyntheticSfxScraper", "SyntheticMusicScraper",
        "UniversalStockScraper", "UniversalSfxScraper", "UniversalMusicScraper",
    ):
        cls = getattr(_mod, name)
        try:
            if getattr(_mod, "get")(cls.id) is None:
                getattr(_mod, "register")(cls())
        except ValueError:
            pass


__all__ = [
    "BaseScraper", "CATEGORIES", "make_candidate",
    "register", "get", "list_scrapers", "is_enabled", "set_enabled",
    "UniversalStockScraper", "UniversalSfxScraper", "UniversalMusicScraper",
    "parallel_search", "health_snapshot", "health_all", "check_health",
    "normalize", "rank", "select", "load_builtin_scrapers",
]
