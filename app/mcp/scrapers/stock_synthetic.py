"""Synthetic stock-footage scraper (offline demo/testing).

Generates REAL video clips with ffmpeg (layered animated gradients),
so the whole pipeline — including render and QC — exercises genuine
media files. Clearly labelled as synthetic in the UI.
"""
from __future__ import annotations


from ...ids import digest
from ...media import ffmpeg
from ..base import BaseScraper, make_candidate

THEMES: dict[str, dict] = {
    "ocean": {"colors": ["0x013a63", "0x1d6fa5", "0x90e0ef"], "motion": "slow",
              "tags": ["ocean", "sea", "waves", "water", "blue", "coast", "marine", "aerial"]},
    "forest": {"colors": ["0x0a3d2e", "0x2d6a4f", "0x74c69d"], "motion": "slow",
               "tags": ["forest", "trees", "woods", "green", "nature", "jungle", "leaves"]},
    "mountains": {"colors": ["0x2b2d42", "0x8d99ae", "0xedf2f4"], "motion": "slow",
                  "tags": ["mountains", "peaks", "alpine", "snow", "hiking", "landscape", "cliffs"]},
    "desert": {"colors": ["0x9a5b23", "0xe9c46a", "0xf4a261"], "motion": "medium",
               "tags": ["desert", "dunes", "sand", "arid", "heat", "drought", "canyon"]},
    "city": {"colors": ["0x0d1b2a", "0x1b263b", "0x415a77"], "motion": "medium",
             "tags": ["city", "urban", "skyline", "buildings", "street", "traffic", "night", "metropolis"]},
    "space": {"colors": ["0x03045e", "0x023e8a", "0x0077b6"], "motion": "slow",
              "tags": ["space", "stars", "galaxy", "cosmos", "universe", "nebula", "astronomy", "planets"]},
    "sunset": {"colors": ["0x7b2cbf", "0xff6d00", "0xffb703"], "motion": "slow",
               "tags": ["sunset", "dusk", "golden hour", "sky", "warm", "horizon", "evening"]},
    "abstract": {"colors": ["0x10002b", "0x3c096c", "0x9d4edd"], "motion": "medium",
                 "tags": ["abstract", "gradient", "colorful", "art", "texture", "flow", "minimal"]},
    "technology": {"colors": ["0x001219", "0x005f73", "0x0a9396"], "motion": "fast",
                   "tags": ["technology", "tech", "digital", "data", "code", "computer", "circuit", "future", "ai", "software"]},
    "people": {"colors": ["0x343a40", "0x6c757d", "0xced4da"], "motion": "medium",
               "tags": ["people", "community", "crowd", "team", "society", "human", "workers"]},
    "aurora": {"colors": ["0x03071e", "0x00b4d8", "0x90e0ef"], "motion": "slow",
               "tags": ["aurora", "northern lights", "night sky", "polar", "magical", "glow"]},
    "energy": {"colors": ["0x370617", "0xff4d6d", "0xffb3c1"], "motion": "fast",
               "tags": ["energy", "power", "electric", "explosion", "dynamic", "vibrant", "burst"]},
}

THEME_KEYS = list(THEMES.keys())


class SyntheticStockScraper(BaseScraper):
    id = "stock_synthetic"
    name = "Synthetic Stock (offline demo)"
    category = "stock"
    is_synthetic = True
    requires_network = False

    def search(self, query: str, opts: dict | None = None) -> list[dict]:
        tokens = [t.lower() for t in str(query).split() if len(t) > 2]
        matches: list[tuple[str, int]] = []
        for theme_name, theme in THEMES.items():
            score = sum(1 for tok in tokens if any(tok in tag for tag in theme["tags"]))
            if score:
                matches.append((theme_name, score))
        matches.sort(key=lambda m: -m[1])
        if not matches:
            matches = [("abstract", 0)]
        out = []
        for i, (theme_name, _score) in enumerate(matches[:4]):
            theme = THEMES[theme_name]
            for variant in range(3):
                duration = 8.0 + ((i * 3 + variant) % 5) * 3.0
                out.append(make_candidate(
                    digest(f"synthetic:{theme_name}:{variant}"),
                    self.id, self.category,
                    source="synthetic",
                    title=f"{theme_name.title()} Motion {variant + 1}",
                    keywords=[theme_name] + theme["tags"][:5],
                    tags=theme["tags"],
                    type="video", duration=duration,
                    width=1920, height=1080,
                    fps=30, file_size=None,
                    page_url=f"synthetic://stock/{theme_name}/{variant}",
                    direct_url=f"synthetic://stock/{theme_name}/{variant}",
                    author="Project YT Synthetic", license="CC0 (synthetic)",
                    format="mp4",
                    extra={"theme": theme_name, "variant": variant},
                ))
        return out

    def health(self) -> dict:
        ok = ffmpeg.available()
        return ({"status": "ok", "message": "ffmpeg generator ready"} if ok
                else {"status": "broken", "message": "ffmpeg missing"})

    def download(self, candidate: dict, dest: str, opts: dict | None = None) -> dict:
        opts = opts or {}
        theme_name = candidate.get("extra", {}).get("theme", "abstract")
        variant = int(candidate.get("extra", {}).get("variant", 0))
        theme = THEMES.get(theme_name, THEMES["abstract"])
        duration = float(candidate.get("duration") or 10)
        width = int(opts.get("width") or 1280)
        height = int(opts.get("height") or 720)
        fps = int(opts.get("fps") or 30)
        ffmpeg.generate_synthetic_video(theme, dest, duration, width, height, fps,
                                        seed=variant + 1)
        import os
        return {"path": dest, "size_bytes": os.path.getsize(dest)}
