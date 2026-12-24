"""Synthetic SFX scraper (offline demo) — synthesizes real audio files."""
from __future__ import annotations


from ...ids import digest
from ...media import ffmpeg
from ..base import BaseScraper, make_candidate

KINDS: dict[str, dict] = {
    "whoosh": {"duration": 2.5, "tags": ["whoosh", "transition", "swoosh", "wind", "movement"]},
    "boom": {"duration": 3.5, "tags": ["boom", "explosion", "impact", "crash", "bass", "thunder"]},
    "ding": {"duration": 2.0, "tags": ["ding", "chime", "bell", "notification", "sparkle", "bright"]},
    "riser": {"duration": 6.0, "tags": ["riser", "build up", "tension", "climax", "suspense", "launch"]},
    "pulse": {"duration": 3.0, "tags": ["pulse", "heartbeat", "rhythm", "techno", "ticking"]},
    "ambience-noise": {"duration": 20.0, "tags": ["ambience", "room tone", "noise", "background", "air"]},
}


class SyntheticSfxScraper(BaseScraper):
    id = "sfx_synthetic"
    name = "Synthetic SFX (offline demo)"
    category = "sfx"
    is_synthetic = True
    requires_network = False

    def search(self, query: str, opts: dict | None = None) -> list[dict]:
        tokens = [t.lower() for t in str(query).split() if len(t) > 2]
        matches: list[tuple[str, int]] = []
        for kind, meta in KINDS.items():
            score = sum(1 for tok in tokens if any(tok in tag or tag in tok for tag in meta["tags"]))
            if score:
                matches.append((kind, score))
        matches.sort(key=lambda m: -m[1])
        if not matches:
            matches = [("ambience-noise", 0)]
        out = []
        for i, (kind, _s) in enumerate(matches[:3]):
            meta = KINDS[kind]
            out.append(make_candidate(
                digest(f"synthetic-sfx:{kind}"), self.id, self.category,
                source="synthetic",
                title=f"{kind.title().replace('-', ' ')} SFX",
                keywords=[kind.replace('-', ' ')] + meta["tags"][:4],
                tags=meta["tags"], type="audio",
                duration=meta["duration"], width=None, height=None,
                page_url=f"synthetic://sfx/{kind}",
                direct_url=f"synthetic://sfx/{kind}",
                author="Project YT Synthetic", license="CC0 (synthetic)",
                format="mp3", extra={"kind": kind},
            ))
        return out

    def health(self) -> dict:
        return ({"status": "ok", "message": "ffmpeg generator ready"} if ffmpeg.available()
                else {"status": "broken", "message": "ffmpeg missing"})

    def download(self, candidate: dict, dest: str, opts: dict | None = None) -> dict:
        kind = candidate.get("extra", {}).get("kind", "ding")
        duration = float(candidate.get("duration") or 2)
        ffmpeg.generate_synthetic_sfx(kind, dest, duration)
        import os
        return {"path": dest, "size_bytes": os.path.getsize(dest)}
