"""Synthetic music scraper (offline demo) — synthesizes real music beds."""
from __future__ import annotations


from ...ids import digest
from ...media import ffmpeg
from ..base import BaseScraper, make_candidate

MOODS: dict[str, dict] = {
    "calm": {"tags": ["calm", "relaxing", "ambient", "peaceful", "soft", "meditation", "slow"]},
    "epic": {"tags": ["epic", "cinematic", "dramatic", "orchestral", "powerful", "trailer"]},
    "upbeat": {"tags": ["upbeat", "happy", "energetic", "pop", "cheerful", "fast", "bright"]},
    "mysterious": {"tags": ["mysterious", "dark", "suspense", "tense", "noir", "eerie"]},
    "warm": {"tags": ["warm", "acoustic", "cozy", "mellow", "gentle", "heartfelt"]},
}


class SyntheticMusicScraper(BaseScraper):
    id = "music_synthetic"
    name = "Synthetic Music (offline demo)"
    category = "music"
    is_synthetic = True
    requires_network = False

    def search(self, query: str, opts: dict | None = None) -> list[dict]:
        tokens = [t.lower() for t in str(query).split() if len(t) > 2]
        matches: list[tuple[str, int]] = []
        for mood, meta in MOODS.items():
            score = sum(1 for tok in tokens if any(tok in tag or tag in tok for tag in meta["tags"]))
            if score:
                matches.append((mood, score))
        matches.sort(key=lambda m: -m[1])
        if not matches:
            matches = [("calm", 0)]
        out = []
        for i, (mood, _s) in enumerate(matches[:3]):
            meta = MOODS[mood]
            duration = 60 + i * 30
            out.append(make_candidate(
                digest(f"synthetic-music:{mood}"), self.id, self.category,
                source="synthetic",
                title=f"{mood.title()} Ambience Bed",
                keywords=[mood] + meta["tags"][:4],
                tags=meta["tags"], type="audio",
                duration=duration, width=None, height=None,
                bpm=None, page_url=f"synthetic://music/{mood}",
                direct_url=f"synthetic://music/{mood}",
                author="Project YT Synthetic", license="CC0 (synthetic)",
                format="mp3", extra={"mood": mood},
            ))
        return out

    def health(self) -> dict:
        return ({"status": "ok", "message": "ffmpeg generator ready"} if ffmpeg.available()
                else {"status": "broken", "message": "ffmpeg missing"})

    def download(self, candidate: dict, dest: str, opts: dict | None = None) -> dict:
        mood = candidate.get("extra", {}).get("mood", "calm")
        duration = float((opts or {}).get("duration") or candidate.get("duration") or 60)
        ffmpeg.generate_synthetic_music(mood, dest, duration)
        import os
        return {"path": dest, "size_bytes": os.path.getsize(dest)}
