"""Generate a realistic narration for the E2E demo using gTTS.

Produces a multi-part spoken narration (~4-5 min) and concatenates it into
a single mp3. Used by the real end-to-end smoke test (real transcription,
real ffmpeg rendering).
"""
from __future__ import annotations

import os
import subprocess
import sys


# A narration designed so its vocabulary maps to the stock themes/scrapers:
# ocean, forest, mountains, desert, city, space, sunset, technology, energy.
SECTIONS = [
    ("intro", """The ocean is the oldest storyteller on Earth. For billions of years,
waves have risen and fallen across a distant horizon, shaping coastlines and carrying
the memory of every storm. Scientists who study the sea say that we have explored less
than five percent of its depths. Hidden beneath the surface, canyons plunge into darkness,
creatures glow with their own light, and currents circle the globe like slow rivers in
the sky of the deep."""),
    ("forest", """From the water, we travel inland, into the forest. Ancient trees breathe
quietly under the open sky. A single hectare of woodland can hold hundreds of species,
from tiny mosses to towering canopies. Forests are not just collections of trees; they are
living networks. Underground, roots and fungi exchange water and nutrients in a silent
partnership that scientists now compare to the internet of the natural world. When the
wind moves through the leaves, the whole forest seems to whisper at once."""),
    ("mountains", """Beyond the treeline, the mountains stand guard over silent valleys.
These peaks were pushed upward by forces deep inside the planet, and they are still
rising, a few millimeters every year. At high altitude, the air grows thin and the sky
turns a deeper blue. Snowfields glow at sunrise, and glaciers carve the rock with a
patience measured in millennia. Climbing a mountain is one of the oldest human rituals,
a way of testing courage against the scale of the Earth itself."""),
    ("desert", """But not every landscape is green or white. The desert keeps its ancient
secrets under dunes that move with the wind. By day, the heat shimmers above the sand.
By night, the temperature plunges, and the sky fills with more stars than the eye can
count. Life here is a masterclass in adaptation. Seeds wait for years for a single rain.
Creatures emerge only in the cool hours. The desert is not empty. It is patient, precise,
and quietly alive."""),
    ("city", """Then there is the city, humming with electric life at night. Millions of
people live and work in towers of glass and steel. Traffic flows along streets like blood
through veins, and every window holds a story. Cities are engines of invention, where
ideas collide and new cultures are born. They consume enormous energy, but they also
concentrate human creativity in a way no other environment can. The city never truly
sleeps. It only changes rhythm."""),
    ("space", """And above every ocean, forest, mountain, desert, and city, space expands
without end beyond the sky. Our planet is a blue marble suspended in the dark. The light
from distant stars has traveled for thousands of years to reach our eyes. Astronomers now
study planets around other suns, searching for atmospheres and oceans like our own. The
universe is vast beyond imagination, and yet here we are, telling its story in words and
pictures, carried forward by curiosity."""),
    ("outro", """From the waves of the ocean to the glow of the stars, our world is a
single connected story. Water cycles through clouds and rivers and seas. Energy flows
through every wire and every leaf. And we, with our tools and our questions, are part of
it all. Thank you for joining this journey across the planet and beyond. Keep exploring,
keep asking questions, and never stop looking up."""),
]


def synthesize(out_path: str, slow: bool = False) -> str:
    try:
        from gtts import gTTS
    except ImportError:
        print("gTTS not installed: pip install gTTS", file=sys.stderr)
        sys.exit(2)
    parts = []
    for i, (name, text) in enumerate(SECTIONS):
        part = out_path + f".part{i}.mp3"
        print(f"[{i + 1}/{len(SECTIONS)}] synthesizing section '{name}' "
              f"({len(text.split())} words)…")
        gTTS(text=text, lang="en", slow=slow).save(part)
        parts.append(part)
    # concatenate
    lst = out_path + ".list.txt"
    with open(lst, "w", encoding="utf-8") as fh:
        for p in parts:
            fh.write(f"file '{os.path.abspath(p)}'\n")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "concat", "-safe", "0", "-i", lst,
                    "-c:a", "libmp3lame", "-b:a", "192k", out_path], check=True)
    for p in parts + [lst]:
        try:
            os.unlink(p)
        except OSError:
            pass
    print(f"narration written: {out_path}")
    return out_path


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default="/tmp/yt_narration.mp3")
    args = ap.parse_args()
    synthesize(args.out)
