# Project YT promo — QA sheet

Date: 2027-01-01. QA run on the final encoded MP4 after the last fix and rerender.

## Deliverables

| File | Size | SHA-256 |
| --- | ---: | --- |
| `releases/ProjectYT-Promo-1080p.mp4` | 25,628,427 bytes | `bb79097c595e699917dd4d4091cab4334b0e9acc9f7b514ba04f60178d76aaf6` |
| `releases/ProjectYT-Promo-poster.jpg` | 133,052 bytes | `37553ca44c2799f72b5087b616afeae780fe0581e57ca487fddf66eadb20e6da` |

Poster frame: 36.0 s of the final video, 1920×1080 JPEG.

## Result

| Check | Result | Evidence |
| --- | --- | --- |
| Container and streams | PASS | MP4, 40.000 s, 25,628,427 bytes, 5.13 Mbit/s overall |
| Video | PASS | H.264 High, yuv420p, 1920×1080, 30 fps, 1,200 frames, 40.000 s, 4.92 Mbit/s |
| Audio | PASS | AAC LC, 48 kHz, stereo, 40.000 s, 196.8 kbit/s |
| Fast start | PASS | `moov` written before media data (`+faststart`) |
| Loudness | PASS | −15.3 LUFS integrated; LRA 1.6 LU; true peak −2.3 dBFS |
| Silence gaps | PASS | None at −42 dB for 0.7 s or longer. Music bed runs through the full 40 s |
| Frames decoded and scanned | PASS | All 1,200 frames |
| Near-black frames | PASS | Only frames 0–3 and 1195–1199, from the planned open and close fades |
| Exact duplicate frames | PASS | 0 |
| Frozen or stuck frames | PASS | None. Twenty calm holds (11–33 frames, longest 1.1 s) have small pixel change at 160×90; rechecked at 480×270 and confirmed as subtle particle drift and small pulses, not decoder freezes |
| Cut points | PASS | Scene cuts land at 4.42, 9.72, 13.82, 19.16, 21.24, 22.84, 25.90, 29.06, 31.46 s, plus the internal MIT phase at 27.18 s |
| Browser console and page errors | PASS | 0 page errors in the final render log |
| Visual review | PASS | 40-frame sheet from the final MP4 plus full-resolution stills across every scene and at cuts |

Machine-readable scan: [`qa/qa-report.json`](qa/qa-report.json).  
Final contact sheet (one frame per second, 5×8 grid): [`qa/contact-sheet.jpg`](qa/contact-sheet.jpg).

## Story and scene timing

| Time | Scene | Beat shown |
| --- | --- | --- |
| 0.00–4.42 | Intro | Icon, title, tagline, feature pills, platform line |
| 4.42–9.72 | 01 / Capture | Narration upload card, live waveform, transcript panel, word timing, four-part plan |
| 9.72–13.82 | 02 / Acquire | Search bar, three ranked media cards with verified badges, source chips |
| 13.82–19.16 | 03 / Edit | Multi-track timeline, playhead, captions, camera motion, color and audio callouts |
| 19.16–21.24 | 04 / Review | Three verified asset rows, 0→100% readiness ring, “Proceed to render” button |
| 21.24–22.84 | 05 / Track | Seven live stage nodes, progress line, live log panel |
| 22.84–25.90 | 06 / Export | Finished phone mockup, export progress, saved-to-Downloads card, floating chips |
| 25.90–29.06 | 07 / Built in the open | Termux terminal and on-device engine; then MIT license card and repository facts |
| 29.06–31.46 | Kinetics | FAST. CLEAR. YOURS. with supporting lines |
| 31.46–40.00 | Outro | Icon, title, tagline, GitHub button, URL, license line, final fade |

## Narration, music and sound

- Narration: edge-tts voice `en-US-BrianNeural`, rate `+4%`, 95 word boundaries. Source text: [`narration.txt`](narration.txt). Timings: [`audio/words.json`](audio/words.json). Settings: [`audio/voice.json`](audio/voice.json). Voice duration: 36.576 s.
- Original music: synthesized with NumPy/SciPy in [`make_audio.py`](make_audio.py) at 112 BPM. No stock music or samples.
- Sound effects: five code-synthesized cues (`whoosh`, `impact`, `click`, `chime`, `riser`) placed on the scene beats.
- Final mix: 48 kHz stereo, 40.000 s, peak 0.7786 before encoding.
- Captions are burned into the picture and keyed to the word timing data.
- Limit: audio was checked with the loudness meter, true-peak meter, silence scan and waveform construction. I did not audition it by ear.

## Defects found during QA and fixed before release

| # | Defect | Fix | Status |
| --- | --- | --- | --- |
| 1 | Canvas export blocked by browser security (icon loaded from `file://`) | Served the promo over a local loopback HTTP server in `preview.py` and `render.py` | Fixed |
| 2 | Headless browser could not start: missing system libraries and font config, no root | Extracted only the needed Debian libraries into a local folder and used a local `FONTCONFIG_FILE` with Poppins. No system files changed | Fixed |
| 3 | Review scene crashed at 20.5 s: `r[5] is not a function` | Rows have five fields; changed the icon call to `r[4]` | Fixed |
| 4 | Top-left brand mark collided with scene chapter label; top-right “MOTION REEL 2027” ran off screen | Removed the duplicate brand mark in chapter scenes; right-aligned the status label to the 96 px margin | Fixed |
| 5 | Missing arrow glyphs in “Plan → production …” | Replaced arrows with supported middle-dot separators | Fixed |
| 6 | Verified badge covered the first card’s `00:12` duration pill; bottom “every asset checked” sat against the screen edge | Moved the duration pill left; measured the bottom text and aligned it to the right margin | Fixed |
| 7 | Timeline music file names sat on top of the waveform bars | Moved labels into a clear left block and started bars after them | Fixed |
| 8 | Review note straddled the left card and the right readiness card | Centered the note at x = 1494 inside the right card | Fixed |
| 9 | Export phone: app title, progress bar and status drew over the video preview; phone was half off-screen; header tag collided with the phone | Shortened the preview, placed app rows below it, centered the phone on screen, and hid the header tag during the export scene | Fixed and rechecked in the final MP4 |
| 10 | Text `✓` rendered as tofu boxes in Termux logs, server lines and repo line | Replaced with drawn vector check marks; play icon drawn with the vector helper | Fixed |
| 11 | Outro tags STAR / FORK / BUILD were hidden under the caption pill | Removed the tags; URL and license line stay | Fixed |
| 12 | Neighbouring scenes drew together around cuts, stacking headlines and labels | Draw exactly one active scene per timestamp, with a short dark wash and the light sweep on each cut | Fixed and checked at cut frames |

First full render was inspected and defect 9 was found in it. The video was rerendered, then all checks in this sheet were rerun on the new file.

## Visual review log

- Contact sheet from the final MP4: 40 frames at 1 s spacing, all read at 384×216.
- Full-resolution stills from the final MP4: 23.6 s and 24.9 s (recheck of defect 9), plus earlier final-candidate stills at 3.4, 6.4, 8.8, 10.6, 14.7, 17.9, 22.3, 23.6, 25.1, 28.9, 29.9, 31.2 and 37.0 s.
- Cut-frame stills inspected: 4.41/4.43/4.55, 9.71/9.73/9.85, 13.81/13.83/13.95, 19.15/19.17/19.30, 21.23/21.25, 22.83/22.85, 25.89/25.91, 29.05/29.07, 31.45/31.47 s.
- Checked for: text overlap, clipped text, missing glyphs, off-screen cards, low contrast, cut stacking, missing captions, broken transitions, layout drift.
- Short transition dips stay dark for about 4–6 frames at 4.42 s and 31.46 s. This is the intended dip-and-wipe.
- All-frame visual inspection at full resolution was not done. The automated scan covers every frame for black frames, duplicates and motion; full-resolution review used the sampled frames above.

## Rebuild and recheck

```bash
# From the repository root, with the build inputs in promo/audio/
python3 promo/make_audio.py --reuse
python3 promo/render.py --out releases/ProjectYT-Promo-1080p.mp4
python3 promo/qa_check.py releases/ProjectYT-Promo-1080p.mp4
sha256sum -c releases/SHA256SUMS.txt
```

Scan values recorded from the final file:

- Mean luma: 0.98 (min) to 49.29 (max) on a 0–255 scale; overall mean 30.17.
- Near-black frames: 9 total (frames 0, 1, 2, 3, 1195, 1196, 1197, 1198, 1199).
- Largest frame changes: 31.47 s (outro cut), 13.83 s (edit cut), 22.87 s (export cut), 25.90 s (open-source cut), 21.27 s (live-stage cut). All are planned cuts.
- Encoded audio: −15.3 LUFS integrated, −2.3 dBFS true peak, 1.6 LU loudness range.
