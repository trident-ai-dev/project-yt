# Project YT promo video

The 40-second promo is rendered from code. It has no AI-generated video frames.

- Final video: [releases/ProjectYT-Promo-1080p.mp4](../releases/ProjectYT-Promo-1080p.mp4)
- Poster: [releases/ProjectYT-Promo-poster.jpg](../releases/ProjectYT-Promo-poster.jpg)
- QA report: [QA.md](QA.md)

## Files

| Path | Purpose |
| --- | --- |
| `index.html` | Ten-scene 1920×1080 Canvas 2D animation with captions and transitions. |
| `narration.txt` | Voiceover script. |
| `audio/voiceover.mp3`, `audio/words.json`, `audio/voice.json` | Narration from edge-tts (`en-US-BrianNeural`, rate `+4%`) and 95 word timings. `voiceover.mp3` and the WAV files are local build inputs, not tracked in git. |
| `make_audio.py` | Code-synthesized original music and five sound effects, plus the 40-second stereo mix. |
| `render.py` | Renders all 1,200 frames in headless Chromium and pipes them to FFmpeg with the audio mix. |
| `preview.py` | Renders sample frames at chosen timestamps for quick checks. |
| `qa_check.py` | Checks streams, every frame, freezes, black frames, loudness and silence. |
| `qa/QA-report.json`, `qa/contact-sheet.jpg` | Machine-readable QA results and a 40-frame sheet from the final MP4. |
| `fonts/` | Poppins Bold, SemiBold and Regular with the OFL license. |

## Rebuild

Requirements: Python 3 with NumPy, SciPy, Pillow and Playwright; Playwright Chromium headless shell; FFmpeg with libx264 and AAC; edge-tts (only to remake narration).

```bash
# From the repository root
python3 -m playwright install chromium-headless-shell
python3 promo/make_audio.py --reuse        # or omit --reuse to synthesize music and SFX again
python3 promo/render.py --out releases/ProjectYT-Promo-1080p.mp4
python3 promo/qa_check.py releases/ProjectYT-Promo-1080p.mp4
```

`render.py` starts a local HTTP server for `index.html` so the canvas can export JPEG frames. The audio mix is 48 kHz stereo. The video is H.264 High, yuv420p, 30 fps, CRF 17, with AAC audio at 192 kbps and fast-start metadata.

Narration is generated outside the repository with edge-tts using the script in `narration.txt`, voice `en-US-BrianNeural`, rate `+4%`, and `boundary="WordBoundary"`. The resulting word events are stored in `audio/words.json`.

On a stripped Linux container, Chromium may need extra libraries and a fontconfig file. This build used a local `FONTCONFIG_FILE` and a local library folder through `LD_LIBRARY_PATH`. No system files were changed.
