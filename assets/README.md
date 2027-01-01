# Bundled assets

Small static files served by the local Project YT server.

| File | Purpose |
| --- | --- |
| `fonts/DejaVuSans-Bold.ttf` | Bundled caption font for FFmpeg drawtext when the phone has no system font. DejaVu fonts use the Bitstream Vera / DejaVu license. |
| `icons/icon-192.png`, `icons/icon-512.png` | PWA and home-screen icons. |
| `sw.js` | Service worker. Caches only the app shell; never caches API, SSE, `/sw.js` or Range requests. |
| `smoke_test.mp3` | Small authored smoke-test narration fixture. |

Runtime uploads, generated media, models, caches and secrets are not stored
here. They live in `PROJECT_YT_HOME` (`~/.project-yt` by default).
