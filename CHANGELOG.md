# Changelog

All notable changes to Project YT. APK files and checksums are listed in
[releases/README.md](releases/README.md).

## 1.2.0 — 2027-01-01

Android app release.

### Fixed

- Re-attach the WebView after the setup screen instead of leaving a blank screen.
- Destroy and recreate a WebView after a renderer crash.
- Pad Android 15 edge-to-edge screens for the status bar, cutout, navigation bar and keyboard.
- Request Termux `RUN_COMMAND` permission so one-tap start works.
- Read cookies on the main thread before a background download.
- Ignore subresource load errors; keep the loading bar on the page view.

### Added

- Auto-connect: setup screen checks the local server and opens the studio when ready.
- Splash screen and top loading bar.
- One-tap **Start Project YT in Termux** with wake lock and `yt` or folder detection.
- **Copy Termux setup commands** button.
- **Open in phone browser** fallback.
- In-app downloader that saves videos to the public Downloads folder (MediaStore on Android 10+, direct file with permission on Android 8–9).
- Multiple file selection when a page asks for it; sanitized, unique download names.

### APK

`ProjectYT-1.2.0.apk` — SHA-256 `dfd40b397dbc0a9d4fc58fb65ac167967ec73dc7483e7599110954fd086d502e`

### Promo video

- `ProjectYT-Promo-1080p.mp4` — 40 s, 1920×1080, 30 fps, H.264 + AAC. Code-rendered motion graphics, captions, original music and sound effects, with edge-tts narration.
- Source, fonts, build scripts and QA report are in [`promo/`](promo/).

## 1.1.1 — 2027-01-01

Repository and pipeline hardening release.

### Fixed

- Strict `config.json` parsing; safe single-key secret updates; corrupt `secrets.json` is never overwritten.
- Storage cleanup stays inside project work folders and keeps learning and provider-health files.
- SFX and music kinds survive retrieval learning snapshots.
- Media API cache has expiry and size limits; Soundza downloads stay on the approved host with redirects off; image search regex fixed.
- Parallel draft renders use copied chunks; chain cache writes are atomic and validated; split encode parts are cleaned on failure; captions use per-chunk files; merge returns draft files; tpad keeps width, height and fps.
- Provider `priority` and `enabled` values are validated; model discovery allows only HTTP/HTTPS and bounds response size; usage rows are sorted.
- UI: SSE reconnect with state resync, retry button recovery, review gate aligned with the server, 500 MB upload limit, escaped dynamic text, visible load errors.
- PWA: network-first shell; API, SSE, `/sw.js` and Range requests are never cached; tolerant install; icons are committed.
- Android: loopback-only cleartext, external links open in the browser, file/content URL access disabled, sanitized unique downloads, lifecycle and single-flight health checks, renderer-crash recovery.
- Architecture document rewritten to match the real `ytv2` pipeline, invariants and split roadmap.

### APK

`ProjectYT-1.1.1.apk` — SHA-256 `fe6000247680635e93527411a93ad0b939664959030315aada7b8d7c87f9b296`

## 1.1.0 — 2027-01-01

First public Android APK release.

### Added

- Native WebView Android shell with Termux setup screen and start button.
- Bundled `DejaVuSans-Bold.ttf` caption font.
- PWA manifest, service worker and icons.
- Public install, privacy, API-key and architecture docs.
- Release APK and build instructions.

### Fixed

- Caption font fallback and drawtext-less render fallback.
- Render recovery phase and cache lease reaping.
- Composite trim timestamp order and concat escaping.
- Sampled decode decoder arguments.
- Search ranking, registry, selection, media API and retrieval fixes.
- README, tests and Android app files.

### APK

`ProjectYT-1.1.0.apk` — SHA-256 `35a48bb55c68fe777eb0751cd333ecefc10abb60d362d172699b799649acdf8d`

## Earlier

Initial Termux-first Project YT source release: local FastAPI studio, planning and transcription adapters, media search and selection, deterministic render pipeline, recovery, cache maintenance and tests.
