# Project YT

[![Latest release](https://img.shields.io/github/v/release/trident-ai-dev/project-yt?label=release)](https://github.com/trident-ai-dev/project-yt/releases/latest)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Platform: Android / Termux](https://img.shields.io/badge/platform-Android%20%2F%20Termux-3ddc84.svg)](TERMUX_SETUP.md)
[![CI](https://github.com/trident-ai-dev/project-yt/actions/workflows/ci.yml/badge.svg)](https://github.com/trident-ai-dev/project-yt/actions/workflows/ci.yml)

<p align="center"><img src="assets/icons/icon-192.png" width="96" alt="Project YT app icon"></p>

**An Android/Termux-first AI-assisted video production system.** Convert narration audio into edited videos with a local browser interface, cloud transcription and planning providers, configurable media sources, deterministic production stages, and phone-side rendering.

Project YT runs its server and video rendering on the phone. It is not an offline AI model: generation requires the cloud/API services you configure.

## Promo video

[![Project YT promo video poster](releases/ProjectYT-Promo-poster.jpg)](releases/ProjectYT-Promo-1080p.mp4)

Watch the 40-second promo: [ProjectYT-Promo-1080p.mp4](releases/ProjectYT-Promo-1080p.mp4) (25.6 MB, 1080p, 30 fps). It shows narration upload, transcription, planning, media search, timeline editing, the review gate, live stages, Android export, Termux and the MIT license. Visuals, music and sound effects are rendered from code in [promo/](promo/). Narration uses an edge-tts neural voice. QA details: [promo/QA.md](promo/QA.md).

## Features

- Upload narration audio and choose a visual style and output aspect ratio (16:9, 9:16, or 1:1).
- Transcribe speech with NVIDIA Parakeet CTC cloud ASR and word-level timestamps.
- Create one whole-video plan and break production into bounded chapters and chunks.
- Search enabled stock-footage, sound-effect, and music sources, then rank and review real candidates before downloading.
- Align narration, visuals, music, and sound effects on a deterministic timeline.
- Render, validate, resume, and export the finished video.
- Track project stages, logs, API health, and downloads from the local web UI.

## Android app (APK)

Download **[ProjectYT-1.2.0.apk](releases/ProjectYT-1.2.0.apk)** (41,874 bytes) and install it on your Android phone. You can also use the [GitHub release page](https://github.com/trident-ai-dev/project-yt/releases/latest) or download the latest source ZIP.

APK SHA-256: `dfd40b397dbc0a9d4fc58fb65ac167967ec73dc7483e7599110954fd086d502e`. All versions and checksums: [releases/README.md](releases/README.md) and [releases/SHA256SUMS.txt](releases/SHA256SUMS.txt). Release history: [CHANGELOG.md](CHANGELOG.md).

The app opens the full Project YT studio in a native WebView with a phone file picker, back-button navigation, a loading bar, auto-reconnect when the local server is off, and video downloads saved to the phone Downloads folder. The setup screen starts Project YT in Termux with one tap, copies the Termux setup commands, and offers the phone browser as a fallback. The video engine still runs on the phone, so the app needs a one-time Termux setup. After setup, the app opens straight into the studio.

The local UI is also installable as a PWA from Chrome (manifest, icons and offline shell cache are included).

To build the APK from source, see [android/README.md](android/README.md). To check a download, see [docs/VERIFY_RELEASE.md](docs/VERIFY_RELEASE.md).

### Android app permissions

The app uses four permissions, each for one clear purpose: Internet, network state, storage on Android 8–9 only, and permission to ask Termux to start the server. Details: [docs/PERMISSIONS.md](docs/PERMISSIONS.md).

### Requirements

- Android 8.0 or newer for the APK.
- Termux from F-Droid for the local server and video engine.
- Internet access for the cloud planning, transcription and media services you choose.
- Provider API keys entered in Settings.

## Open source and verifiable

- **MIT license.** Use, read, change and share the code under [LICENSE](LICENSE).
- **Public source.** Every file in the APK is built from this repository with the documented steps in [android/README.md](android/README.md).
- **Signed release.** The APK is signed with the Project YT release key. Fingerprint and verification steps are in [docs/VERIFY_RELEASE.md](docs/VERIFY_RELEASE.md).
- **Checksums.** Every APK has a SHA-256 hash in [releases/SHA256SUMS.txt](releases/SHA256SUMS.txt) and on its GitHub release page.
- **Local studio.** The server listens on `127.0.0.1` by default. API keys stay in your private runtime folder and are never committed.
- **Clear security process.** Read [SECURITY.md](SECURITY.md) for private reporting and safe data handling.
- **Active maintenance.** See [CHANGELOG.md](CHANGELOG.md) for shipped releases and [ROADMAP.md](ROADMAP.md) for planned work.
- **Community standards.** Read [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [CONTRIBUTING.md](CONTRIBUTING.md) and [SUPPORT.md](SUPPORT.md).

## Quick install — Android Termux

Install current 64-bit Termux from F-Droid, then run:

```bash
pkg update && pkg upgrade -y
pkg install -y git python ffmpeg yt-dlp curl openssl-tool
termux-setup-storage

git clone https://github.com/trident-ai-dev/project-yt.git
cd project-yt
chmod +x launcher/yt
./launcher/yt install
yt
```

On first start, the launcher checks the environment and installs supported Python server dependencies. Open **http://127.0.0.1:8642** in the phone browser. The launcher normally opens it automatically.

You can also download the source using GitHub's **Code → Download ZIP** option or the [direct source ZIP](https://github.com/trident-ai-dev/project-yt/archive/refs/heads/main.zip).

Detailed instructions: [TERMUX_SETUP.md](TERMUX_SETUP.md).

## Configure API services

Open **Settings** in the local UI.

1. **LLM Providers:** add an OpenAI-compatible, Anthropic, or Ollama provider for the director/planning/review calls.
2. **NVIDIA ASR:** add an enabled NVIDIA provider with a saved API key. Project YT uses NVIDIA Parakeet CTC for cloud transcription and supports priority-ordered NVIDIA-provider failover.
3. **Media APIs:** add any keys available to you for Pexels, Pixabay, Coverr, Soundza, and Freesound. Media APIs are managed separately from LLM providers.

The application can start before credentials are configured, so you can enter them in Settings. Video generation requires the appropriate LLM and NVIDIA transcription providers. Source availability depends on provider accounts, network access, quotas, and provider terms.

See [docs/API_KEYS.md](docs/API_KEYS.md) and [docs/PRIVACY.md](docs/PRIVACY.md). Common questions: [docs/FAQ.md](docs/FAQ.md).

## Commands

| Command | Purpose |
|---|---|
| `yt` | Start Project YT and open the UI |
| `yt status` | Show whether the server is running |
| `yt stop` | Gracefully stop the server |
| `yt restart` | Restart the server |
| `yt open` | Open the local UI |
| `yt doctor` | Check runtime dependencies |
| `yt doctor --fix` | Install or repair supported dependencies |
| `yt hardware` | Report available hardware backends |
| `ytkeys --status` | Show saved media-key status without network checks |
| `ytkeys --check` | Test configured media API credentials |

## Data and privacy

The default private runtime directory is **`~/.project-yt/`** (override with `PROJECT_YT_HOME`). It holds credentials, provider configuration, project state, transcripts, logs, caches, downloaded media, and generated outputs. It is separate from the source checkout and must never be committed.

Final videos are copied to `~/storage/downloads/` on Termux after storage access is granted. Override with `PROJECT_YT_EXPORT_DIR` to use another writable destination.

## Repository layout

- `app/`: configuration, provider adapters, transcription, source registry, ranking, validation, shared pipeline helpers.
- `ytv2/`: production orchestration, global plan, media acquisition, audio direction, render pipeline, and API routes.
- `server/`: server compatibility entry point and bundled browser UI.
- `android/`: Android WebView shell source, manifest, resources and APK build steps.
- `assets/`: bundled caption font, PWA icons, service worker and smoke-test audio.
- `promo/`: source, fonts, narration timings, build scripts, QA report and contact sheet for the promo video.
- `releases/`: signed APK files, promo video, poster, checksums and release index.
- `bootstrap/`: first-run dependency setup and environment doctor.
- `launcher/`: `yt` and `ytkeys` Termux commands.
- `scripts/`: demo, narration, hardware-audit and fast-test helpers.
- `tools/`: bug scanner, quality checks, hardware probes and Vulkan/NNAPI helpers.
- `tests/`: unit and API integration tests with small authored parser fixtures.
- `.github/`: CI checks, issue forms, pull-request template and dependency updates.
- `docs/`: API-key, privacy, FAQ, permissions, release verification and architecture references. Start at [docs/README.md](docs/README.md).
- `CHANGELOG.md`, `CONTRIBUTING.md`, `SECURITY.md`, `SUPPORT.md`, `CODE_OF_CONDUCT.md`, `ROADMAP.md`, `TERMUX_SETUP.md`: project guides.

## Development and tests

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
PROJECT_YT_HOME=/tmp/project-yt-test python -m pytest tests/unit -q
```

Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). All docs: [docs/README.md](docs/README.md).

## Release files and checksums

| Version | APK | Size | GitHub release |
| --- | --- | ---: | --- |
| 1.2.0 (latest) | [ProjectYT-1.2.0.apk](releases/ProjectYT-1.2.0.apk) | 41,874 bytes | [v1.2.0](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.2.0) |
| 1.1.1 | [ProjectYT-1.1.1.apk](releases/ProjectYT-1.1.1.apk) | 33,682 bytes | [v1.1.1](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.1.1) |
| 1.1.0 | [ProjectYT-1.1.0.apk](releases/ProjectYT-1.1.0.apk) | 33,601 bytes | [v1.1.0](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.1.0) |

Promo video: [ProjectYT-Promo-1080p.mp4](releases/ProjectYT-Promo-1080p.mp4) (25,628,427 bytes) and [poster](releases/ProjectYT-Promo-poster.jpg). The same files are attached to the [v1.2.0 release](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.2.0).

Check a download from the `releases/` folder with `sha256sum -c SHA256SUMS.txt`.

The APK signing key is private and stays out of git. Do not upload `android/yt-release.jks` or its password.

The GitHub release page for each version carries the same APK plus checksum file. Use the latest version.

Signing certificate SHA-256 fingerprint: `01:AE:94:85:3D:85:F2:D2:16:AC:5C:F8:C4:0F:62:BB:B1:B5:2B:77:7C:4D:A5:DB:74:44:76:CE:86:A1:ED:A5`.

## Support and community

- Questions and setup help: [SUPPORT.md](SUPPORT.md) and [docs/FAQ.md](docs/FAQ.md).
- Bug reports and feature requests: use the GitHub issue forms.
- Security reports: follow [SECURITY.md](SECURITY.md) and report privately.
- Planned work: [ROADMAP.md](ROADMAP.md).

## Notes

- Android/Termux is the primary target. Other Linux environments may require additional media-tool or hardware adjustments.
- External providers can change availability, rate limits, APIs, and site markup. Project YT does not bypass access controls.
- You are responsible for following provider API terms, asset licenses, copyright requirements, and platform policies.
- Cloud model and transcription services may incur charges under your provider accounts. Check current provider pricing and quotas.
- Keep the server bound to localhost unless you understand and secure network exposure.

## License

MIT. See [LICENSE](LICENSE).