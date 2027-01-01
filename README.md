# Project YT

**An Android/Termux-first AI-assisted video production system.** Convert narration audio into edited videos with a local browser interface, cloud transcription and planning providers, configurable media sources, deterministic production stages, and phone-side rendering.

Project YT runs its server and video rendering on the phone. It is not an offline AI model: generation requires the cloud/API services you configure.

## Features

- Upload narration audio and choose a visual style and output aspect ratio (16:9, 9:16, or 1:1).
- Transcribe speech with NVIDIA Parakeet CTC cloud ASR and word-level timestamps.
- Create one whole-video plan and break production into bounded chapters and chunks.
- Search enabled stock-footage, sound-effect, and music sources, then rank and review real candidates before downloading.
- Align narration, visuals, music, and sound effects on a deterministic timeline.
- Render, validate, resume, and export the finished video.
- Track project stages, logs, API health, and downloads from the local web UI.

## Android app (APK)

Download [ProjectYT-1.2.0.apk](releases/ProjectYT-1.2.0.apk) and install it on your Android phone.

The app opens the full Project YT studio in a native WebView with a phone file picker, back-button navigation, a loading bar, auto-reconnect when the local server is off, and video downloads saved to the phone Downloads folder. The setup screen starts Project YT in Termux with one tap, copies the Termux setup commands, and offers the phone browser as a fallback. The video engine still runs on the phone, so the app needs a one-time Termux setup. After setup, the app opens straight into the studio.

The local UI is also installable as a PWA from Chrome (manifest, icons and offline shell cache are included).

To build the APK from source, see [android/README.md](android/README.md).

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

See [docs/API_KEYS.md](docs/API_KEYS.md) and [docs/PRIVACY.md](docs/PRIVACY.md).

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
- `bootstrap/`: first-run dependency setup and environment doctor.
- `launcher/`: `yt` and `ytkeys` Termux commands.
- `tests/`: unit and API integration tests with small authored parser fixtures.
- `docs/`: API, privacy, and architecture references.

## Development and tests

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
PROJECT_YT_HOME=/tmp/project-yt-test python -m pytest tests/unit -q
```

Architecture notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Notes

- Android/Termux is the primary target. Other Linux environments may require additional media-tool or hardware adjustments.
- External providers can change availability, rate limits, APIs, and site markup. Project YT does not bypass access controls.
- You are responsible for following provider API terms, asset licenses, copyright requirements, and platform policies.
- Cloud model and transcription services may incur charges under your provider accounts. Check current provider pricing and quotas.
- Keep the server bound to localhost unless you understand and secure network exposure.

## License

MIT. See [LICENSE](LICENSE).