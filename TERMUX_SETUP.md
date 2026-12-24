# Project YT — Android Termux setup

## 1. Install Termux

Install a current 64-bit Termux build from F-Droid: <https://f-droid.org/packages/com.termux/>.

## 2. Install system tools

```bash
pkg update && pkg upgrade -y
pkg install -y git python ffmpeg yt-dlp curl openssl-tool
termux-setup-storage
```

Accept Android's shared-storage permission prompt if you want completed videos exported to Downloads.

## 3. Download and install Project YT

```bash
cd ~
git clone https://github.com/trident-ai-dev/project-yt.git
cd project-yt
chmod +x launcher/yt
./launcher/yt install
yt
```

The first start runs the environment doctor and bootstraps supported server dependencies. If a dependency check fails, run:

```bash
yt doctor --fix
```

Open **http://127.0.0.1:8642** in the phone browser.

To update an existing clone:

```bash
cd ~/project-yt
git pull --ff-only
```

## 4. Configure providers

In the browser UI, open **Settings**.

- Add the director/planning/review model provider in **LLM Providers**.
- Add an enabled NVIDIA provider with its API key for Parakeet CTC transcription.
- Add stock, SFX, and music keys in **Media APIs**. These are separate from LLM credentials.

The app can start without configured keys, but generation requires the appropriate services. Read [API_KEYS.md](docs/API_KEYS.md).

## 5. Generate a video

Open the Create page, select or upload narration audio, choose an aspect ratio and visual style, choose enabled providers/sources, and start generation. Follow live stage updates in the project view.

Final exports are copied to `~/storage/downloads/` when that directory is available. Otherwise, the verified output remains in Project YT's private runtime output folder.

## Useful commands

```bash
yt status
yt open
yt doctor
ytkeys --status
ytkeys --check
yt stop
yt restart
```

## Troubleshooting

- **UI does not open:** run `yt status`; inspect `~/.project-yt/logs/server.log`.
- **Missing dependency:** run `yt doctor`, then `yt doctor --fix`.
- **Missing provider:** add the relevant LLM and NVIDIA services in Settings. Media API keys are configured separately.
- **Provider unavailable:** check network, provider status, quotas, and account restrictions. Project YT does not bypass access controls.
- **No Downloads export:** rerun `termux-setup-storage`, accept permission, or set `PROJECT_YT_EXPORT_DIR` to a writable path.

## Private runtime

`~/.project-yt/` (or `$PROJECT_YT_HOME`) contains credentials, settings, project state, logs, media, caches, and output files. Keep it private and never upload it to GitHub or include it in public bug reports.
