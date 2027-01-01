# Roadmap

This roadmap shows the direction of Project YT. Items are plans, not promises.
Shipped changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Shipped in 1.2.0

- Android studio shell with auto-connect setup screen.
- One-tap Termux server start and setup command copy.
- Signed APK releases with SHA-256 checksums and release verification guide.
- Android 15 edge-to-edge layout and keyboard-safe screens.
- Public Downloads export from the Android app.
- Production pipeline hardening, cache safety and render reliability fixes.

## Next: Android experience

- In-app progress card for video downloads.
- Quick actions for recent projects on the setup and home screen.
- Better offline help and setup checklist on the setup screen.
- Tablet and landscape layout polish.

## Next: pipeline structure

Split the production pipeline in small, test-covered steps while keeping the
public API and project files stable:

1. Asset acquisition and review gate module.
2. Timeline and render module.
3. Recovery and repair module.
4. Keep `ytv2/pipeline.py` as a thin facade.

## Next: quality and observability

- More end-to-end render checks in CI.
- Clearer project reports with per-stage timings.
- More hardware backend probes and safe fallback tests.
- Expanded documentation for providers and troubleshooting.

## How to suggest work

Open a feature request with the GitHub issue form and describe the user
problem. Read [CONTRIBUTING.md](CONTRIBUTING.md) before sending code.
