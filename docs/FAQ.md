# Frequently asked questions

## What is Project YT?

Project YT turns narration audio into edited videos. It runs a local studio on
your Android phone through Termux and opens the studio in a browser or in the
Project YT Android app.

## Is Project YT free?

Yes. The source code is open under the MIT license. You can read, use, change
and share it under the terms in [LICENSE](../LICENSE).

## What do I need to run it?

- An Android phone with Termux from F-Droid.
- The Project YT source, installed with the setup commands in
  [TERMUX_SETUP.md](../TERMUX_SETUP.md).
- The Android app from [releases/README.md](../releases/README.md) if you want
  the home-screen studio.
- API keys for the planning, transcription and media services you choose.

## Why does the app use Termux?

Termux runs Python, FFmpeg and yt-dlp on the phone. The APK opens the local
studio and starts the server in Termux. This keeps the Android app small and
lets the video engine use the full Termux toolset.

## Where are my API keys stored?

In the private Project YT runtime folder on the phone:
`~/.project-yt/secrets.json` by default. Keys are never committed to Git and
are not inside the APK. See [PRIVACY.md](PRIVACY.md).

## Is my data sent anywhere?

The local studio and media files stay on the phone. When you start a video,
Project YT sends narration audio and prompts only to the providers you
configure. See [PRIVACY.md](PRIVACY.md) for details.

## How do I install the Android app?

Download `ProjectYT-1.2.0.apk` from the latest GitHub release or
[releases/README.md](../releases/README.md), open it on the phone, and allow
installation when Android asks. Then follow the setup screen. Step-by-step
help is in [TERMUX_SETUP.md](../TERMUX_SETUP.md).

## How do I verify the APK?

Check the SHA-256 hash and the signing certificate with
[VERIFY_RELEASE.md](VERIFY_RELEASE.md). Every release lists its own hash and
certificate fingerprint.

## How do I update Project YT?

For the source in Termux:

```bash
cd ~/project-yt
git pull --ff-only
```

For the Android app, install the newer APK from the release page. It installs
over the older app when signed with the same key.

## Where are finished videos saved?

Project YT exports to `~/storage/downloads/` in Termux when storage access is
granted. In the Android app, tap the download link and the video is saved to
the phone's public **Downloads** folder.

## How do I get help or report a problem?

Read [SUPPORT.md](../SUPPORT.md). Use GitHub issues for bugs and feature
requests. Report security problems privately as described in
[SECURITY.md](../SECURITY.md).
