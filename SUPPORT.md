# Support

Thank you for using Project YT. Here is the fastest way to get help.

## Read first

- [README.md](README.md) — overview, install steps and commands.
- [TERMUX_SETUP.md](TERMUX_SETUP.md) — phone setup from start to finish.
- [docs/FAQ.md](docs/FAQ.md) — common questions.
- [docs/API_KEYS.md](docs/API_KEYS.md) — provider setup.
- [docs/VERIFY_RELEASE.md](docs/VERIFY_RELEASE.md) — check download hashes and the signing certificate.
- [Troubleshooting in TERMUX_SETUP.md](TERMUX_SETUP.md#troubleshooting) — server, dependency and provider checks.

## Get help

- **Bug report:** open an issue with the bug report form. Include the app
  version, Android version, phone model, what you did, what happened, and what
  you expected.
- **Feature request:** open an issue with the feature request form. Explain the
  problem you want to solve.
- **Security problem:** do not open a public issue. Follow [SECURITY.md](SECURITY.md).

## Include useful details

Run these commands in Termux and paste the safe output:

```bash
yt version
yt status
yt doctor
```

Include sanitized log lines from `~/.project-yt/logs/server.log` around the
failure.

## Keep secrets private

Never post API keys, tokens, cookies, passwords, private keys, personal
transcripts, private media links or full `secrets.json` contents. Replace keys
with `<redacted>` before you paste logs or screenshots.

## Community standards

All support and project spaces follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
