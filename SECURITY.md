# Security policy

## Supported versions

Security fixes are made on the latest release on `main`.

| Version | Supported |
| --- | --- |
| 1.2.x | Yes |
| 1.1.x and older | No |

## Report a vulnerability privately

Do not open a public issue for a security problem. Use GitHub private
vulnerability reporting on this repository:

<https://github.com/trident-ai-dev/project-yt/security/advisories/new>

Include:

- the affected version and file or route
- steps to reproduce the problem
- the possible impact
- a safe proof of concept, if available
- a way to contact you

Never include real API keys, tokens, cookies, passwords, private keys, personal
transcripts or private media links. If a secret may be exposed, revoke or
rotate it with the provider first. Removing a secret from a later commit does
not make the exposed value safe.

## Safe use

- Project YT binds its local server to `127.0.0.1` by default. Keep it on
  localhost and do not expose it to an untrusted network.
- Keep the runtime folder `~/.project-yt/` private. It stores API keys in
  `secrets.json`.
- Download the APK only from this repository's GitHub releases. Check its
  SHA-256 hash and signing certificate with [docs/VERIFY_RELEASE.md](docs/VERIFY_RELEASE.md).
- Never upload `android/yt-release.jks` or its password.
- Review provider API terms and keep your accounts and keys under your control.

## What is in scope

- The local Python server, pipeline, API routes and static UI.
- The Android shell in `android/`.
- Release files, checksums and build instructions.
- Leaks of secrets, private user data or release signing material.

## Review process

Reports are reviewed as quickly as possible. Valid reports get a private fix
and a coordinated release when needed. Credit is given in the release notes
when the reporter asks for it.
