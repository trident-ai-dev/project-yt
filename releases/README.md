# Project YT releases

The APK is the Android studio shell. The server, FFmpeg and video engine run in
Termux on the same phone. See [android/README.md](../android/README.md) for the
build steps.

## Latest release

**1.2.0** — [ProjectYT-1.2.0.apk](ProjectYT-1.2.0.apk)  
GitHub release: <https://github.com/trident-ai-dev/project-yt/releases/tag/v1.2.0>  
Notes: [CHANGELOG.md](../CHANGELOG.md)

## All APK files

| Version | APK file | Size | SHA-256 | GitHub release |
| --- | --- | ---: | --- | --- |
| 1.2.0 | [ProjectYT-1.2.0.apk](ProjectYT-1.2.0.apk) | 41,874 bytes | `dfd40b397dbc0a9d4fc58fb65ac167967ec73dc7483e7599110954fd086d502e` | [v1.2.0](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.2.0) |
| 1.1.1 | [ProjectYT-1.1.1.apk](ProjectYT-1.1.1.apk) | 33,682 bytes | `fe6000247680635e93527411a93ad0b939664959030315aada7b8d7c87f9b296` | [v1.1.1](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.1.1) |
| 1.1.0 | [ProjectYT-1.1.0.apk](ProjectYT-1.1.0.apk) | 33,601 bytes | `35a48bb55c68fe777eb0751cd333ecefc10abb60d362d172699b799649acdf8d` | [v1.1.0](https://github.com/trident-ai-dev/project-yt/releases/tag/v1.1.0) |

Use the latest version. Older files stay here for rollback.

## Signing certificate

All APKs use the Project YT release certificate:

```text
SHA-256: 01:AE:94:85:3D:85:F2:D2:16:AC:5C:F8:C4:0F:62:BB:B1:B5:2B:77:7C:4D:A5:DB:74:44:76:CE:86:A1:ED:A5
```

Check the certificate and hash with [docs/VERIFY_RELEASE.md](../docs/VERIFY_RELEASE.md).

## Check the download

From this folder:

```bash
sha256sum -c SHA256SUMS.txt
```

On Windows PowerShell:

```powershell
Get-FileHash .\ProjectYT-1.2.0.apk -Algorithm SHA256
```

Compare the result with the table above.

## Install on Android

1. Download the APK on the phone.
2. Allow install from the browser or file manager when Android asks.
3. Open **Project YT**.
4. Follow the setup screen. It copies the Termux setup commands and starts the
   server with one tap.
5. Add your LLM, NVIDIA ASR and media API keys in **Settings**.

Updates use the same signing key, so a new APK installs over the old app.

Do not upload `android/yt-release.jks` or its password. The signing key stays
private.
