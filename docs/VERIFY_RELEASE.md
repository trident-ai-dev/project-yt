# Verify a Project YT release

Every release is built from the public source in this repository and signed
with the Project YT release key.

## 1. Check the SHA-256 hash

Download the APK from the GitHub release page and run one command.

Linux:

```bash
sha256sum ProjectYT-1.2.0.apk
```

macOS:

```bash
shasum -a 256 ProjectYT-1.2.0.apk
```

Windows PowerShell:

```powershell
Get-FileHash .\ProjectYT-1.2.0.apk -Algorithm SHA256
```

Compare the result with the release page, [releases/README.md](../releases/README.md)
or [releases/SHA256SUMS.txt](../releases/SHA256SUMS.txt).

From the repository `releases/` folder:

```bash
sha256sum -c SHA256SUMS.txt
```

## 2. Check the signing certificate

With Android build-tools installed:

```bash
apksigner verify --print-certs ProjectYT-1.2.0.apk
```

The release certificate SHA-256 fingerprint is:

```text
01:AE:94:85:3D:85:F2:D2:16:AC:5C:F8:C4:0F:62:BB:B1:B5:2B:77:7C:4D:A5:DB:74:44:76:CE:86:A1:ED:A5
```

A file signed by this key can install as an update over an older Project YT
release. If the fingerprint does not match, do not install the file.

## 3. Build from source

The APK contains only the Android shell source in `android/`. The build steps
use the public Android SDK, build-tools and JDK 17:

- [android/README.md](../android/README.md)

The signing keystore is private and is never uploaded. A build from source
creates a new signing key unless you use the Project YT key.

## 4. Check the source

The Git tag for each release points to the exact source commit. Use GitHub's
compare view or:

```bash
git clone https://github.com/trident-ai-dev/project-yt.git
cd project-yt
git log --oneline
```

The latest APK file name, SHA-256 hash, certificate fingerprint and source
commit are listed on the GitHub release page.
