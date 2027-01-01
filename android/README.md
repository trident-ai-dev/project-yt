# Project YT Android app

`android/` contains a small native WebView shell for the Project YT local studio.

Download the current signed APK from [releases/README.md](../releases/README.md) or the [latest GitHub release](https://github.com/trident-ai-dev/project-yt/releases/latest). Build outputs and the private signing key are not committed.

- `MainActivity.java`: checks `http://127.0.0.1:8642/api/health`, opens the studio, or shows a setup screen. Cleartext HTTP is allowed only for loopback (`res/xml/network_security_config.xml`).
- The setup screen reconnects by itself, offers a Termux start button, copies setup commands and opens the studio in the phone browser as a fallback.
- Android 15 edge-to-edge: the app pads for status bar, cutout and keyboard insets.
- File upload uses `ACTION_OPEN_DOCUMENT`. Finished videos download inside the app and save to the public Downloads folder (MediaStore on Android 10+, direct file with storage permission on Android 8-9).
- A crashed WebView renderer is destroyed and recreated on the next connect.
- The server itself runs in Termux on the same phone. The APK does not bundle Python or FFmpeg.

## Build

Requirements: JDK 17, Android SDK platform 35 and build-tools 35.0.0.

```bash
A=/path/to/android-tools
BT=$A/sdk/build-tools/35.0.0
AJ=$A/sdk/platforms/android-35/android.jar
$BT/aapt2 compile --dir android/res -o android/build/res.zip
$BT/aapt2 link -o android/build/base.apk -I "$AJ" \
  --manifest android/AndroidManifest.xml android/build/res.zip \
  --java android/build/gen --min-sdk-version 26 --target-sdk-version 35 \
  --version-code 120 --version-name 1.2.0
javac -source 1.8 -target 1.8 -classpath "$AJ" -d android/build/classes \
  android/build/gen/dev/trident/projectyt/R.java \
  android/src/dev/trident/projectyt/MainActivity.java
$BT/d8 --lib "$AJ" --output android/build/dex android/build/classes/dev/trident/projectyt/*.class
cp android/build/base.apk android/build/app-unsigned.apk
(cd android/build/dex && zip -q -j ../app-unsigned.apk classes.dex)
$BT/zipalign -f 4 android/build/app-unsigned.apk android/build/app-aligned.apk
$BT/apksigner sign --ks android/yt-release.jks --out android/build/ProjectYT-1.2.0.apk android/build/app-aligned.apk
```

The signing key `android/yt-release.jks` is private and is ignored by git. Keep it safe to publish updates that install over the old app. Never upload the key or its password to GitHub.
