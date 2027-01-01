# Android app permissions

Project YT asks for the smallest set of Android permissions needed for the
studio shell and local server handoff.

| Permission | When it applies | Why it is needed |
| --- | --- | --- |
| `android.permission.INTERNET` | All Android versions | Opens `http://127.0.0.1:8642` in the in-app browser and downloads finished videos from the local server. |
| `android.permission.ACCESS_NETWORK_STATE` | All Android versions | Lets Android manage network state for the app. The app does not upload personal files by itself. |
| `android.permission.WRITE_EXTERNAL_STORAGE` | Android 8–9 only (`maxSdkVersion="28"`) | Saves finished videos to the public Downloads folder on older Android versions. Android 10 and newer use MediaStore and need no storage permission. |
| `com.termux.permission.RUN_COMMAND` | All Android versions | Lets the setup button ask Termux to start the local Project YT server. Termux still requires `allow-external-apps=true` in its own settings. |

## Network safety

`res/xml/network_security_config.xml` permits cleartext HTTP only for
`127.0.0.1` and `localhost`. Other addresses use HTTPS or open in the phone
browser.

## Downloads

Finished videos are saved to the public **Downloads** folder. The app reads
the file from the local Project YT server with the session cookie from the
in-app browser. The file name is cleaned before saving.

## Uploads

Narration files use Android's system document picker (`ACTION_OPEN_DOCUMENT`).
The app receives only the file you choose. The WebView has file and content URL
access disabled.

## Secrets

API keys are stored in the private runtime folder in Termux
(`~/.project-yt/secrets.json` by default), not in the Android app. The APK does
not contain API keys or the release signing key.
