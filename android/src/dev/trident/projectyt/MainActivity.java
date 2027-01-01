package dev.trident.projectyt;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Bundle;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.webkit.CookieManager;
import android.webkit.DownloadListener;
import android.webkit.URLUtil;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;

/** Project YT Android shell: local WebView studio with a setup screen when the server is off. */
public class MainActivity extends Activity {
    private static final String HOST = "127.0.0.1";
    private static final int PORT = 8642;
    private static final String BASE = "http://" + HOST + ":" + PORT + "/";
    private static final int FILE_CHOOSER = 4101;
    private ValueCallback<Uri[]> fileCallback;

    private WebView web;
    private View setupView;
    private TextView status;
    private Button retryButton;
    private final AtomicBoolean probing = new AtomicBoolean(false);
    private volatile boolean destroyed = false;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#070a12"));
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        s.setSupportMultipleWindows(false);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        s.setUserAgentString(s.getUserAgentString() + " ProjectYTApp/1.1.1");
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, true);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if (isLocal(u)) return false;
                String scheme = u.getScheme() == null ? "" : u.getScheme().toLowerCase();
                if (scheme.equals("http") || scheme.equals("https")) {
                    try {
                        Intent out = new Intent(Intent.ACTION_VIEW, u);
                        out.addCategory(Intent.CATEGORY_BROWSABLE);
                        startActivity(out);
                    } catch (ActivityNotFoundException ignored) { }
                }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
                if (req.isForMainFrame()) showSetup("Server not reachable. Start Project YT, then tap connect.");
            }

            @Override
            public boolean onRenderProcessGone(WebView view, android.webkit.RenderProcessGoneDetail detail) {
                showSetup("The in-app browser closed unexpectedly. Tap connect to reload.");
                return true;
            }
        });
        web.setWebChromeClient(new WebChromeClient() {
            @Override
            public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = callback;
                Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                pick.addCategory(Intent.CATEGORY_OPENABLE);
                String[] accepted = params.getAcceptTypes();
                boolean hasAccepted = false;
                if (accepted != null) {
                    for (String a : accepted) {
                        if (a != null && !a.trim().isEmpty()) hasAccepted = true;
                    }
                }
                if (hasAccepted && accepted.length == 1 && accepted[0] != null
                        && !accepted[0].contains(",")) {
                    pick.setType(accepted[0]);
                } else {
                    pick.setType("*/*");
                    pick.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                            "audio/*", "video/*", "application/octet-stream"});
                }
                try {
                    startActivityForResult(Intent.createChooser(pick, "Choose file"), FILE_CHOOSER);
                    return true;
                } catch (ActivityNotFoundException e) {
                    fileCallback = null;
                    return false;
                }
            }
        });
        web.setDownloadListener(new DownloadListener() {
            @Override
            public void onDownloadStart(String url, String userAgent, String contentDisposition,
                                        String mimeType, long contentLength) {
                try {
                    Uri uri = Uri.parse(url);
                    if (!"http".equals(uri.getScheme()) && !"https".equals(uri.getScheme())) return;
                    String guessed = URLUtil.guessFileName(url, contentDisposition, mimeType);
                    String name = guessed == null ? "project-yt-video.mp4" : guessed;
                    name = name.replaceAll("[^A-Za-z0-9._ -]", "_");
                    if (name.trim().isEmpty()) name = "project-yt-video.mp4";
                    String base = name;
                    String stem = base.contains(".") ? base.substring(0, base.lastIndexOf('.')) : base;
                    String ext = base.contains(".") ? base.substring(base.lastIndexOf('.')) : ".mp4";
                    java.io.File dir = getExternalFilesDir(null);
                    java.io.File publicDir = new java.io.File(android.os.Environment.getExternalStoragePublicDirectory(
                            android.os.Environment.DIRECTORY_DOWNLOADS), "");
                    int n = 1;
                    String candidate = name;
                    while (new java.io.File(publicDir, candidate).exists() && n < 50) {
                        candidate = stem + " (" + n + ")" + ext;
                        n++;
                    }
                    DownloadManager.Request req = new DownloadManager.Request(uri);
                    req.setMimeType(TextUtils.isEmpty(mimeType) ? "video/mp4" : mimeType);
                    req.setTitle(candidate);
                    req.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                    req.setAllowedOverMetered(true);
                    req.setAllowedOverRoaming(false);
                    req.setDestinationInExternalFilesDir(MainActivity.this,
                            android.os.Environment.DIRECTORY_DOWNLOADS, candidate);
                    DownloadManager dm = (DownloadManager) getSystemService(Context.DOWNLOAD_SERVICE);
                    dm.enqueue(req);
                    Toast.makeText(MainActivity.this, "Saving: " + candidate, Toast.LENGTH_LONG).show();
                } catch (Exception e) {
                    Toast.makeText(MainActivity.this, "Download failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
                }
            }
        });
        setContentView(web);
        checkServer();
    }

    private boolean isLocal(Uri u) {
        String host = u.getHost();
        int port = u.getPort();
        return ("127.0.0.1".equals(host) || "localhost".equals(host))
                && (port == PORT || port == -1);
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private void showSetup(String message) {
        if (destroyed) return;
        if (setupView == null) {
            LinearLayout root = new LinearLayout(this);
            root.setOrientation(LinearLayout.VERTICAL);
            root.setBackgroundColor(Color.parseColor("#070a12"));
            root.setPadding(dp(24), dp(48), dp(24), dp(24));
            root.setGravity(Gravity.CENTER_HORIZONTAL);

            TextView title = new TextView(this);
            title.setText("Project YT");
            title.setTextColor(Color.WHITE);
            title.setTextSize(30);
            title.setGravity(Gravity.CENTER);
            root.addView(title);

            TextView sub = new TextView(this);
            sub.setText("Turn narration into edited videos on your phone.");
            sub.setTextColor(Color.parseColor("#9aa7bd"));
            sub.setTextSize(15);
            sub.setGravity(Gravity.CENTER);
            sub.setPadding(0, dp(10), 0, dp(22));
            root.addView(sub);

            status = new TextView(this);
            status.setText(message == null ? "" : message);
            status.setTextColor(Color.parseColor("#e8edf7"));
            status.setTextSize(14);
            status.setGravity(Gravity.CENTER);
            status.setPadding(0, 0, 0, dp(18));
            root.addView(status);

            retryButton = new Button(this);
            retryButton.setText("Connect to local server");
            retryButton.setAllCaps(false);
            retryButton.setOnClickListener(v -> checkServer());
            root.addView(retryButton, new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(52)));

            Button termux = new Button(this);
            termux.setText("Start Project YT in Termux");
            termux.setAllCaps(false);
            termux.setOnClickListener(v -> startInTermux());
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(52));
            lp.topMargin = dp(10);
            root.addView(termux, lp);

            Button install = new Button(this);
            install.setText("Get Termux (F-Droid)");
            install.setAllCaps(false);
            install.setOnClickListener(v -> openUrl("https://f-droid.org/packages/com.termux/"));
            LinearLayout.LayoutParams lp2 = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, dp(52));
            lp2.topMargin = dp(10);
            root.addView(install, lp2);

            TextView help = new TextView(this);
            help.setText("One-time phone setup:\n\n1. Install Termux from F-Droid.\n2. In Termux run:\n   pkg install -y git python ffmpeg yt-dlp\n   git clone https://github.com/trident-ai-dev/project-yt\n   cd project-yt && chmod +x launcher/yt && ./launcher/yt install\n\n3. To let this app start Termux, add this line to ~/.termux/termux.properties:\n   allow-external-apps=true\n   then run: termux-reload-settings\n\n4. Tap “Start Project YT in Termux” above.\n5. Add your LLM, NVIDIA ASR and media API keys in Settings.\n\nAfter the first setup, this app opens straight into the studio. The server runs on this phone at 127.0.0.1:8642.");
            help.setTextColor(Color.parseColor("#9aa7bd"));
            help.setTextSize(13);
            help.setLineSpacing(0, 1.25f);
            help.setPadding(0, dp(22), 0, dp(12));
            root.addView(help);

            ScrollView scroll = new ScrollView(this);
            scroll.setFillViewport(true);
            scroll.addView(root);
            setupView = scroll;
        }
        if (status != null) status.setText(message == null ? "" : message);
        setContentView(setupView);
    }

    private void startInTermux() {
        String cmd = "cd ~/project-yt 2>/dev/null && ./launcher/yt start; sleep 2";
        Intent run = new Intent("com.termux.RUN_COMMAND");
        run.setClassName("com.termux", "com.termux.app.RunCommandService");
        run.putExtra("com.termux.RUN_COMMAND_PATH", "/data/data/com.termux/files/usr/bin/login");
        run.putExtra("com.termux.RUN_COMMAND_ARGUMENTS", new String[]{"-c", cmd});
        run.putExtra("com.termux.RUN_COMMAND_BACKGROUND", true);
        run.putExtra("com.termux.RUN_COMMAND_SESSION_ACTION", "0");
        try {
            startService(run);
            Toast.makeText(this, "Starting Project YT in Termux…", Toast.LENGTH_LONG).show();
            if (retryButton != null) retryButton.postDelayed(this::checkServer, 2500);
        } catch (Exception e) {
            try {
                Intent open = getPackageManager().getLaunchIntentForPackage("com.termux");
                if (open != null) {
                    startActivity(open);
                    Toast.makeText(this, "Termux opened. Run: cd ~/project-yt && ./launcher/yt start", Toast.LENGTH_LONG).show();
                } else {
                    openUrl("https://f-droid.org/packages/com.termux/");
                }
            } catch (Exception ignored) { }
        }
    }

    private void openUrl(String url) {
        try {
            Intent i = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
            i.addCategory(Intent.CATEGORY_BROWSABLE);
            startActivity(i);
        } catch (Exception ignored) { }
    }

    private void checkServer() {
        if (destroyed || !probing.compareAndSet(false, true)) return;
        if (status != null) status.setText("Checking http://127.0.0.1:8642 …");
        new Thread(() -> {
            boolean ok = false;
            HttpURLConnection c = null;
            try {
                c = (HttpURLConnection) new URL(BASE + "api/health").openConnection();
                c.setConnectTimeout(900);
                c.setReadTimeout(1200);
                c.setRequestMethod("GET");
                if (c.getResponseCode() == 200) {
                    try (InputStream in = c.getInputStream()) {
                        byte[] buf = new byte[1024];
                        int n = in.read(buf);
                        String body = n > 0 ? new String(buf, 0, n, StandardCharsets.UTF_8) : "";
                        ok = body.contains("\"ok\":true") || body.contains("\"ok\": true");
                    }
                }
            } catch (Exception ignored) {
            } finally {
                if (c != null) c.disconnect();
            }
            final boolean ready = ok;
            probing.set(false);
            if (destroyed || isFinishing()) return;
            runOnUiThread(() -> {
                if (destroyed) return;
                if (ready) {
                    setupView = null;
                    web.setVisibility(View.VISIBLE);
                    web.loadUrl(BASE);
                } else {
                    web.loadUrl("about:blank");
                    showSetup("Server is not running. Start Project YT, then tap connect.");
                }
            });
        }, "yt-health").start();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == FILE_CHOOSER) {
            Uri[] result = null;
            if (resultCode == RESULT_OK && data != null) {
                if (data.getClipData() != null) {
                    int n = data.getClipData().getItemCount();
                    result = new Uri[n];
                    for (int i = 0; i < n; i++) result[i] = data.getClipData().getItemAt(i).getUri();
                } else if (data.getData() != null) {
                    result = new Uri[]{data.getData()};
                }
            }
            if (fileCallback != null) fileCallback.onReceiveValue(result);
            fileCallback = null;
        }
    }

    @Override
    public void onBackPressed() {
        if (setupView != null || web == null) {
            super.onBackPressed();
        } else if (web.canGoBack()) {
            web.goBack();
        } else {
            moveTaskToBack(true);
        }
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (web != null) {
            web.onResume();
            web.resumeTimers();
        }
        if (setupView != null) checkServer();
    }

    @Override
    protected void onPause() {
        if (web != null) {
            web.onPause();
            web.pauseTimers();
        }
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        destroyed = true;
        if (fileCallback != null) {
            fileCallback.onReceiveValue(null);
            fileCallback = null;
        }
        if (web != null) {
            if (web.getParent() instanceof ViewGroup) {
                ((ViewGroup) web.getParent()).removeView(web);
            }
            web.loadUrl("about:blank");
            web.destroy();
            web = null;
        }
        super.onDestroy();
    }
}
