package dev.trident.projectyt;

import android.app.Activity;
import android.app.DownloadManager;
import android.content.ActivityNotFoundException;
import android.content.Context;
import android.content.Intent;
import android.graphics.Color;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.webkit.CookieManager;
import android.webkit.DownloadListener;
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

/** Project YT Android shell: local WebView UI with a setup screen when the server is off. */
public class MainActivity extends Activity {
    private static final String BASE = "http://127.0.0.1:8642/";
    private static final int FILE_CHOOSER = 4101;
    private ValueCallback<Uri[]> fileCallback;

    private WebView web;
    private View setupView;
    private TextView status;
    private Button retryButton;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        if (Build.VERSION.SDK_INT >= 33) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 4102);
        }
        web = new WebView(this);
        web.setBackgroundColor(Color.parseColor("#070a12"));
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setDatabaseEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(true);
        s.setAllowContentAccess(true);
        s.setLoadWithOverviewMode(true);
        s.setUseWideViewPort(true);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_ALWAYS_ALLOW);
        s.setUserAgentString(s.getUserAgentString() + " ProjectYTApp/1.1.0");
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(web, true);

        web.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
                Uri u = req.getUrl();
                if ("127.0.0.1".equals(u.getHost()) || "localhost".equals(u.getHost())) return false;
                try {
                    startActivity(new Intent(Intent.ACTION_VIEW, u));
                } catch (ActivityNotFoundException ignored) { }
                return true;
            }

            @Override
            public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
                if (req.isForMainFrame()) showSetup("Server not reachable. Start Project YT, then retry.");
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
                pick.setType("*/*");
                pick.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{
                        "audio/*", "video/*", "application/octet-stream"});
                try {
                    startActivityForResult(Intent.createChooser(pick, "Choose narration audio"), FILE_CHOOSER);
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
                    String name = "project-yt-video.mp4";
                    if (contentDisposition != null) {
                        int i = contentDisposition.indexOf("filename=");
                        if (i >= 0) {
                            name = contentDisposition.substring(i + 9).replace("\"", "").trim();
                            if (name.isEmpty()) name = "project-yt-video.mp4";
                        }
                    }
                    DownloadManager.Request req = new DownloadManager.Request(Uri.parse(url));
                    req.setMimeType(TextUtils.isEmpty(mimeType) ? "video/mp4" : mimeType);
                    req.setTitle(name);
                    req.setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
                    req.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, name);
                    DownloadManager dm = (DownloadManager) getSystemService(Context.DOWNLOAD_SERVICE);
                    dm.enqueue(req);
                    Toast.makeText(MainActivity.this, "Saving to Downloads: " + name, Toast.LENGTH_LONG).show();
                } catch (Exception e) {
                    Toast.makeText(MainActivity.this, "Download failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
                }
            }
        });
        web.loadUrl(BASE + "api/health");
        setContentView(web);
        checkServer();
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, getResources().getDisplayMetrics());
    }

    private void showSetup(String message) {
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
            help.setText("One-time phone setup:\n\n1. Install Termux from F-Droid.\n2. In Termux run:\n   pkg install -y git python ffmpeg yt-dlp\n   git clone https://github.com/trident-ai-dev/project-yt\n   cd project-yt && chmod +x launcher/yt && ./launcher/yt install\n\n3. Tap “Start Project YT in Termux” above. In Termux, allow external apps if asked.\n4. Add your LLM, NVIDIA ASR and media API keys in Settings.\n\nAfter the first setup, this app opens straight into the studio. The server runs on this phone at 127.0.0.1:8642.");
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
        try { startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(url))); } catch (Exception ignored) { }
    }

    private void checkServer() {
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
            runOnUiThread(() -> {
                if (ready) {
                    setupView = null;
                    web.loadUrl(BASE);
                } else {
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
        if (web != null) web.onResume();
        if (setupView != null) checkServer();
    }

    @Override
    protected void onPause() {
        if (web != null) web.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        if (web != null) {
            web.loadUrl("about:blank");
            web.destroy();
        }
        super.onDestroy();
    }
}
