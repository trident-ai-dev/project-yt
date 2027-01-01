package dev.trident.projectyt;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ContentResolver;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Insets;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.os.Handler;
import android.os.Looper;
import android.provider.MediaStore;
import android.text.TextUtils;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowInsets;
import android.webkit.CookieManager;
import android.webkit.DownloadListener;
import android.webkit.MimeTypeMap;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** Project YT Android shell: local WebView studio with setup, auto-connect and phone downloads. */
public class MainActivity extends Activity {
    private static final String HOST = "127.0.0.1";
    private static final int PORT = 8642;
    private static final String BASE = "http://" + HOST + ":" + PORT + "/";
    private static final int FILE_CHOOSER = 4101;
    private static final int STORAGE_PERMISSION = 4102;
    private static final int DARK = Color.parseColor("#070a12");
    private static final int TEXT = Color.parseColor("#eef2ff");
    private static final int MUTED = Color.parseColor("#9aa7bd");
    private static final int ACCENT = Color.parseColor("#7c5cff");

    private static final String SETUP_COMMANDS =
            "pkg update && pkg upgrade -y\n" +
            "pkg install -y git python ffmpeg yt-dlp curl openssl-tool\n" +
            "termux-setup-storage\n" +
            "git clone https://github.com/trident-ai-dev/project-yt.git\n" +
            "cd project-yt\n" +
            "chmod +x launcher/yt\n" +
            "./launcher/yt install\n" +
            "./launcher/yt start";

    private static final String START_IN_TERMUX =
            "export PATH=/data/data/com.termux/files/usr/bin:$PATH; " +
            "termux-wake-lock 2>/dev/null || true; " +
            "if command -v yt >/dev/null 2>&1; then yt start; " +
            "else cd ~/project-yt 2>/dev/null || cd ~/projects/project-yt 2>/dev/null; " +
            "if [ -x ./launcher/yt ]; then ./launcher/yt start; " +
            "else echo 'Project YT folder not found. Follow the setup steps in the app.'; fi; fi";

    private FrameLayout container;
    private WebView web;
    private View setupView;
    private View splashView;
    private TextView status;
    private Button retryButton;
    private ProgressBar pageProgress;
    private ValueCallback<Uri[]> fileCallback;

    private final Handler handler = new Handler(Looper.getMainLooper());
    private final AtomicBoolean probing = new AtomicBoolean(false);
    private final ExecutorService downloadExecutor = Executors.newSingleThreadExecutor();
    private volatile boolean destroyed = false;
    private volatile boolean resumed = false;
    private boolean setupVisible = false;

    private String pendingDownloadUrl;
    private String pendingDownloadAgent;
    private String pendingDownloadDisposition;
    private String pendingDownloadMime;

    private final Runnable autoRetry = new Runnable() {
        @Override
        public void run() {
            if (!destroyed && resumed && setupVisible) checkServer(false);
        }
    };

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        container = new FrameLayout(this);
        container.setBackgroundColor(DARK);

        if (Build.VERSION.SDK_INT >= 30) {
            // Android 15 enforces edge-to-edge. Draw behind the bars and pad the
            // content by the real bar, cutout and keyboard insets.
            getWindow().setDecorFitsSystemWindows(false);
            getWindow().setStatusBarColor(Color.TRANSPARENT);
            getWindow().setNavigationBarColor(Color.TRANSPARENT);
            container.setOnApplyWindowInsetsListener((v, insets) -> {
                Insets i = insets.getInsets(WindowInsets.Type.systemBars()
                        | WindowInsets.Type.displayCutout()
                        | WindowInsets.Type.ime());
                v.setPadding(i.left, i.top, i.right, i.bottom);
                return WindowInsets.CONSUMED;
            });
        } else {
            getWindow().setStatusBarColor(DARK);
            getWindow().setNavigationBarColor(DARK);
        }

        ensureWeb();
        addSplash();
        addPageProgress();
        setContentView(container);
        checkServer(true);
    }

    private int dp(int v) {
        return (int) TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v,
                getResources().getDisplayMetrics());
    }

    private void toast(String text) {
        Toast.makeText(getApplicationContext(), text, Toast.LENGTH_LONG).show();
    }

    private void addSplash() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER);
        box.setBackgroundColor(DARK);
        TextView title = new TextView(this);
        title.setText("Project YT");
        title.setTextColor(TEXT);
        title.setTextSize(30);
        title.setGravity(Gravity.CENTER);
        box.addView(title);
        ProgressBar spinner = new ProgressBar(this);
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(dp(36), dp(36));
        sp.topMargin = dp(18);
        box.addView(spinner, sp);
        TextView note = new TextView(this);
        note.setText("Opening your local studio…");
        note.setTextColor(MUTED);
        note.setTextSize(14);
        note.setGravity(Gravity.CENTER);
        LinearLayout.LayoutParams np = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        np.topMargin = dp(10);
        box.addView(note, np);
        splashView = box;
        container.addView(splashView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
    }

    private void addPageProgress() {
        pageProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        pageProgress.setMax(100);
        pageProgress.setProgressTintList(android.content.res.ColorStateList.valueOf(ACCENT));
        pageProgress.setVisibility(View.GONE);
        FrameLayout.LayoutParams lp = new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(3));
        lp.gravity = Gravity.TOP;
        container.addView(pageProgress, lp);
    }

    private void ensureWeb() {
        if (web != null || destroyed) return;
        WebView view = new WebView(this);
        web = view;
        view.setBackgroundColor(DARK);
        WebSettings s = view.getSettings();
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
        s.setUserAgentString(s.getUserAgentString() + " ProjectYTApp/1.2.0");
        CookieManager.getInstance().setAcceptCookie(true);
        CookieManager.getInstance().setAcceptThirdPartyCookies(view, true);

        view.setWebViewClient(new WebViewClient() {
            @Override
            public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest req) {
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
            public void onPageStarted(WebView v, String url, android.graphics.Bitmap favicon) {
                if (!setupVisible && pageProgress != null) {
                    pageProgress.setVisibility(View.VISIBLE);
                    pageProgress.setProgress(5);
                }
            }

            @Override
            public void onPageFinished(WebView v, String url) {
                if (pageProgress != null) pageProgress.setVisibility(View.GONE);
            }

            @Override
            public void onReceivedError(WebView v, WebResourceRequest req, WebResourceError err) {
                if (!req.isForMainFrame()) return;
                if (pageProgress != null) pageProgress.setVisibility(View.GONE);
                String msg = "Server stopped. Start Project YT in Termux. This screen reconnects by itself.";
                CharSequence desc = err == null ? null : err.getDescription();
                if (desc != null && desc.length() > 0) {
                    msg = "Server not reachable (" + desc + "). This screen reconnects by itself.";
                }
                showSetup(msg);
            }

            @Override
            public boolean onRenderProcessGone(WebView v, android.webkit.RenderProcessGoneDetail detail) {
                if (pageProgress != null) pageProgress.setVisibility(View.GONE);
                if (v.getParent() instanceof ViewGroup) {
                    ((ViewGroup) v.getParent()).removeView(v);
                }
                v.destroy();
                if (web == v) web = null;
                showSetup("The in-app browser closed unexpectedly. Reconnecting…");
                scheduleAutoRetry(800);
                return true;
            }
        });
        view.setWebChromeClient(new WebChromeClient() {
            @Override
            public void onProgressChanged(WebView v, int newProgress) {
                if (pageProgress == null || setupVisible) return;
                pageProgress.setVisibility(newProgress >= 100 ? View.GONE : View.VISIBLE);
                pageProgress.setProgress(Math.max(5, newProgress));
            }

            @Override
            public boolean onShowFileChooser(WebView v, ValueCallback<Uri[]> callback,
                                             FileChooserParams params) {
                if (fileCallback != null) {
                    fileCallback.onReceiveValue(null);
                    fileCallback = null;
                }
                if (destroyed) {
                    callback.onReceiveValue(null);
                    return true;
                }
                fileCallback = callback;
                Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                pick.addCategory(Intent.CATEGORY_OPENABLE);
                if (params != null && params.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE) {
                    pick.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
                }
                String[] accepted = params == null ? null : params.getAcceptTypes();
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
                    startActivityForResult(Intent.createChooser(pick, "Choose narration file"),
                            FILE_CHOOSER);
                    return true;
                } catch (ActivityNotFoundException e) {
                    fileCallback = null;
                    callback.onReceiveValue(null);
                    toast("No file picker found on this phone.");
                    return true;
                }
            }
        });
        view.setDownloadListener(new DownloadListener() {
            @Override
            public void onDownloadStart(String url, String userAgent, String contentDisposition,
                                        String mimeType, long contentLength) {
                requestDownload(url, userAgent, contentDisposition, mimeType);
            }
        });
        view.setVisibility(View.INVISIBLE);
        container.addView(view, 0, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
    }

    private boolean isLocal(Uri u) {
        String host = u.getHost();
        int port = u.getPort();
        return ("127.0.0.1".equals(host) || "localhost".equals(host))
                && (port == PORT || port == -1);
    }

    private void showSplash() {
        if (splashView != null) splashView.setVisibility(View.VISIBLE);
        if (setupView != null) setupView.setVisibility(View.GONE);
        setupVisible = false;
        if (pageProgress != null) pageProgress.setVisibility(View.GONE);
    }

    private void buildSetupView() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(DARK);
        root.setPadding(dp(24), dp(28), dp(24), dp(28));
        root.setGravity(Gravity.CENTER_HORIZONTAL);

        TextView title = new TextView(this);
        title.setText("Project YT");
        title.setTextColor(TEXT);
        title.setTextSize(30);
        title.setGravity(Gravity.CENTER);
        root.addView(title);

        TextView sub = new TextView(this);
        sub.setText("Turn narration into edited videos on your phone.");
        sub.setTextColor(MUTED);
        sub.setTextSize(15);
        sub.setGravity(Gravity.CENTER);
        sub.setPadding(0, dp(10), 0, dp(18));
        root.addView(sub);

        status = new TextView(this);
        status.setText("Checking http://127.0.0.1:8642 …");
        status.setTextColor(TEXT);
        status.setTextSize(14);
        status.setGravity(Gravity.CENTER);
        status.setPadding(0, 0, 0, dp(14));
        root.addView(status);

        retryButton = new Button(this);
        retryButton.setText("Connect now");
        retryButton.setAllCaps(false);
        retryButton.setOnClickListener(v -> checkServer(true));
        root.addView(retryButton, buttonParams(0));

        Button termux = new Button(this);
        termux.setText("Start Project YT in Termux");
        termux.setAllCaps(false);
        termux.setOnClickListener(v -> startInTermux());
        root.addView(termux, buttonParams(10));

        Button copy = new Button(this);
        copy.setText("Copy Termux setup commands");
        copy.setAllCaps(false);
        copy.setOnClickListener(v -> copySetupCommands());
        root.addView(copy, buttonParams(10));

        Button browser = new Button(this);
        browser.setText("Open in phone browser");
        browser.setAllCaps(false);
        browser.setOnClickListener(v -> openUrl(BASE));
        root.addView(browser, buttonParams(10));

        Button install = new Button(this);
        install.setText("Get Termux (F-Droid)");
        install.setAllCaps(false);
        install.setOnClickListener(v -> openUrl("https://f-droid.org/packages/com.termux/"));
        root.addView(install, buttonParams(10));

        TextView help = new TextView(this);
        help.setText("One-time phone setup:\n\n" +
                "1. Install Termux from F-Droid.\n" +
                "2. Open Termux and paste the setup commands (tap the copy button above).\n" +
                "3. To let this app start Termux, add this line to ~/.termux/termux.properties:\n" +
                "   allow-external-apps=true\n" +
                "   then run: termux-reload-settings\n" +
                "4. Tap “Start Project YT in Termux” above.\n" +
                "5. Add your LLM, NVIDIA ASR and media API keys in Settings.\n\n" +
                "After setup, this app opens straight into the studio. The server runs on this phone at 127.0.0.1:8642. This screen checks again every few seconds.");
        help.setTextColor(MUTED);
        help.setTextSize(13);
        help.setLineSpacing(0, 1.25f);
        help.setPadding(0, dp(20), 0, dp(12));
        root.addView(help);

        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.addView(root);
        setupView = scroll;
        setupView.setVisibility(View.GONE);
        container.addView(setupView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));
    }

    private LinearLayout.LayoutParams buttonParams(int topMargin) {
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(50));
        lp.topMargin = dp(topMargin);
        return lp;
    }

    private void showSetup(String message) {
        if (destroyed) return;
        if (setupView == null) buildSetupView();
        setupVisible = true;
        if (splashView != null) splashView.setVisibility(View.GONE);
        if (web != null) web.setVisibility(View.INVISIBLE);
        if (pageProgress != null) pageProgress.setVisibility(View.GONE);
        setupView.setVisibility(View.VISIBLE);
        if (status != null && message != null) status.setText(message);
        scheduleAutoRetry(2500);
    }

    private void showStudio() {
        setupVisible = false;
        handler.removeCallbacks(autoRetry);
        if (splashView != null) splashView.setVisibility(View.GONE);
        if (setupView != null) setupView.setVisibility(View.GONE);
        ensureWeb();
        if (web == null) return;
        web.setVisibility(View.VISIBLE);
        web.loadUrl(BASE);
    }

    private void scheduleAutoRetry(long delayMs) {
        handler.removeCallbacks(autoRetry);
        if (!destroyed) handler.postDelayed(autoRetry, delayMs);
    }

    private void copySetupCommands() {
        try {
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            cm.setPrimaryClip(ClipData.newPlainText("Project YT setup commands", SETUP_COMMANDS));
            toast("Setup commands copied. Paste them in Termux.");
        } catch (Exception e) {
            toast("Could not copy. Select the help text and copy it.");
        }
    }

    private void startInTermux() {
        Intent run = new Intent("com.termux.RUN_COMMAND");
        run.setClassName("com.termux", "com.termux.app.RunCommandService");
        run.putExtra("com.termux.RUN_COMMAND_PATH",
                "/data/data/com.termux/files/usr/bin/bash");
        run.putExtra("com.termux.RUN_COMMAND_ARGUMENTS", new String[]{"-c", START_IN_TERMUX});
        run.putExtra("com.termux.RUN_COMMAND_WORKDIR",
                "/data/data/com.termux/files/home");
        run.putExtra("com.termux.RUN_COMMAND_BACKGROUND", true);
        run.putExtra("com.termux.RUN_COMMAND_SESSION_ACTION", "0");
        try {
            startService(run);
            toast("Starting Project YT in Termux…");
            if (status != null) status.setText("Starting Project YT. This screen connects when the server is ready.");
            handler.removeCallbacks(autoRetry);
            handler.postDelayed(new Runnable() {
                @Override
                public void run() {
                    if (!destroyed && resumed && setupVisible) checkServer(false);
                }
            }, 2200);
        } catch (Exception e) {
            try {
                Intent open = getPackageManager().getLaunchIntentForPackage("com.termux");
                if (open != null) {
                    startActivity(open);
                    toast("Termux opened. Paste the copied setup commands, then run: yt start");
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
        } catch (Exception e) {
            toast("No browser found on this phone.");
        }
    }

    /* ---------------- server health and reconnect ---------------- */

    private void checkServer(final boolean announce) {
        if (destroyed || !probing.compareAndSet(false, true)) return;
        if (announce) {
            if (setupView == null) showSplash();
            else if (status != null) status.setText("Checking http://127.0.0.1:8642 …");
        }
        new Thread(() -> {
            boolean ok = false;
            HttpURLConnection c = null;
            try {
                c = (HttpURLConnection) new URL(BASE + "api/health").openConnection();
                c.setConnectTimeout(900);
                c.setReadTimeout(1400);
                c.setUseCaches(false);
                c.setRequestMethod("GET");
                if (c.getResponseCode() == 200) {
                    try (InputStream in = c.getInputStream()) {
                        byte[] buf = new byte[2048];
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
            if (destroyed) return;
            handler.post(() -> {
                if (destroyed || !resumed) return;
                if (ready) {
                    removeCallbacksSafe();
                    showStudio();
                } else if (setupVisible || splashView != null) {
                    showSetup("Server is not running. Start Project YT, then this screen connects by itself.");
                }
            });
        }, "yt-health").start();
    }

    private void removeCallbacksSafe() {
        handler.removeCallbacks(autoRetry);
    }

    /* ---------------- downloads to public Downloads ---------------- */

    private void requestDownload(String url, String agent, String disposition, String mime) {
        if (url == null) return;
        Uri uri = Uri.parse(url);
        if (!"http".equals(uri.getScheme()) && !"https".equals(uri.getScheme())) return;
        if (Build.VERSION.SDK_INT < 29
                && checkSelfPermission(Manifest.permission.WRITE_EXTERNAL_STORAGE)
                != PackageManager.PERMISSION_GRANTED) {
            pendingDownloadUrl = url;
            pendingDownloadAgent = agent;
            pendingDownloadDisposition = disposition;
            pendingDownloadMime = mime;
            requestPermissions(new String[]{Manifest.permission.WRITE_EXTERNAL_STORAGE},
                    STORAGE_PERMISSION);
            return;
        }
        beginDownload(url, agent, disposition, mime);
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions,
                                           int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode != STORAGE_PERMISSION) return;
        boolean granted = grantResults != null && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED;
        if (granted && pendingDownloadUrl != null) {
            beginDownload(pendingDownloadUrl, pendingDownloadAgent,
                    pendingDownloadDisposition, pendingDownloadMime);
        } else if (!granted) {
            toast("Storage permission is needed to save the video in Downloads.");
        }
        pendingDownloadUrl = null;
        pendingDownloadAgent = null;
        pendingDownloadDisposition = null;
        pendingDownloadMime = null;
    }

    private void beginDownload(final String url, final String agent,
                               final String disposition, final String mime) {
        toast("Download started. Saving to Downloads…");
        String ck = null;
        try {
            // Read cookies on the main thread; CookieManager is owned by WebView.
            ck = CookieManager.getInstance().getCookie(url);
        } catch (Exception ignored) { }
        final String cookie = ck;
        downloadExecutor.execute(() -> {
            DownloadResult result = null;
            try {
                result = saveToDownloads(url, agent, disposition, mime, cookie);
                toast("Saved to Downloads: " + result.name);
            } catch (Exception e) {
                String msg = e.getMessage();
                if (TextUtils.isEmpty(msg)) msg = e.getClass().getSimpleName();
                toast("Download failed: " + msg);
            }
        });
    }

    private static class DownloadResult {
        final String name;
        DownloadResult(String name) { this.name = name; }
    }

    private DownloadResult saveToDownloads(String url, String agent, String disposition,
                                           String mime, String cookie) throws Exception {
        HttpURLConnection c = null;
        InputStream in = null;
        OutputStream out = null;
        Uri mediaUri = null;
        File file = null;
        try {
            c = (HttpURLConnection) new URL(url).openConnection();
            c.setInstanceFollowRedirects(true);
            c.setConnectTimeout(15000);
            c.setReadTimeout(120000);
            c.setRequestProperty("User-Agent", TextUtils.isEmpty(agent)
                    ? "ProjectYTApp/1.2.0" : agent);
            c.setRequestProperty("Accept", "*/*");
            if (!TextUtils.isEmpty(cookie)) c.setRequestProperty("Cookie", cookie);
            int code = c.getResponseCode();
            if (code < 200 || code >= 300) {
                throw new IOException("server returned HTTP " + code);
            }
            String headerDisposition = c.getHeaderField("Content-Disposition");
            String headerType = c.getContentType();
            if (TextUtils.isEmpty(mime) && !TextUtils.isEmpty(headerType)) {
                int semi = headerType.indexOf(';');
                mime = (semi >= 0 ? headerType.substring(0, semi) : headerType).trim();
            }
            if (TextUtils.isEmpty(mime)) mime = "application/octet-stream";
            String urlName = Uri.parse(url).getLastPathSegment();
            String name = chooseFileName(disposition, headerDisposition, urlName, mime);
            in = c.getInputStream();
            ContentResolver resolver = getApplicationContext().getContentResolver();
            if (Build.VERSION.SDK_INT >= 29) {
                ContentValues values = new ContentValues();
                values.put(MediaStore.MediaColumns.DISPLAY_NAME, name);
                values.put(MediaStore.MediaColumns.MIME_TYPE, mime);
                values.put(MediaStore.MediaColumns.RELATIVE_PATH,
                        Environment.DIRECTORY_DOWNLOADS + "/");
                values.put(MediaStore.MediaColumns.IS_PENDING, 1);
                mediaUri = resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values);
                if (mediaUri == null) throw new IOException("cannot create the file in Downloads");
                out = resolver.openOutputStream(mediaUri);
                if (out == null) throw new IOException("cannot open the Downloads file");
                copyStream(in, out);
                out.close();
                out = null;
                ContentValues done = new ContentValues();
                done.put(MediaStore.MediaColumns.IS_PENDING, 0);
                resolver.update(mediaUri, done, null, null);
                return new DownloadResult(name);
            }
            File dir = Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS);
            if (!dir.exists() && !dir.mkdirs()) {
                throw new IOException("cannot open the Downloads folder");
            }
            file = uniqueFile(dir, name);
            out = new FileOutputStream(file);
            copyStream(in, out);
            out.close();
            out = null;
            MediaScannerConnection.scanFile(getApplicationContext(),
                    new String[]{file.getAbsolutePath()}, new String[]{mime}, null);
            return new DownloadResult(file.getName());
        } catch (Exception e) {
            if (out != null) { try { out.close(); } catch (Exception ignored) { } }
            if (mediaUri != null) {
                try {
                    getApplicationContext().getContentResolver().delete(mediaUri, null, null);
                } catch (Exception ignored) { }
            }
            if (file != null) {
                try { file.delete(); } catch (Exception ignored) { }
            }
            throw e;
        } finally {
            if (in != null) { try { in.close(); } catch (Exception ignored) { } }
            if (c != null) c.disconnect();
        }
    }

    private void copyStream(InputStream in, OutputStream out) throws IOException {
        byte[] buf = new byte[64 * 1024];
        int n;
        while ((n = in.read(buf)) != -1) out.write(buf, 0, n);
        out.flush();
    }

    private String chooseFileName(String disposition, String headerDisposition,
                                  String urlName, String mime) {
        String raw = extractFileName(TextUtils.isEmpty(headerDisposition)
                ? disposition : headerDisposition);
        if (TextUtils.isEmpty(raw)) raw = extractFileName(disposition);
        if (TextUtils.isEmpty(raw) && !TextUtils.isEmpty(urlName)) {
            try {
                raw = URLDecoder.decode(urlName, "UTF-8");
            } catch (Exception e) {
                raw = urlName;
            }
        }
        if (TextUtils.isEmpty(raw)) {
            String ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mime);
            raw = "project-yt-video" + (TextUtils.isEmpty(ext) ? ".mp4" : "." + ext);
        }
        raw = raw.replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]", "_").trim();
        while (raw.startsWith(".")) raw = raw.substring(1);
        if (raw.length() > 120) {
            int dot = raw.lastIndexOf('.');
            String ext = dot > 0 && raw.length() - dot <= 8 ? raw.substring(dot) : "";
            raw = raw.substring(0, 120 - ext.length()) + ext;
        }
        if (TextUtils.isEmpty(raw)) raw = "project-yt-video.mp4";
        if (!raw.contains(".")) {
            String ext = MimeTypeMap.getSingleton().getExtensionFromMimeType(mime);
            raw += TextUtils.isEmpty(ext) ? ".mp4" : "." + ext;
        }
        return raw;
    }

    private String extractFileName(String disposition) {
        if (TextUtils.isEmpty(disposition)) return null;
        try {
            Matcher star = Pattern.compile("filename\\*=(?:UTF-8'')?([^;]+)",
                    Pattern.CASE_INSENSITIVE).matcher(disposition);
            if (star.find()) {
                String v = star.group(1).trim();
                if (v.startsWith("\"") && v.endsWith("\"") && v.length() > 1) {
                    v = v.substring(1, v.length() - 1);
                }
                return URLDecoder.decode(v, "UTF-8");
            }
            Matcher plain = Pattern.compile("filename=\"([^\"]+)\"",
                    Pattern.CASE_INSENSITIVE).matcher(disposition);
            if (plain.find()) return plain.group(1).trim();
            Matcher bare = Pattern.compile("filename=([^;\\s]+)",
                    Pattern.CASE_INSENSITIVE).matcher(disposition);
            if (bare.find()) return bare.group(1).trim();
        } catch (Exception ignored) { }
        return null;
    }

    private File uniqueFile(File dir, String name) {
        File candidate = new File(dir, name);
        if (!candidate.exists()) return candidate;
        int dot = name.lastIndexOf('.');
        String stem = dot > 0 ? name.substring(0, dot) : name;
        String ext = dot > 0 ? name.substring(dot) : "";
        for (int i = 1; i < 100; i++) {
            candidate = new File(dir, stem + " (" + i + ")" + ext);
            if (!candidate.exists()) return candidate;
        }
        return new File(dir, stem + "-" + System.currentTimeMillis() + ext);
    }

    /* ---------------- activity lifecycle ---------------- */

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
        if (setupVisible || web == null) {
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
        resumed = true;
        if (web != null) {
            web.onResume();
            web.resumeTimers();
        }
        if (setupVisible) checkServer(false);
        else if (splashView != null && splashView.getVisibility() == View.VISIBLE) {
            checkServer(false);
        }
    }

    @Override
    protected void onPause() {
        resumed = false;
        handler.removeCallbacks(autoRetry);
        if (web != null) {
            web.onPause();
            web.pauseTimers();
        }
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        destroyed = true;
        resumed = false;
        handler.removeCallbacksAndMessages(null);
        downloadExecutor.shutdown();
        if (fileCallback != null) {
            fileCallback.onReceiveValue(null);
            fileCallback = null;
        }
        if (web != null) {
            WebView old = web;
            web = null;
            if (old.getParent() instanceof ViewGroup) {
                ((ViewGroup) old.getParent()).removeView(old);
            }
            old.loadUrl("about:blank");
            old.destroy();
        }
        super.onDestroy();
    }
}
