#!/usr/bin/env python3
"""Render every frame from index.html and mux it with the audio mix."""
import argparse, base64, shutil, subprocess, sys, threading, time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
FPS = 30
DURATION = 40.0
TOTAL = int(FPS * DURATION)

class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "ProjectYT-Promo-1080p.mp4"))
    ap.add_argument("--crf", default="17")
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--start", type=int, default=0, help="first frame index")
    ap.add_argument("--end", type=int, default=TOTAL, help="last frame index (exclusive)")
    ap.add_argument("--audio", default=str(ROOT / "audio" / "mix.wav"))
    ap.add_argument("--video-only", action="store_true")
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg") or "/opt/freebuff/ffmpeg/b6.1.1/ffmpeg"
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-stats",
           "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-"]
    if not args.video_only:
        cmd += ["-i", args.audio]
    cmd += ["-map", "0:v:0"]
    if not args.video_only:
        cmd += ["-map", "1:a:0"]
    cmd += ["-c:v", "libx264", "-preset", args.preset, "-crf", args.crf, "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-level", "4.1", "-g", "60", "-bf", "2",
            "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709",
            "-movflags", "+faststart"]
    if not args.video_only:
        cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"]
    cmd += ["-t", f"{(args.end - args.start) / FPS:.6f}",
            "-metadata", "title=Project YT - Turn narration into video",
            "-metadata", "artist=Project YT",
            "-metadata", "comment=Code-rendered promo. https://github.com/trident-ai-dev/project-yt", str(out)]

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(ROOT.parent)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]

    proc = None
    t0 = time.time()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
            page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"http://127.0.0.1:{port}/promo/index.html")
            page.evaluate("window.promoReady")
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            for i in range(args.start, args.end):
                t = i / FPS
                data = page.evaluate("t => window.frameData(t)", t)
                raw = base64.b64decode(data.split(",", 1)[1])
                try:
                    proc.stdin.write(raw)
                except BrokenPipeError:
                    break
                if (i - args.start) % 60 == 0:
                    print(f"frame {i}/{args.end} t={t:.2f}s elapsed={time.time()-t0:.1f}s", flush=True)
            if errors:
                print("PAGE ERRORS:", errors[:10], flush=True)
            browser.close()
    finally:
        server.shutdown()
        if proc is not None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            rc = proc.wait()
            print(f"ffmpeg exit {rc}; wrote {out} ({out.stat().st_size if out.exists() else 0} bytes) in {time.time()-t0:.1f}s", flush=True)
            if rc != 0:
                sys.exit(rc)

if __name__ == "__main__":
    main()
