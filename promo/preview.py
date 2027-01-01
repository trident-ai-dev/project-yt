#!/usr/bin/env python3
"""Smoke-render sample frames from the promo animation at chosen times."""
import base64, sys, time, threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
TIMES = [float(x) for x in sys.argv[1:]] or [0.6, 2.8, 5.5, 7.5, 9.0, 11.0, 12.8, 15.0, 16.8, 18.6, 20.5, 22.2, 24.6, 26.8, 28.5, 30.7, 35.5, 38.5]
out = ROOT / "qa"
out.mkdir(exist_ok=True)

class Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(ROOT.parent)))
threading.Thread(target=server.serve_forever, daemon=True).start()
port = server.server_address[1]

with sync_playwright() as p:
    browser = p.chromium.launch(args=["--no-sandbox", "--disable-dev-shm-usage"])
    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    page.goto(f"http://127.0.0.1:{port}/promo/index.html")
    page.evaluate("window.promoReady")
    for t in TIMES:
        t0 = time.time()
        data = page.evaluate("t => window.frameData(t)", t)
        raw = base64.b64decode(data.split(",", 1)[1])
        path = out / f"sample-{t:05.2f}.jpg"
        path.write_bytes(raw)
        print(f"{t:5.2f}s {len(raw)//1024:4d}KB {time.time()-t0:.2f}s {path.name}", flush=True)
    if errors:
        print("PAGE ERRORS:", errors[:10])
    browser.close()
server.shutdown()
