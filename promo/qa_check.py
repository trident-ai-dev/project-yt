#!/usr/bin/env python3
"""Programmatic QA for the finished promo: streams, every frame, and audio."""
import json, re, shutil, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
video = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent / "releases" / "ProjectYT-Promo-1080p.mp4"
ffmpeg = shutil.which("ffmpeg") or "/opt/freebuff/ffmpeg/b6.1.1/ffmpeg"
ffprobe = shutil.which("ffprobe") or str(Path(ffmpeg).with_name("ffprobe"))
report = {"file": str(video), "bytes": video.stat().st_size}

# 1. container and streams
probe = json.loads(subprocess.check_output([ffprobe, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(video)]))
v = next(s for s in probe["streams"] if s["codec_type"] == "video")
a = next(s for s in probe["streams"] if s["codec_type"] == "audio")
report["video"] = {k: v.get(k) for k in ("codec_name", "profile", "width", "height", "pix_fmt", "r_frame_rate", "avg_frame_rate", "nb_frames", "duration", "bit_rate")}
report["audio"] = {k: a.get(k) for k in ("codec_name", "profile", "sample_rate", "channels", "channel_layout", "duration", "bit_rate")}
report["format"] = {k: probe["format"].get(k) for k in ("format_name", "duration", "size", "bit_rate")}

# 2. decode every frame at low resolution and scan luminance, black frames, freezes
W, H = 160, 90
raw = subprocess.check_output([ffmpeg, "-v", "error", "-i", str(video), "-vf", f"scale={W}:{H}:flags=area", "-pix_fmt", "gray", "-f", "rawvideo", "-"])
frames = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.int16)
n = len(frames)
mean = frames.reshape(n, -1).mean(axis=1)
std = frames.reshape(n, -1).std(axis=1)
diff = np.abs(np.diff(frames, axis=0)).reshape(n - 1, -1).mean(axis=1)
diff = np.insert(diff, 0, 99.0)
report["frames_scanned"] = n
report["luma_mean_min"] = float(mean.min())
report["luma_mean_max"] = float(mean.max())
report["luma_mean_overall"] = float(mean.mean())
black = [i for i in range(n) if mean[i] < 6.0]
report["near_black_frames"] = {"count": len(black), "first": black[:12], "last": black[-12:]}
# freeze runs: consecutive frames with almost no change, at least 9 frames (0.3 s)
freeze_runs = []
run_start = None
for i in range(1, n):
    if diff[i] < 0.12:
        if run_start is None:
            run_start = i - 1
    else:
        if run_start is not None and i - run_start >= 9:
            freeze_runs.append([run_start, i - 1, i - run_start])
        run_start = None
if run_start is not None and n - run_start >= 9:
    freeze_runs.append([run_start, n - 1, n - run_start])
report["freeze_runs_ge_0.3s"] = freeze_runs
# duplicate frames (exact identical after scale)
dup = [i for i in range(1, n) if diff[i] == 0.0]
report["exact_duplicate_frame_count"] = len(dup)
# cut spikes: biggest frame-to-frame changes
idx = np.argsort(diff)[-12:][::-1]
report["largest_changes"] = [{"frame": int(i), "t": round(float(i) / 30.0, 2), "diff": round(float(diff[i]), 2)} for i in idx]
# brightness by scene
scenes = [(0, 4.42, "intro"), (4.42, 9.72, "capture"), (9.72, 13.82, "search"), (13.82, 19.16, "edit"),
          (19.16, 21.24, "review"), (21.24, 22.84, "track"), (22.84, 25.90, "export"), (25.90, 29.06, "open"),
          (29.06, 31.46, "kinetic"), (31.46, 40.0, "outro")]
report["scene_luma"] = []
for s, e, name in scenes:
    seg = mean[int(s * 30):min(n, int(e * 30))]
    report["scene_luma"].append({"scene": name, "mean": round(float(seg.mean()), 1), "min": round(float(seg.min()), 1), "max": round(float(seg.max()), 1)})

# 3. audio loudness, true peak, silence
err = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(video), "-map", "0:a:0", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr
tail = err[err.rfind("Summary:"):] if "Summary:" in err else err[-2000:]
report["loudness_summary"] = tail.strip()
sil = subprocess.run([ffmpeg, "-hide_banner", "-nostats", "-i", str(video), "-map", "0:a:0", "-af", "silencedetect=noise=-42dB:d=0.7", "-f", "null", "-"], capture_output=True, text=True).stderr
report["silence_events"] = re.findall(r"silence_(?:start|end): [0-9.]+", sil)

out = ROOT / "qa" / "qa-report.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
