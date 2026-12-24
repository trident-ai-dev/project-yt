"""Build the portable Project YT ZIP package (spec §39/§52).

Verifies:
  - no development-workspace absolute paths inside the package
  - no embedded secrets
  - no temporary media / caches / vaults
  - launcher + bootstrap manifests present
"""
from __future__ import annotations

import json

import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

EXCLUDE_DIRS = {
    "__pycache__", ".git", ".arena", ".cache", ".pytest_cache",
    "node_modules", "dist", "build", ".venv", "output", "target",
}
EXCLUDE_FILES = {"*.pyc", "*.part", "*.log", ".DS_Store"}
EXCLUDE_GLOBS = ("work/", "outputs/", "models/", "cache/")

SECRET_PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9_\-]{10,}"),
    re.compile(r"(?:api[_-]?key|authorization)\s*[:=]\s*[\"'][A-Za-z0-9_\-]{16,}[\"']", re.I),
]

DEV_PATH_MARKERS = [
    re.compile(r"/home/[^/]+/project_yt(?:/|$)"),
    re.compile(r"PROJECT_YT_HOME=/home/[^/\s]+"),
]


def should_exclude(path: Path) -> bool:
    rel = str(path.relative_to(ROOT))
    parts = set(Path(rel).parts)
    if parts & EXCLUDE_DIRS:
        return True
    if path.is_file():
        for pat in EXCLUDE_FILES:
            if path.match(pat):
                return True
        for g in EXCLUDE_GLOBS:
            if g.endswith("/") and rel.startswith(g):
                return True
            if not g.endswith("/") and path.name.endswith(g[1:]):
                return True
    return False


def build(out_path: str) -> dict:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    files: list[tuple[str, str]] = []
    total = 0
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or should_exclude(path):
            continue
        rel = str(path.relative_to(ROOT))
        files.append((rel, str(path)))
        total += path.stat().st_size

    report = {"files": len(files), "bytes": total, "problems": []}

    # verification pass
    for rel, abs_path in files:
        if not rel.endswith((".py", ".sh", ".json", ".md", ".html", "yt")):
            continue
        try:
            text = Path(abs_path).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        # tests intentionally contain fake secret-looking fixtures; scan the
        # runtime code only
        if not rel.startswith("tests/"):
            for pat in SECRET_PATTERNS:
                if pat.search(text):
                    report["problems"].append(f"possible secret in {rel}")
        if "build_zip" not in rel:
            for marker in DEV_PATH_MARKERS:
                if marker.search(text) and "spec" not in rel.lower():
                    report["problems"].append(f"dev path marker in {rel}")

    # required entries
    required = ["launcher/yt", "requirements.txt", "bootstrap/manifest.py",
                "bootstrap/doctor.py", "bootstrap/installer.py",
                "bootstrap/scraper_check.py", "TERMUX_SETUP.md",
                "server/main.py", "server/static/index.html", "app/version.py",
                "assets/smoke_test.mp3", "README.md"]
    for req in required:
        if req not in [f[0] for f in files]:
            report["problems"].append(f"missing required entry: {req}")

    EXECUTABLES = {"launcher/yt"}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for rel, abs_path in files:
            info = zipfile.ZipInfo(f"project_yt/{rel}")
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3          # unix — makes external_attr the
                                            # unix permission bits for unzip
                                            # AND python zipfile extractors
            if rel in EXECUTABLES:
                # preserve the executable bit across unzip — a plain zipfile
                # write() stores 0644 and the phone then gets
                # "./launcher/yt: Permission denied" on first use
                info.external_attr = 0o755 << 16
            else:
                info.external_attr = 0o644 << 16
            with open(abs_path, "rb") as fh:
                zf.writestr(info, fh.read())

    # post-write verification: the launcher entry MUST be executable
    with zipfile.ZipFile(out, "r") as zf:
        mode = zf.getinfo("project_yt/launcher/yt").external_attr >> 16
        if not (mode & 0o100):
            report["problems"].append("launcher/yt lost its executable bit in the zip")
    report["zip"] = str(out)
    report["zip_size"] = out.stat().st_size
    report["ok"] = not report["problems"]
    return report


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "build" / "project-yt.zip")
    rep = build(target)
    print(json.dumps(rep, indent=2))
    if rep["problems"]:
        print("PROBLEMS FOUND:")
        for p in rep["problems"]:
            print(" -", p)
    else:
        print("PACKAGE VERIFIED ✓")
