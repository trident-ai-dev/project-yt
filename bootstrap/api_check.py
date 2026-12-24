"""CLI diagnostics for Project YT media API credentials (never prints secrets)."""
from __future__ import annotations

import argparse
import time

from ytv2 import media_apis


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Project YT media API credentials")
    parser.add_argument("--status", action="store_true", help="show saved health without making requests")
    parser.add_argument("--check", "--verify-all", action="store_true",
                        help="make one minimal official API request per saved credential")
    args = parser.parse_args()

    result = media_apis.snapshot() if args.status else media_apis.check_all(all_keys=True)
    check_rows = result.get("checks", [])
    checks = {row.get("key"): row for row in check_rows if row.get("key")}
    failed = sum(1 for row in check_rows if not row.get("ok"))
    print("Project YT — Media API status")
    print("=" * 48)
    for category, title in (("stock", "STOCK FOOTAGE"), ("sfx", "SOUND EFFECTS"),
                            ("music", "MUSIC")):
        print(f"\n{title}")
        rows = result.get("providers", {}).get(category, [])
        seen = set()
        for row in rows:
            provider = row.get("id")
            if provider in seen:
                continue
            seen.add(provider)
            keys = row.get("keys") or []
            name = row.get("name", provider or "Unknown")
            status = str(row.get("status") or "untested").upper()
            count = int(row.get("configured_keys") or 0)
            cooldown = max(0, int(float(row.get("cooldown_until") or 0) - time.time()))
            latency = int(row.get("elapsed_ms") or 0)
            print(f"  {name:<12} {status:<14} keys={count} latency={latency}ms" +
                  (f" cooldown={cooldown}s" if cooldown else ""))
            if not count:
                print("    └─ No credentials saved")
            elif keys:
                for i, key in enumerate(keys, 1):
                    state = key.get("status", "saved").upper()
                    until = float(key.get("cooldown_until") or 0)
                    left = max(0, int(until - time.time()))
                    extra = f" · cooldown={left}s" if left else ""
                    print(f"    └─ Key {i}: {state}{extra}")
            if args.status:
                continue
            provider_checks = [x for x in checks.values()
                               if str(x.get("key") or "").startswith(f"media_api.{provider}.")]
            for check in provider_checks:
                label = str(check.get("key") or "").rsplit(".", 1)[-1]
                state = "WORKING" if check.get("ok") else str(check.get("status") or "ERROR").upper()
                print(f"       credential {label}: {state} · {check.get('latency_ms', 0)}ms · {check.get('results', 0)} results")
                if not check.get("ok"):
                    failed += 1
    if args.status:
        print("\nStatus-only mode: no network calls made. Run ytkeys --check to verify keys.")
    else:
        total = len(check_rows)
        ok = total - failed
        print(f"\nCredential tests: {ok}/{total} responding")
        if failed:
            print("Some credentials need attention. Replace invalid keys in Settings → Media APIs.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
