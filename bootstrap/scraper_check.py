"""Provider-native health report. Same test runner as the browser UI."""
from __future__ import annotations
import time
from app.mcp import source_monitor

MARK = {"working":"OK  ", "degraded":"WARN", "broken":"FAIL", "blocked":"BLOCK", "untested":"----", "disabled":"OFF "}

def run_report(category: str | None = None) -> dict:
    return source_monitor.run_checks(category=category)

def print_report() -> dict:
    print("PROJECT YT — REAL PROVIDER CHECK")
    print("Tests each website using its actual search/parser route.")
    print("=" * 72)
    report = run_report()
    totals = {"working":0,"degraded":0,"broken":0,"blocked":0,"untested":0,"disabled":0}
    for category, title in (("stock","STOCK FOOTAGE"),("sfx","SOUND EFFECTS"),("music","MUSIC")):
        rows = report["sources"][category]
        summary = report["summary"][category]
        print(f"\n{title}  {summary['working']}/{summary['enabled']} active working · {summary['disabled']} disabled")
        for row in rows:
            status=row["status"]
            totals[status]=totals.get(status,0)+1
            ms=f"{row['elapsed_ms']/1000:.1f}s" if row["tested_at"] else "—"
            count=f"{row['candidates']} candidates" if row["tested_at"] else "not tested"
            print(f"  [{MARK.get(status,'????')}] {row['name']:<19} {count:<17} {ms:>5}  {row['message'][:78]}")
    print("\n"+"="*72)
    print(f"TOTAL: {totals['working']} active working | {totals['disabled']} disabled | {totals['degraded']} no usable test hits | "
          f"{totals['broken']} broken | {totals['blocked']} blocked/rate-limited")
    print("A yellow result means the test route ran but returned no eligible assets for its test query.")
    print("Run 'yt scrapers' again later to retest. No video generation is started.")
    return report

if __name__ == "__main__":
    print_report()
