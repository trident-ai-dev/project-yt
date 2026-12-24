"""Print the real hardware backends Project YT can use on this phone."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.media import hardware


def main() -> int:
    selftest = "--selftest" in sys.argv[1:]
    print(json.dumps(hardware.report(run_selftest=selftest), indent=2,
                     sort_keys=True))
    print("\nproduction backends:")
    print(json.dumps(hardware.production_backend(), indent=2, sort_keys=True))
    if selftest:
        print("\nNNAPI self-test above is authoritative for actual compute use.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
