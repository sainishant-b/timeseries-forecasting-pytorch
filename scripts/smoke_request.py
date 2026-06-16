"""Send a sample forecast request to a running API instance.

Usage:
    python scripts/smoke_request.py                 # http://localhost:8001
    python scripts/smoke_request.py http://host:8001
"""

from __future__ import annotations

import json
import math
import sys
import urllib.request


def main() -> None:
    base = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8001"
    # 168 points (default input_len) of a synthetic daily-seasonal signal.
    history = [10.0 + 2.0 * math.sin(2 * math.pi * i / 24) for i in range(168)]
    req = urllib.request.Request(
        f"{base}/forecast",
        data=json.dumps({"history": history}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        print(json.dumps(json.load(resp), indent=2))


if __name__ == "__main__":
    main()
