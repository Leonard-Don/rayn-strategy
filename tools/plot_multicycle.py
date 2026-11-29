#!/usr/bin/env python3
"""Plot momentum over the requested market window."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.multicycle import main

if __name__ == "__main__":
    raise SystemExit(main(default_chart=ROOT / "reports/evidence/rayn-momentum-multicycle.png", full_only=True))
