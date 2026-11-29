#!/usr/bin/env python3
"""Validate the simulated momentum configuration."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.multicycle import main

if __name__ == "__main__":
    raise SystemExit(
        main(
            default_config="config.rayn-momentum-paper.toml",
            default_chart=ROOT / "reports/evidence/momentum-paper-backtest.png",
            default_recent=ROOT / "data_recent",
        )
    )
