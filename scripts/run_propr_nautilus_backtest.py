#!/usr/bin/env python3
"""Thin CLI for the Propr Classic 1-Step CPPI NautilusTrader native backtest."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hyperbot.backtest.propr_backtest import main

if __name__ == "__main__":
    sys.exit(main())
