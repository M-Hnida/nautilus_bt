#!/usr/bin/env python3
"""
Residual Momentum & FIP Multi-Factor Strategy Runner
====================================================
Thin CLI wrapper executing the production Residual Momentum & FIP Strategy
through the unified institutional BacktestRunner.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.backtest.metrics import (
    PROPR_CAPITAL,
    PROPR_DAILY_LOSS,
    PROPR_STATIC_FLOOR,
    PROPR_TARGET_PROFIT as PROPR_TARGET,
)
from vectorflow.backtest.runner import run_backtest
from vectorflow.core.data_loader import load_universe as _load_universe

DEFAULT_SYMBOLS: List[str] = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

PROPR_STATIC_BARRIER: float = (PROPR_CAPITAL - PROPR_STATIC_FLOOR) / PROPR_CAPITAL
PROPR_FEE: float = 275.0
CUSHION_MULTIPLIER: float = 5.0
GEAR_CAP: float = 0.40
TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
MONTHS_PER_DAY: float = 30.4375


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Residual Momentum & FIP Multi-Factor Strategy Runner"
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Generate interactive HTML trade plot",
    )
    parser.add_argument(
        "--plot-path",
        type=str,
        default=None,
        help="Custom output path for the interactive trade plot",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Filter trade plot to a specific symbol",
    )
    args = parser.parse_args()

    run_backtest(
        strategy_name="residual_fip_multi_factor",
        evaluate_propr=True,
        plot=args.plot,
        plot_path=args.plot_path,
        symbol=args.symbol,
    )


if __name__ == "__main__":
    main()
