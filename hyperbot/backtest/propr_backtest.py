#!/usr/bin/env python3
"""
NautilusTrader Native Backtest for the Propr Classic 1-Step CPPI Strategy
=========================================================================
Executes `hyperbot.strategies.propr_cppi_dispersion.ProprCppiDispersionStrategy`
through the shared harness `hyperbot.backtest.cppi_harness`.

Research-config match (config/propr_classic_1step.yaml): capital 25000, static_floor
23500, cushion_multiplier 5.0, gear_cap 0.40, top_assets_count 4, max_asset_weight 0.25.

CRITICAL: use_vol_haircut=False and use_cushion_ratchet=False here, unlike the live
strategy defaults (True/True). The vectorized research validated the pure dynamic_gear
m=5 cap=0.40 rule, so the Nautilus run must match EXACTLY that.

KNOWN GAPS (documented, not fixed here):
- Price data is Binance USDT-perp proxy, not the live venue's book.
- The -2.20% quote-tick breaker is unreachable in a bar-only backtest (no ticks fed);
  the intraday 3% touch is covered by
  `python -m vectorflow.cli backtest propr_classic_1step --propr`.
- Live bybit_executor attaches 4% SL / 10% TP brackets and uses m=6.0; this backtest
  uses m=5.0 with no brackets per the research config.
- journal_path is configured but never written by the strategy.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any, Dict, List, Optional

from hyperbot.backtest.cppi_harness import (  # noqa: F401  (re-exported for callers)
    CUSHION_MULTIPLIER,
    GEAR_CAP,
    PROPR_CAPITAL,
    PROPR_DAILY_LOSS,
    PROPR_STATIC_BARRIER,
    PROPR_STATIC_FLOOR,
    PROPR_TARGET_EQUITY,
    VENUE_STR,
    VOLUME_SCALE,
    CppiBacktestSpec,
    build_research_funding_lookup,
    load_propr_bars,
    load_raw_hourly,
    print_audit_summary,
    run_cppi_nautilus_backtest,
    write_backtest_artifact,
)
from hyperbot.strategies.propr_cppi_dispersion import (
    ProprCppiDispersionStrategy,
    ProprCppiStrategyConfig,
)
from vectorflow.strategies.prop_firm_multi_factor import compute_propr_cppi_allocations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ProprNautilusBacktest")

_PARITY_PARAMS: Dict[str, Any] = {
    "top_assets_count": 4,
    "max_asset_weight": 0.25,
    "use_vol_haircut": False,
    "use_cushion_ratchet": False,
}

PROPR_SPEC = CppiBacktestSpec(
    name="propr_classic_1step",
    strategy_cls=ProprCppiDispersionStrategy,
    config_cls=ProprCppiStrategyConfig,
    allocation_fn=compute_propr_cppi_allocations,
    # Match the validated pure m=5 cap=0.40 rule: both overlays OFF.
    strategy_config_extra=lambda venue: {"use_vol_haircut": False, "use_cushion_ratchet": False},
    parity_params=_PARITY_PARAMS,
    config_summary_extra={"use_vol_haircut": False, "use_cushion_ratchet": False},
)

KNOWN_GAPS = [
    "Price data is Binance USDT-perp proxy, not the live venue's book; venue labeled BYBIT for the real fee model.",
    "The -2.20% quote-tick breaker is unreachable in a bar-only backtest (no ticks fed); intraday 3% touch covered by the vectorized hourly path (python -m vectorflow.cli backtest propr_classic_1step --propr).",
    "Live bybit_executor attaches 4% SL / 10% TP and uses m=6.0; this backtest uses m=5.0 with no brackets per the research config.",
    "journal_path is configured but never written by the strategy.",
]


def run_propr_nautilus_backtest(
    capital: float = PROPR_CAPITAL,
    gear_cap: float = GEAR_CAP,
    venue_str: str = VENUE_STR,
) -> Dict[str, Any]:
    """Execute ProprCppiDispersionStrategy through NautilusTrader BacktestEngine."""
    return run_cppi_nautilus_backtest(PROPR_SPEC, capital=capital, gear_cap=gear_cap, venue_str=venue_str)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run NautilusTrader native backtest for Propr Classic 1-Step CPPI.")
    parser.add_argument("--capital", type=float, default=PROPR_CAPITAL, help="Starting capital (default: $25,000)")
    parser.add_argument("--gear-cap", type=float, default=GEAR_CAP, help="Gross gear cap (default: 0.40)")
    parser.add_argument(
        "--output", type=str, default="artifacts/propr_nautilus_backtest.json",
        help="JSON artifact path (default: artifacts/propr_nautilus_backtest.json)",
    )
    args = parser.parse_args(argv)

    res = run_propr_nautilus_backtest(capital=args.capital, gear_cap=args.gear_cap)
    print_audit_summary(
        res,
        "PROPR CLASSIC 1-STEP CPPI -- NAUTILUS NATIVE BACKTEST AUDIT",
        extra_lines=("Overlays:               no ratchet, no vol haircut (matches validated research)",),
    )
    write_backtest_artifact(res, args.output, include_fills=True, extra={"known_gaps": KNOWN_GAPS})
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
