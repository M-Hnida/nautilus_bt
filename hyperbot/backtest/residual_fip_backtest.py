#!/usr/bin/env python3
"""
NautilusTrader Native Backtest for the Residual Momentum & FIP Multi-Factor Strategy
====================================================================================
Executes `hyperbot.strategies.residual_fip_dispersion.ResidualFipDispersionStrategy`
through the shared harness `hyperbot.backtest.cppi_harness`.

Research-config match (config/residual_fip_multi_factor.yaml): capital $25,000,
static_floor $23,500, cushion_multiplier 5.0, gear_cap 0.40, top_assets_count 4,
max_asset_weight 0.25, residual_weight 0.30, base_score_weight 0.70.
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
from hyperbot.strategies.residual_fip_dispersion import (
    ResidualFipDispersionStrategy,
    ResidualFipStrategyConfig,
)
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.strategies.residual_fip_multi_factor import compute_propr_cppi_allocations

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ResidualFipNautilusBacktest")

# Load the canonical 26-asset universe from config so the Nautilus backtest
# always runs on the same breadth as the VectorBT research engine.
_CFG = load_strategy_config("residual_fip_multi_factor")
_PARAMS: Dict[str, Any] = _CFG.get("parameters", _CFG)
UNIVERSE: tuple[str, ...] = tuple(
    _CFG.get("universe") or _PARAMS.get("universe") or []
)
if not UNIVERSE:
    raise RuntimeError("residual_fip_multi_factor.yaml has no 'universe' key")

RESIDUAL_WEIGHT: float = float(_PARAMS.get("residual_weight", 0.30))
BASE_SCORE_WEIGHT: float = float(_PARAMS.get("base_score_weight", 0.70))
CONFIG_CAPITAL: float = float(_PARAMS.get("initial_cash", PROPR_CAPITAL))
CONFIG_STATIC_FLOOR: float = float(_PARAMS.get("static_floor", PROPR_STATIC_FLOOR))
CONFIG_CUSHION_MULTIPLIER: float = float(_PARAMS.get("cushion_multiplier", 5.5))
CONFIG_GEAR_CAP: float = float(_PARAMS.get("gear_cap", 0.45))
CONFIG_REBALANCE_TOLERANCE: float = float(_PARAMS.get("rebalance_tolerance", 0.02))
CONFIG_WARMUP_BARS: int = int(_PARAMS.get("warmup_bars", 5))
CONFIG_DAILY_LOSS_LIMIT: float = float(_PARAMS.get("daily_loss_limit", 0.03))
CONFIG_TARGET_PROFIT: float = float(_PARAMS.get("target_profit", 0.10))

_PARITY_PARAMS: Dict[str, Any] = {
    "top_assets_count": int(_PARAMS.get("top_assets_count", 4)),
    "max_asset_weight": float(_PARAMS.get("max_asset_weight", 0.25)),
    "benchmark_symbol": str(_PARAMS.get("benchmark_symbol", "BTCUSDT")),
    "residual_weight": RESIDUAL_WEIGHT,
    "base_score_weight": BASE_SCORE_WEIGHT,
    "use_correlation_governor": bool(_PARAMS.get("use_correlation_governor", True)),
    "use_orthogonal_bear_sleeve": bool(_PARAMS.get("use_orthogonal_bear_sleeve", True)),
    "bear_sleeve_scale": float(_PARAMS.get("bear_sleeve_scale", 0.04)),
}

RESIDUAL_FIP_SPEC = CppiBacktestSpec(
    name="residual_fip_multi_factor",
    strategy_cls=ResidualFipDispersionStrategy,
    config_cls=ResidualFipStrategyConfig,
    allocation_fn=compute_propr_cppi_allocations,
    symbols=UNIVERSE,                             # 26-asset production universe from config
    strategy_config_extra=lambda venue: {
        "benchmark_symbol": f"BTCUSDT-PERP.{venue}",
        "residual_weight": RESIDUAL_WEIGHT,
        "base_score_weight": BASE_SCORE_WEIGHT,
        "use_correlation_governor": bool(_PARAMS.get("use_correlation_governor", True)),
        "cushion_multiplier": CONFIG_CUSHION_MULTIPLIER,
        "gear_cap": CONFIG_GEAR_CAP,
        "static_floor": CONFIG_STATIC_FLOOR,
        "rebalance_tolerance": CONFIG_REBALANCE_TOLERANCE,
        "warmup_bars": CONFIG_WARMUP_BARS,
        "initial_capital": CONFIG_CAPITAL,
    },
    parity_params=_PARITY_PARAMS,
    # Strategy buffers are keyed by instrument id, so the benchmark must be too.
    parity_rerun_overrides=lambda venue: {"benchmark_symbol": f"BTCUSDT-PERP.{venue}"},
    config_summary_extra={
        "residual_weight": RESIDUAL_WEIGHT,
        "base_score_weight": BASE_SCORE_WEIGHT,
        "target_profit": CONFIG_TARGET_PROFIT,
        "daily_loss_limit": CONFIG_DAILY_LOSS_LIMIT,
    },
)


def run_residual_fip_nautilus_backtest(
    capital: Optional[float] = None,
    gear_cap: Optional[float] = None,
    cushion_multiplier: Optional[float] = None,
    venue_str: str = VENUE_STR,
) -> Dict[str, Any]:
    """Execute ResidualFipDispersionStrategy through NautilusTrader BacktestEngine."""
    return run_cppi_nautilus_backtest(
        RESIDUAL_FIP_SPEC,
        capital=capital or CONFIG_CAPITAL,
        gear_cap=gear_cap or CONFIG_GEAR_CAP,
        cushion_multiplier=cushion_multiplier or CONFIG_CUSHION_MULTIPLIER,
        venue_str=venue_str,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run NautilusTrader native backtest for Residual FIP Multi-Factor Strategy.")
    parser.add_argument("--capital", type=float, default=None, help=f"Starting capital (default from YAML: ${CONFIG_CAPITAL:,.2f})")
    parser.add_argument("--gear-cap", type=float, default=None, help=f"Gross gear cap (default from YAML: {CONFIG_GEAR_CAP:.2f})")
    parser.add_argument("--cushion-multiplier", type=float, default=None, help=f"Cushion multiplier (default from YAML: {CONFIG_CUSHION_MULTIPLIER:.2f})")
    parser.add_argument(
        "--output", type=str, default="artifacts/residual_fip_nautilus_backtest.json",
        help="JSON artifact path (default: artifacts/residual_fip_nautilus_backtest.json)",
    )
    args = parser.parse_args(argv)

    res = run_residual_fip_nautilus_backtest(
        capital=args.capital,
        gear_cap=args.gear_cap,
        cushion_multiplier=args.cushion_multiplier,
    )
    print_audit_summary(
        res,
        "RESIDUAL MOMENTUM & FIP STRATEGY -- NAUTILUS EVENT-DRIVEN BACKTEST AUDIT",
        extra_lines=(
            f"Residual Weight:        {RESIDUAL_WEIGHT:.2f} (Base Multi-Factor: {BASE_SCORE_WEIGHT:.2f})",
        ),
    )
    write_backtest_artifact(res, args.output)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
