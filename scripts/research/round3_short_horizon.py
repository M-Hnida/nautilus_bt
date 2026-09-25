#!/usr/bin/env python3
"""Round 3: short-horizon market-neutral sleeves. Design committed before any of these runs.

Goal: a fast Propr pass needs roughly net Sharpe ~3 (a slow, daily cross-sectional book like
carry reaches ~1.3-1.5). Higher Sharpe comes from many small, independent, short-horizon bets --
if they survive costs. Churn (fills, traded notional, fee share) is therefore a gate.

Window: development 2020-07-01 -> 2025-11-30 (in-sample); holdout from 2025-12-01 stays locked.
Universe: every candidate perp alive in the window, point-in-time top 30 by trailing 30-day quote
volume. Propr costs (7.5 bp + 1 bp), CPPI m=5 cap 0.3, rolling Propr challenges every 14 days,
pessimistic intrabar marking. Execution: decision at the signal-bar close, fill one hour later.

Candidates (one ledger trial each):
  rr_4h_lb1   residual_reversal, 4h bars, reversal of the last 4h BTC-residual return
  rr_4h_lb6   residual_reversal, 4h bars, reversal of the last 24h residual return
  ft_pre2     funding_timing, 1h bars, exposure over the 2 hours before each settlement
  ft_pre4     funding_timing, 1h bars, exposure over the 4 hours before each settlement
  (all: n_per_side=5; residual beta over 7 days; inverse-vol within each leg)

Pre-registered verdicts
  SLEEVE PASS  net Sharpe >= 1.5 AND Sharpe / SE >= 3 AND fees <= 60% of pre-fee P&L
  PROPR PASS   rolling challenge pass >= 70% AND fail <= 10%
Anything else is FAILED and reported as such. Blending sleeves is a later round and only for
sleeves that PASS (the engine blends signals on one timeframe).

    python -m scripts.research.round3_short_horizon
"""

from __future__ import annotations

from typing import Any, Dict

from scripts.research.carry_study import COSTS, PROPR_CPPI, candidates
from vectorflow.sim import RunSpec
from vectorflow.sim.research import evaluate_candidate, format_result

DEV_WINDOW = ("2020-07-01", "2025-11-30 23:00")
BASE: Dict[str, Any] = {"n_per_side": 5, "liquidity_top_n": 30}
CANDIDATES = (
    ("rr_4h_lb1", "residual_reversal", "4h", {"lookback": 1, "beta_window": 42, "vol_window": 42},
     "4h BTC-residual moves overshoot and revert."),
    ("rr_4h_lb6", "residual_reversal", "4h", {"lookback": 6, "beta_window": 42, "vol_window": 42},
     "1-day BTC-residual moves overshoot and revert."),
    ("ft_pre2", "funding_timing", "1h", {"pre_hours": 2, "vol_window": 168},
     "Payers trim in the 2 hours before a funding settlement."),
    ("ft_pre4", "funding_timing", "1h", {"pre_hours": 4, "vol_window": 168},
     "Payers trim in the 4 hours before a funding settlement."),
)


def spec(strategy: str, timeframe: str, params: Dict[str, Any], universe) -> RunSpec:
    return RunSpec.model_validate({
        "name": f"round3_{strategy}", "strategy": strategy, "params": {**BASE, **params}, "universe": universe,
        "initial_cash": 25_000, "warmup_days": 60, "data_source": "binance_um", "alignment": "listed",
        "execution": {**COSTS, "venue": "BYBIT", "signal_timeframe": timeframe},
        "sizing": PROPR_CPPI, "deadband": {"mode": "l1", "threshold": 0.02},
    })


def verdict(result: Dict[str, Any]) -> str:
    f, c = result["full_period"], result["challenges"]["propr_1step"]
    sleeve = f["sharpe"] >= 1.5 and f["sharpe"] / f["sharpe_se"] >= 3.0 and f["fee_share_of_gross_pnl"] <= 0.60
    propr = c["pass_rate"] >= 0.70 and c["fail_rate"] <= 0.10
    return f"SLEEVE {'PASS' if sleeve else 'FAILED'} | PROPR {'PASS' if propr else 'FAILED'}"


def main() -> int:
    universe = candidates(DEV_WINDOW)
    for label, strategy, timeframe, params, why in CANDIDATES:
        res = evaluate_candidate(label, why, spec(strategy, timeframe, params, universe), ["propr_1step"],
                                 window=DEV_WINDOW)
        print(format_result(res), flush=True)
        print(f"    -> {verdict(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
