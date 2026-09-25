#!/usr/bin/env python3
"""Funding-carry study: PRE-REGISTERED criteria, committed before any of these runs.

Hypothesis: perps with persistently high funding are crowded leveraged longs that pay carry
and tend to unwind; shorting them and buying low-funding perps (dollar-neutral, inverse-vol
per leg) earns both. Designed on 2024-03-07 -> 2025-11-30 with a fixed 26-perp universe
(research log: METHODOLOGY §10). The model is FROZEN below; nothing is tuned in this study.

Phases
  A  Unseen past, 2020-07-01 -> 2024-03-06: never evaluated before. Point-in-time universe
     (every perp that was ever in Binance's top 60 by 30d quote volume, delisted ones included;
     eligibility = top 30 by trailing 30d quote volume at each decision). Survivorship-free.
  B  Holdout, 2025-12-01 -> end of data: opened once, only if A passes.

Venue: Propr (Hyperliquid perps). Costs 7.5 bp taker + 1 bp slippage. Lot steps: Bybit specs
where listed, derived otherwise (Hyperliquid specs are a later step).

Pre-registered PASS criteria (all must hold; any miss = FAILED, reported as such)
  A1  Sharpe >= 1.0 and Sharpe / SE >= 2.0                      (gross 0.5, fixed)
  A2  every calendar year with >= 6 months of data: return > 0
  A3  costs x2: Sharpe >= 0.7
  A4  profit ratios at gross 0.5: annual return per unit gross >= 20%, Calmar >= 1.5,
      fees <= 50% of gross (pre-fee) P&L
  A5  neighbours k in {3, 8}, funding window in {3, 14}: every Sharpe > 0.5
  A6  ablation: inverse-vol weighting and the liquidity filter each ESSENTIAL or dropped
  A7  Propr challenge (CPPI m=5, cap 0.3, pessimistic intrabar marking, attempt every 14 d):
      pass >= 70% and fail <= 10%
  B1  holdout Sharpe >= 0.6 x phase-A Sharpe; no Propr barrier breach at the challenge sizing

Also reported (not a gate): the fixed 26-perp universe over phase A, to measure survivorship
bias. Trial budget: 11 ledger entries (A: 1 + 1 comparator + 4 neighbours + 1 cost + 1 challenge
+ 2 ablation; B: 1).

    python -m scripts.research.carry_study A      # phase A
    python -m scripts.research.carry_study B      # holdout, only after A passes
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import pandas as pd

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import symbol_from_path
from vectorflow.core.paths import DATA_DIRECTORY
from vectorflow.sim import RunSpec
from vectorflow.sim.research import HOLDOUT_START, ablate, evaluate_candidate, format_ablation, format_result

PHASE_A = ("2020-07-01", "2024-03-06 23:00")
PHASE_B_START = HOLDOUT_START
FROZEN_PARAMS: Dict[str, Any] = {"n_per_side": 5, "funding_window": 7, "vol_window": 30, "liquidity_top_n": 30}
COSTS = {"fee_rate": 0.00075, "slippage_rate": 0.0001}


def candidates(window: tuple) -> List[str]:
    """Candidate perps with at least a month of bars inside `window` (others can never trade in it)."""
    start, end = pd.Timestamp(window[0], tz="UTC"), pd.Timestamp(window[1], tz="UTC")
    names = pd.read_csv(DATA_DIRECTORY / "binance_um" / "candidates_top60.csv", header=None)[0].tolist()
    keep = []
    for sym in names:
        days = pd.read_csv(DATA_DIRECTORY / "binance_um" / "daily" / f"{sym}.csv", index_col=0, parse_dates=True).index
        if ((days >= start) & (days <= end)).sum() >= 30:
            keep.append(sym)
    return keep


def carry_spec(params: Dict[str, Any], sizing: Dict[str, Any], universe: List[str], costs: Dict[str, float]) -> RunSpec:
    return RunSpec.model_validate({
        "name": "carry_study", "strategy": "funding_carry", "params": params, "universe": universe,
        "initial_cash": 25_000, "warmup_days": 60, "data_source": "binance_um", "alignment": "listed",
        "execution": {**costs, "venue": "BYBIT"}, "sizing": sizing,
        "deadband": {"mode": "l1", "threshold": 0.02},
    })


FIXED = {"mode": "fixed", "gross_scale": 0.5}
PROPR_CPPI = {"mode": "cppi", "cushion_multiplier": 5.0, "gear_cap": 0.3, "floor_pct": 0.06}


def phase_a() -> None:
    universe = candidates(PHASE_A)
    main = evaluate_candidate("carry_A_main", "Frozen carry, unseen 2020-2024, point-in-time universe.",
                              carry_spec(FROZEN_PARAMS, FIXED, universe, COSTS), [], window=PHASE_A)
    print(format_result(main), flush=True)

    wide = [symbol_from_path(p) for p in load_strategy_config("residual_fip_multi_factor")["csv_path"]]
    fixed26 = {k: v for k, v in FROZEN_PARAMS.items() if k != "liquidity_top_n"}
    comparator = evaluate_candidate("carry_A_fixed26", "Comparator: fixed 26-perp universe (survivorship-biased).",
                                    carry_spec(fixed26, FIXED, wide, COSTS), [], window=PHASE_A)
    print(format_result(comparator), flush=True)

    for tag, change in (("k3", {"n_per_side": 3}), ("k8", {"n_per_side": 8}),
                        ("fw3", {"funding_window": 3}), ("fw14", {"funding_window": 14})):
        res = evaluate_candidate(f"carry_A_{tag}", "Neighbour of the frozen model.",
                                 carry_spec({**FROZEN_PARAMS, **change}, FIXED, universe, COSTS), [], window=PHASE_A)
        print(format_result(res), flush=True)

    doubled = {k: 2 * v for k, v in COSTS.items()}
    res = evaluate_candidate("carry_A_costs_x2", "Frozen model at doubled fees and slippage.",
                             carry_spec(FROZEN_PARAMS, FIXED, universe, doubled), [], window=PHASE_A)
    print(format_result(res), flush=True)

    base = evaluate_candidate("carry_A_propr", "Frozen model sized for Propr (CPPI m=5 cap 0.3).",
                              carry_spec(FROZEN_PARAMS, PROPR_CPPI, universe, COSTS), ["propr_1step"],
                              window=PHASE_A)
    print(format_result(base), flush=True)
    print(format_ablation(ablate("carry_A", carry_spec(FROZEN_PARAMS, PROPR_CPPI, universe, COSTS), {
        "inverse_vol": {"inverse_vol": False},
        "liquidity_filter": {"liquidity_top_n": None},
    }, rule_set="propr_1step", base=base, window=PHASE_A)), flush=True)


def phase_b() -> None:
    universe = candidates((PHASE_B_START, "2026-12-31"))
    res = evaluate_candidate("carry_B_holdout", "HOLDOUT: frozen model sized for Propr, opened once.",
                             carry_spec(FROZEN_PARAMS, PROPR_CPPI, universe, COSTS), ["propr_1step"],
                             window=(PHASE_B_START, "2026-12-31"), open_holdout=True)
    print(format_result(res), flush=True)


if __name__ == "__main__":
    {"A": phase_a, "B": phase_b}[sys.argv[1]]()
