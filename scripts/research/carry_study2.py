#!/usr/bin/env python3
"""Funding-carry study 2: drawdown controls. Design committed before any of these runs.

Context: study 1 (carry_study.py) FAILED on the unseen 2020-07 -> 2024-03 period (2022 negative,
Calmar 1.16 < 1.5). Attribution (carry_attribution.py): the drawdown comes from the LONG leg --
low/negative-funding coins that kept falling (LUNA, SAND, CRV, DOT, GMT in 2021-22); market beta
~0. The unseen period is therefore spent: this study develops on 2020-07 -> 2025-11 (in-sample
for everything here); the holdout from 2025-12-01 stays locked.

Candidates (each one ledger trial, Propr sizing CPPI m=5 cap 0.3, Propr costs, rolling
challenges every 14 days, pessimistic intrabar marking):
  base        frozen study-1 model
  knife       + long_trend_window=20   (no longs below their 20-day mean)
  zscore      + weighting="zscore", forecast_cap=2 (Carver continuous forecast)
  voltarget   + portfolio_vol_target=0.35, cov_window=60, max_vol_scale=2
  combined    all three
Then drop-one ablation of `combined` (3 trials).

Adoption rule (pre-registered, skill §4): a feature stays in the model only if removing it
from `combined` is ESSENTIAL -- costs > 1 SE of Sharpe or raises the challenge fail rate by
> 10pp. NEUTRAL or HARMFUL features are dropped. Whatever survives becomes the study-3 candidate
for the holdout; nothing here is a holdout result.

    python -m scripts.research.carry_study2
"""

from __future__ import annotations

from typing import Any, Dict

from scripts.research.carry_study import COSTS, FROZEN_PARAMS, PROPR_CPPI, candidates, carry_spec
from vectorflow.sim.research import ablate, evaluate_candidate, format_ablation, format_result

DEV_WINDOW = ("2020-07-01", "2025-11-30 23:00")
KNIFE: Dict[str, Any] = {"long_trend_window": 20}
ZSCORE: Dict[str, Any] = {"weighting": "zscore", "forecast_cap": 2.0}
VOLTARGET: Dict[str, Any] = {"portfolio_vol_target": 0.35, "cov_window": 60, "max_vol_scale": 2.0}
REMOVE = {  # overrides that switch each feature back off
    "falling_knife_filter": {"long_trend_window": None},
    "zscore_weighting": {"weighting": "rank"},
    "portfolio_vol_target": {"portfolio_vol_target": None},
}


def main() -> int:
    universe = candidates(DEV_WINDOW)
    combined_params = {**FROZEN_PARAMS, **KNIFE, **ZSCORE, **VOLTARGET}
    combined = None
    for label, params, why in (
        ("carry2_base", FROZEN_PARAMS, "Frozen study-1 model on the development window."),
        ("carry2_knife", {**FROZEN_PARAMS, **KNIFE}, "No longs below their 20-day mean (drawdown came from falling longs)."),
        ("carry2_zscore", {**FROZEN_PARAMS, **ZSCORE}, "Carver continuous forecast instead of top/bottom k."),
        ("carry2_voltarget", {**FROZEN_PARAMS, **VOLTARGET}, "Constant ex-ante portfolio volatility."),
        ("carry2_combined", combined_params, "All three drawdown controls."),
    ):
        res = evaluate_candidate(label, why, carry_spec(params, PROPR_CPPI, universe, COSTS), ["propr_1step"],
                                 window=DEV_WINDOW)
        print(format_result(res), flush=True)
        if label == "carry2_combined":
            combined = res
    print(format_ablation(ablate("carry2_combined", carry_spec(combined_params, PROPR_CPPI, universe, COSTS),
                                 REMOVE, rule_set="propr_1step", base=combined, window=DEV_WINDOW)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
