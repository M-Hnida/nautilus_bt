#!/usr/bin/env python3
"""Research round 1 (2026-09-24): baselines, exposure, TS momentum, funding carry.

Research window only (holdout from 2025-12-01 is untouched); every candidate is appended to
reports/research_ledger.jsonl. Judged on rolling challenges (new attempt every 14 days) under
the conservative intrabar-worst marking.

    python -m scripts.research.research_round1 [group ...]
    groups: baseline exposure tsmom carry
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List, Tuple

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import symbol_from_path
from vectorflow.sim import RunSpec
from vectorflow.sim.research import evaluate_candidate, format_result, ledger_trial_count

MAJORS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT", "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT"]


def spec_from_config(strategy: str, config_name: str, m: float, cap: float) -> RunSpec:
    cfg = load_strategy_config(config_name)
    return RunSpec.model_validate({
        "name": f"{strategy}_{config_name}", "strategy": strategy, "params": cfg.get("parameters", {}),
        "universe": [symbol_from_path(p) for p in cfg["csv_path"]], "initial_cash": 25_000,
        "warmup_days": 180, "sizing": {"mode": "cppi", "cushion_multiplier": m, "gear_cap": cap, "floor_pct": 0.10},
        "deadband": {"mode": "l1", "threshold": 0.02},
    })


def spec_new(strategy: str, universe: List[str], params: Dict[str, Any], m: float, cap: float) -> RunSpec:
    return RunSpec.model_validate({
        "name": strategy, "strategy": strategy, "params": params, "universe": universe, "initial_cash": 25_000,
        "warmup_days": 180, "sizing": {"mode": "cppi", "cushion_multiplier": m, "gear_cap": cap, "floor_pct": 0.10},
        "deadband": {"mode": "l1", "threshold": 0.02},
    })


def groups() -> Dict[str, List[Tuple[str, str, RunSpec]]]:
    wide = [symbol_from_path(p) for p in load_strategy_config("residual_fip_multi_factor")["csv_path"]]
    return {
        "baseline": [
            ("baseline_prop_firm", "Reference: committed Propr config, CPPI m=5 cap=0.40.",
             spec_from_config("prop_firm_multi_factor", "propr_classic_1step", 5.0, 0.40)),
            ("baseline_residual_fip", "Reference: committed config, CPPI m=5.5 cap=0.45.",
             spec_from_config("residual_fip_multi_factor", "residual_fip_multi_factor", 5.5, 0.45)),
            ("baseline_daily_mf", "Reference: committed config, CPPI m=5 cap=0.40.",
             spec_from_config("daily_multi_factor", "daily_multi_factor", 5.0, 0.40)),
        ],
        "exposure": [
            (f"exposure_{name}_m10_cap{cap}",
             f"{name} is exposure-starved (mean gross <= 0.07 at cap 0.40); more gear passes faster without new crash failures.",
             spec_from_config(strategy, config, 10.0, cap))
            for name, strategy, config in (("prop_firm", "prop_firm_multi_factor", "propr_classic_1step"),
                                           ("daily_mf", "daily_multi_factor", "daily_multi_factor"))
            for cap in (0.8, 1.5)
        ],
        "tsmom": [
            ("tsmom_long_m5_cap1", "TSMOM (20/60/120d signs), vol-scaled, long-only; vol scaling de-risks before crash days.",
             spec_new("ts_momentum_vol", MAJORS, {}, 5.0, 1.0)),
            ("tsmom_long_m10_cap1", "Same, faster CPPI (m=10).",
             spec_new("ts_momentum_vol", MAJORS, {}, 10.0, 1.0)),
            ("tsmom_longshort_m10_cap1", "Same with shorts: trends down are traded too (bear-regime return).",
             spec_new("ts_momentum_vol", MAJORS, {"allow_short": True}, 10.0, 1.0)),
        ],
        "carry": [
            ("carry_majors_k3_m10_cap2", "Funding carry, dollar-neutral: short crowded longs (high funding), long low funding.",
             spec_new("funding_carry", MAJORS, {"n_per_side": 3}, 10.0, 2.0)),
            ("carry_wide26_k5_m10_cap2", "Same on 26 perps (more breadth for a cross-sectional signal).",
             spec_new("funding_carry", wide, {"n_per_side": 5}, 10.0, 2.0)),
        ],
    }


def round2(wide: List[str]) -> Dict[str, List[Tuple[str, str, RunSpec]]]:
    """Round 2: funding carry at challenge-sized gear, and its parameter stability."""
    sized = [
        (f"carry_wide26_k5_m5_cap{cap}", "Carry edge (round 1 Sharpe 1.77) at challenge-sized gear.",
         spec_new("funding_carry", wide, {"n_per_side": 5}, 5.0, cap))
        for cap in (0.3, 0.5)
    ]
    stability = [
        (f"carry_wide26_{tag}_m5_cap0.5", "Stability: neighbouring setting must keep the edge (not a selection).",
         spec_new("funding_carry", wide, params, 5.0, 0.5))
        for tag, params in (("k3", {"n_per_side": 3}), ("k8", {"n_per_side": 8}),
                            ("k5_fw3", {"n_per_side": 5, "funding_window": 3}),
                            ("k5_fw14", {"n_per_side": 5, "funding_window": 14}))
    ]
    return {"carry_sized": sized, "carry_stability": stability, "blend": round3(wide)}


def round3(wide: List[str]) -> List[Tuple[str, str, RunSpec]]:
    """Round 3: carry (market-neutral) + prop_firm (long-only) sleeves; daily corr -0.14 in research."""
    prop_params = load_strategy_config("propr_classic_1step")["parameters"]
    out = []
    for tag, w_prop, w_carry, cap in (("A", 1.0, 0.6, 0.5), ("B", 1.0, 1.0, 0.4)):
        components = [
            {"strategy": "prop_firm_multi_factor", "weight": w_prop, "params": prop_params, "universe": MAJORS},
            {"strategy": "funding_carry", "weight": w_carry, "params": {"n_per_side": 5}},
        ]
        out.append((f"blend_{tag}_prop{w_prop}_carry{w_carry}_m5_cap{cap}",
                    "Negatively correlated sleeves (-0.14) allow more total exposure at the same crash risk.",
                    spec_new("blend", wide, {"components": components}, 5.0, cap)))
    return out


def main() -> int:
    selected = sys.argv[1:] or ["baseline", "exposure", "tsmom", "carry"]
    wide = [symbol_from_path(p) for p in load_strategy_config("residual_fip_multi_factor")["csv_path"]]
    catalog = {**groups(), **round2(wide)}
    for group in selected:
        for label, hypothesis, spec in catalog[group]:
            result = evaluate_candidate(label, hypothesis, spec)
            print(format_result(result), flush=True)
    print(f"ledger trials: {ledger_trial_count()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
