#!/usr/bin/env python3
"""Scorecard: every registered strategy x every prop rule set, on the exact engine.

Per strategy: full-period metrics (CPPI-sized, no prop halting) and rolling-start challenge
outcomes (a new attempt every 7 days, each run to pass / fail / data end) under each rule set.
Strategy params come from the committed config/*.yaml; nothing is re-tuned here.

    python -m scripts.research.challenge_scorecard [--every-days 7] [--marking close]

`--marking` selects how barrier breaches are judged: `intrabar_worst` (every open position at its
adverse bar extreme simultaneously -- pessimistic) or `close` (hourly close -- optimistic, misses
intrabar touches). Running both brackets the true breach rate.

Caveats (reported, not hidden): FTMO / Funding Pips trade crypto as CFDs with their own costs
and contract sizes -- this uses Binance-perp prices, Bybit lot steps and 5.5 bp + 1 bp costs
for every rule set. Minimum-trading-day and consistency rules are not modelled.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import symbol_from_path
from vectorflow.core.paths import PROJECT_ROOT
from vectorflow.sim import RunSpec, compute_signal, load_market, run_simulation
from vectorflow.sim.challenge import evaluate_challenge_starts, summarize_challenges

TRADE_START = "2024-03-07"

RULE_SETS: Dict[str, Dict[str, Any]] = {
    "propr_1step": {"name": "propr_1step", "max_loss_pct": 0.06, "daily_loss_pct": 0.03,
                    "daily_loss_basis": "equity", "breaker_pct": 0.022, "profit_target_pct": 0.10},
    "ftmo_phase1": {"name": "ftmo_phase1", "max_loss_pct": 0.10, "daily_loss_pct": 0.05,
                    "daily_loss_basis": "balance", "daily_reset_tz": "Europe/Prague",
                    "breaker_pct": 0.04, "profit_target_pct": 0.10},
    "funding_pips_phase1": {"name": "funding_pips_phase1", "max_loss_pct": 0.10, "daily_loss_pct": 0.05,
                            "daily_loss_basis": "max", "breaker_pct": 0.04, "profit_target_pct": 0.08},
}

# (strategy, config file, CPPI multiplier, gear cap, param overrides)
STRATEGIES = [
    ("prop_firm_multi_factor", "propr_classic_1step", 5.0, 0.40, {}),
    ("residual_fip_multi_factor", "residual_fip_multi_factor", 5.5, 0.45, {}),
    ("daily_multi_factor", "daily_multi_factor", 5.0, 0.40, {}),
    # Unit book: CPPI sets the gross, so the strategy's own 0.30 gross is neutralised.
    ("adaptive_trend_reversion", "adaptive_trend_reversion", 5.0, 0.40, {"gross_exposure": 1.0}),
]


def base_spec(strategy: str, config_name: str, m: float, cap: float, overrides: Dict[str, Any]) -> RunSpec:
    cfg = load_strategy_config(config_name)
    params = {**cfg.get("parameters", {}), **overrides}
    universe = [symbol_from_path(p) for p in cfg["csv_path"]]
    return RunSpec.model_validate({
        "name": f"{strategy}_scorecard", "strategy": strategy, "params": params, "universe": universe,
        "initial_cash": 25_000, "start": TRADE_START, "warmup_days": 180,
        "sizing": {"mode": "cppi", "cushion_multiplier": m, "gear_cap": cap, "floor_pct": 0.06},
        "deadband": {"mode": "l1", "threshold": 0.02},
    })


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--every-days", type=int, default=7)
    parser.add_argument("--marking", choices=["intrabar_worst", "close"], default="intrabar_worst")
    args = parser.parse_args()

    report: Dict[str, Any] = {"trade_start": TRADE_START, "every_days": args.every_days,
                              "barrier_marking": args.marking, "strategies": {}}
    for strategy, config_name, m, cap, overrides in STRATEGIES:
        t0 = time.time()
        spec = base_spec(strategy, config_name, m, cap, overrides)
        market = load_market(spec)
        weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
        full = run_simulation(spec, market, weights).summary
        entry: Dict[str, Any] = {
            "universe_size": len(spec.universe),
            "sizing": {"cushion_multiplier": m, "gear_cap": cap},
            "full_period": {k: full[k] for k in (
                "total_return", "sharpe", "sortino", "max_drawdown_daily", "worst_day_close",
                "worst_day_intrabar", "mean_gross_exposure", "n_fills", "total_commission", "total_funding", "n_days")},
            "challenges": {},
        }
        for rule_name, rules in RULE_SETS.items():
            challenge_spec = spec.with_overrides(
                prop={**rules, "barrier_marking": args.marking}, sizing={**spec.sizing.model_dump(), "floor_pct": rules["max_loss_pct"]}
            )
            attempts = evaluate_challenge_starts(challenge_spec, market, weights, every_days=args.every_days)
            entry["challenges"][rule_name] = summarize_challenges(attempts)
        report["strategies"][strategy] = entry
        print(f"{strategy} done in {time.time() - t0:.0f}s")

    suffix = "" if args.marking == "intrabar_worst" else f"_{args.marking}"
    out = PROJECT_ROOT / "reports" / f"challenge_scorecard{suffix}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    print("\nFULL PERIOD (CPPI-sized for a 6% floor, from", TRADE_START, ")")
    print(f"{'strategy':28s} {'return':>8s} {'sharpe':>7s} {'sortino':>8s} {'maxDD':>7s} {'worstday':>9s} {'intrabar':>9s} {'gross':>6s}")
    for name, e in report["strategies"].items():
        f = e["full_period"]
        print(f"{name:28s} {f['total_return']:>+8.1%} {f['sharpe']:>7.2f} {f['sortino']:>8.2f} {f['max_drawdown_daily']:>7.1%} "
              f"{f['worst_day_close']:>+9.2%} {f['worst_day_intrabar']:>+9.2%} {f['mean_gross_exposure']:>6.2f}")
    print(f"\nROLLING CHALLENGES (new attempt every {args.every_days} days, barrier marking: {args.marking})")
    print(f"{'strategy':28s} {'rules':20s} {'n':>4s} {'pass':>6s} {'fail':>6s} {'undec':>6s} {'med d':>6s} "
          f"{'p75 d':>6s} {'fdays':>5s}  top fail days")
    for name, e in report["strategies"].items():
        for rule_name, c in e["challenges"].items():
            print(f"{name:28s} {rule_name:20s} {c['attempts']:>4d} {c['pass_rate']:>6.0%} {c['fail_rate']:>6.0%} "
                  f"{c['undecided_rate']:>6.0%} {c['median_days_to_pass']:>6.0f} {c['p75_days_to_pass']:>6.0f} "
                  f"{c['distinct_fail_days']:>5d}  {c['top_fail_days']}")
    print(f"\nreport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
