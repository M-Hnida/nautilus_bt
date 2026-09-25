"""Validation battery CLI for a run spec, on any engine.

    python -m vectorflow.validation <run_spec>                     # exact engine
    python -m hyperbot.validation.verification <run_spec>          # NautilusTrader, same options
    python -m vectorflow.validation <run_spec> [--window research|holdout|all] [--open-holdout]
                                               [--grid key=v1,v2,...] [--trials N] [--sims 1000]

- `--window research` (default) validates up to `RESEARCH_END`; `holdout` / `all` read the
  locked holdout and require `--open-holdout` (recorded in the research ledger).
- `--grid` runs the spec once per value (exact engine) and adds walk-forward selection over the
  candidates; the spec's own params are the baseline.
- `--trials` defaults to the research ledger size (deflated Sharpe must pay for every trial).
Writes reports/validation/<spec>_<window>.json and plots/<spec>_<window>_validation.html.
`main(argv, run_engine, engine_label)` takes the engine as a parameter so hyperbot can pass
`run_nautilus` without vectorflow importing hyperbot.
"""

from __future__ import annotations

import argparse
from typing import Callable, Dict, List, Optional, Tuple

import pandas as pd
import yaml

from vectorflow.sim import RunSpec, load_market, load_run_spec, run_simulation
from vectorflow.sim.policy import daily_equity
from vectorflow.sim.simulator import EngineResult
from vectorflow.sim.research import (
    HOLDOUT_START,
    RESEARCH_END,
    RESEARCH_START,
    _append_ledger,
    ledger_trial_count,
)
from vectorflow.validation.battery import format_battery, inputs_from_run, run_battery, save_report


def window_for(name: str, spec: RunSpec) -> Tuple[str, str]:
    start = spec.start or RESEARCH_START
    if name == "research":
        return start, RESEARCH_END
    if name == "holdout":
        return HOLDOUT_START, "2100-01-01"
    return start, "2100-01-01"


def grid_candidates(spec: RunSpec, grid: List[str], market, run_engine: Callable[..., EngineResult]) -> Dict[str, pd.Series]:
    candidates = {"baseline": None}
    for item in grid:
        key, values = item.split("=", 1)
        for value in values.split(","):
            candidates[f"{key}={value}"] = {**spec.params, key: yaml.safe_load(value)}
    out: Dict[str, pd.Series] = {}
    for name, params in candidates.items():
        run = run_engine(spec if params is None else spec.with_overrides(params=params), market)
        eq = run.records["equity"]
        out[name] = daily_equity(eq[eq.index >= spec.trade_start]).pct_change().dropna()
    return out


def main(
    argv: Optional[List[str]] = None,
    run_engine: Callable[..., EngineResult] = run_simulation,
    engine_label: str = "exact engine",
) -> int:
    parser = argparse.ArgumentParser(description=f"Validation battery (AGENTS.md Rule 7) on the {engine_label}.")
    parser.add_argument("spec", help="config/runs/<name>.yaml name or a YAML path")
    parser.add_argument("--window", choices=["research", "holdout", "all"], default="research")
    parser.add_argument("--open-holdout", action="store_true", help="required for --window holdout/all")
    parser.add_argument("--grid", action="append", default=[], metavar="KEY=V1,V2", help="walk-forward candidates")
    parser.add_argument("--trials", type=int, default=None, help="deflated-Sharpe trial count (default: ledger size)")
    parser.add_argument("--sims", type=int, default=1000)
    args = parser.parse_args(argv)

    spec = load_run_spec(args.spec)
    if args.window != "research" and not args.open_holdout:
        parser.error(f"--window {args.window} reads the locked holdout (from {HOLDOUT_START}); add --open-holdout")
    start, end = window_for(args.window, spec)
    spec = spec.with_overrides(start=start, end=end)
    market = load_market(spec)
    result = run_engine(spec, market)
    inputs = inputs_from_run(spec, result, market)
    if args.grid:
        inputs["candidates"] = grid_candidates(spec, args.grid, market, run_engine)
    report = run_battery(label=f"{spec.name} [{args.window}, {engine_label}]",
                         n_trials=args.trials if args.trials is not None else ledger_trial_count(),
                         n_simulations=args.sims, **inputs)
    if args.window != "research":
        _append_ledger({"label": f"validation:{spec.name}:{args.window}:{engine_label}", "hypothesis": "validation battery",
                        "strategy": spec.strategy, "window": [start, end], "holdout_opened": True,
                        "verdict": report["verdict"], "checks": report["checks"]})
    print(format_battery(report))
    stem = f"{spec.name}_{args.window}" + ("" if run_engine is run_simulation else f"_{engine_label.split()[0].lower()}")
    paths = save_report(report, inputs["daily_returns"], stem)
    print(f"  report: {paths[0]}\n  plot:   {paths[1]}")
    return 0 if report["verdict"] == "PASS" else 1
