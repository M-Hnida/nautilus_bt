#!/usr/bin/env python3
"""
Unified Validation Analysis Runner
==================================
One entry point that backtests a strategy on either engine and pushes the result
through the shared validation suite:

    python -m scripts.run_validation_analysis --strategy residual_fip_multi_factor --engine both

(Module execution is the project convention -- see backtest/__main__.py -- and the
reusable logic lives in vectorflow.validation.oos_suite so other callers can import it
without going through this CLI.)

Outputs, per engine:
  - artifacts/<strategy>_validation_<engine>.json   (OOS split + block-bootstrap MC + prop barrier)
  - plots/<strategy>_validation_<engine>.html/.png

Plus a walk-forward model-selection study over candidate factor sets:
  - artifacts/<strategy>_walkforward.json
  - plots/<strategy>_walkforward.html/.png

Engines:
  vbt      - vectorbt via backtest.runner (works for every registered strategy)
  nautilus - NautilusTrader on a vectorflow.sim run spec (--spec config/runs/<name>)

Statistical work is delegated to vectorflow.validation.oos_suite, which itself
delegates bootstrap/barrier simulation to the repo's audited quant_validator
primitives. Nothing is re-derived here.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.paths import get_artifact_path, get_plot_path
from vectorflow.validation.oos_suite import (
    WalkForwardConfig,
    daily_returns_from_equity,
    run_validation_suite,
    walk_forward_select,
)
from vectorflow.visualization.validation_plots import (
    plot_validation_suite,
    plot_walk_forward_selection,
)

# Candidate factor sets for the walk-forward study (leave-one-out on the base composite).
WALKFORWARD_CANDIDATES: Dict[str, Optional[dict]] = {
    "baseline": None,
    "drop momentum": {"disabled_factors": ("momentum",)},
    "drop trend": {"disabled_factors": ("trend",)},
    "drop funding": {"disabled_factors": ("funding",)},
    "drop volume_vol": {"disabled_factors": ("volume_vol",)},
}


def _write_json(payload: dict, name: str) -> Path:
    path = get_artifact_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path


def vectorbt_returns(strategy: str, overrides: Optional[dict] = None) -> Tuple[pd.Series, str]:
    """Daily net returns from the vectorbt path (causal lag/fees from the strategy config)."""
    from vectorflow.backtest.runner import BacktestRunner

    runner = BacktestRunner(strategy, time_range=None)
    result = runner.run(parameters=overrides or {}, evaluate_propr=True)
    return daily_returns_from_equity(result.equity_series), "vectorbt"


def nautilus_returns(spec_name: str) -> Tuple[pd.Series, str]:
    """Daily returns from the NautilusTrader event-driven engine for a run spec."""
    from hyperbot.backtest.target_weight_harness import run_nautilus
    from vectorflow.sim import load_run_spec

    spec = load_run_spec(spec_name)
    equity = run_nautilus(spec).records["equity"]
    if spec.trade_start is not None:
        equity = equity[equity.index >= spec.trade_start]
    return daily_returns_from_equity(equity), "nautilus"


def _fmt(metrics: dict) -> str:
    return (
        f"ret {metrics['total_return']:+8.2%}  sharpe {metrics['sharpe_ratio']:6.3f}  "
        f"maxDD {metrics['max_drawdown']:+7.2%}  vol {metrics['annualized_volatility']:6.2%}"
    )


def analyse_engine(strategy: str, engine: str, sims: int, horizon: int, seed: int,
                   oos_fraction: float, spec_name: Optional[str] = None) -> Optional[dict]:
    if engine == "nautilus":
        if spec_name is None:
            print("  [skip] the nautilus engine needs --spec <config/runs name>")
            return None
        returns, engine_label = nautilus_returns(spec_name)
    else:
        returns, engine_label = vectorbt_returns(strategy)

    print(f"\n=== {strategy} | engine={engine_label} | {len(returns)} daily observations ===")
    suite = run_validation_suite(
        returns, label=strategy, engine=engine_label,
        oos_fraction=oos_fraction, n_simulations=sims, horizon_days=horizon, seed=seed,
    )

    full = suite["full_sample"]
    oos = suite["oos_split"]
    mc = suite["monte_carlo"]
    barrier = mc["prop_barrier"]
    print(f"  FULL      {_fmt(full)}")
    print(f"  IS        {_fmt(oos['in_sample'])}")
    print(f"  OOS       {_fmt(oos['out_of_sample'])}")
    print(f"  Sharpe degradation ratio (OOS/IS): {oos['sharpe_degradation_ratio']:.3f}")
    print(f"  Block bootstrap: E[block]={mc['mean_block_length_days']:.2f}d, "
          f"p-value={mc['bootstrap']['empirical_p_value']:.4f}")
    print(f"  MC drawdown: median {mc['terminal_drawdown']['median']:+.2%}, "
          f"VaR95 {mc['terminal_drawdown']['var_95']:+.2%}, VaR99 {mc['terminal_drawdown']['var_99']:+.2%}")
    print(f"  Prop barrier: P(pass)={barrier['pass_probability']:.1%} "
          f"P(ruin)={barrier['ruin_probability']:.1%} "
          f"median pass {barrier['pass_timeline_days']['median']:.0f}d")

    json_path = _write_json(suite, f"{strategy}_validation_{engine_label}.json")
    plot_paths = plot_validation_suite(
        suite,
        html_path=get_plot_path(f"{strategy}_validation_{engine_label}.html"),
        png_path=get_plot_path(f"{strategy}_validation_{engine_label}.png"),
    )
    print(f"  wrote {json_path}")
    for kind, path in plot_paths.items():
        print(f"  wrote {kind}: {path}")
    return suite


def run_walkforward_study(strategy: str, train_days: int, test_days: int, seed: int) -> dict:
    print(f"\n=== {strategy} | walk-forward factor selection ===")
    from vectorflow.backtest.runner import BacktestRunner
    from vectorflow.strategies import get_strategy

    runner = BacktestRunner(strategy, time_range=None)
    data = runner.load_data()
    base_params = dict(runner.config.get("parameters", {}))
    engine = get_strategy(strategy)

    candidate_returns: Dict[str, pd.Series] = {}
    for label, override in WALKFORWARD_CANDIDATES.items():
        params = dict(base_params)
        params.update(override or {})
        portfolio = engine(data, params)
        candidate_returns[label] = daily_returns_from_equity(portfolio.value())
        print(f"  ran {label:<18} {_fmt({'total_return': float((1+candidate_returns[label]).prod()-1),
                                          'sharpe_ratio': float(candidate_returns[label].mean()/(candidate_returns[label].std()+1e-12)*np.sqrt(365)),
                                          'max_drawdown': float(((1+candidate_returns[label]).cumprod()/(1+candidate_returns[label]).cumprod().cummax()-1).min()),
                                          'annualized_volatility': float(candidate_returns[label].std()*np.sqrt(365))})}")

    cfg = WalkForwardConfig(train_days=train_days, test_days=test_days)
    wf = walk_forward_select(candidate_returns, config=cfg, baseline="baseline")

    print(f"\n  folds: {wf['config']['n_folds']}  (Rule 1.4 >= 10: {wf['rule_1_4_satisfied']})")
    print(f"  walk-forward selected : {_fmt(wf['walk_forward'])}")
    print(f"  always-baseline policy: {_fmt(wf['baseline_policy'])}")
    print(f"  dSharpe={wf['delta_sharpe']:+.3f}  dMaxDD={wf['delta_max_drawdown']:+.2%}  "
          f"folds beating baseline {wf['folds_beating_baseline']}/{wf['config']['n_folds']}")
    print(f"  VERDICT: {wf['verdict']}")
    print("  selection frequency:", wf["selection_frequency"])

    json_path = _write_json(wf, f"{strategy}_walkforward.json")
    plot_paths = plot_walk_forward_selection(
        wf,
        html_path=get_plot_path(f"{strategy}_walkforward.html"),
        png_path=get_plot_path(f"{strategy}_walkforward.png"),
    )
    print(f"  wrote {json_path}")
    for kind, path in plot_paths.items():
        print(f"  wrote {kind}: {path}")
    return wf


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", default="residual_fip_multi_factor")
    parser.add_argument("--engine", choices=["vbt", "nautilus", "both"], default="both")
    parser.add_argument("--spec", default=None, help="run spec for the nautilus engine (config/runs/<name>)")
    parser.add_argument("--sims", type=int, default=2000)
    parser.add_argument("--horizon", type=int, default=365)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oos-fraction", type=float, default=0.40)
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument("--test-days", type=int, default=60)
    parser.add_argument("--skip-walkforward", action="store_true")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)

    engines = ["vbt", "nautilus"] if args.engine == "both" else [args.engine]
    for engine in engines:
        analyse_engine(args.strategy, engine, args.sims, args.horizon, args.seed, args.oos_fraction, args.spec)

    if not args.skip_walkforward:
        run_walkforward_study(args.strategy, args.train_days, args.test_days, args.seed)

    return 0


if __name__ == "__main__":
    sys.exit(main())
