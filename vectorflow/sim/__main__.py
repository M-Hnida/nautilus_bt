"""Run a spec through the exact research engine (and optionally the VectorBT screen).

    python -m vectorflow.sim <spec> [--screen] [--set key=value ...]

`--set` overrides strategy params for quick iteration (values parsed as YAML), e.g.
`--set fast_window=10 --set allow_short=true`. For the Nautilus cross-check use
`python -m hyperbot.validation.parity <spec>`.
"""

from __future__ import annotations

import argparse

import yaml

from vectorflow.sim import compute_signal, load_market, load_run_spec, run_simulation, run_vectorbt_screen


def main() -> int:
    parser = argparse.ArgumentParser(description="Exact research backtest for a run spec.")
    parser.add_argument("spec", help="config/runs/<name>.yaml name or a YAML path")
    parser.add_argument("--screen", action="store_true", help="also run the idealised VectorBT screen")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a strategy param")
    args = parser.parse_args()

    spec = load_run_spec(args.spec)
    if args.set:
        params = dict(spec.params)
        for item in args.set:
            key, value = item.split("=", 1)
            params[key] = yaml.safe_load(value)
        spec = spec.with_overrides(params=params)

    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    result = run_simulation(spec, market, weights)
    s = result.summary
    print(f"{spec.name} [{spec.strategy}] {market.close_time[0]:%Y-%m-%d} -> {market.close_time[-1]:%Y-%m-%d} "
          f"({s['execution_label']}, delay {s['execution_delay_bars']} bar)")
    print(f"  return {s['total_return']:+.2%}  sharpe {s['sharpe']:.3f}  sortino {s['sortino']:.3f}  "
          f"maxDD daily {s['max_drawdown_daily']:.2%} / bar {s['max_drawdown_bar']:.2%}")
    print(f"  worst day close {s['worst_day_close']:.2%}  intrabar {s['worst_day_intrabar']:.2%}  "
          f"mean gross {s['mean_gross_exposure']:.2f}")
    print(f"  fills {s['n_fills']}  fees ${s['total_commission']:,.2f}  funding ${s['total_funding']:,.2f}  "
          f"breakers {s['breaker_triggers']}")
    if "prop" in s:
        print(f"  prop: {s['prop']}")
    if args.screen:
        v = run_vectorbt_screen(spec, market, weights)["summary"]
        print(f"  vectorbt screen (idealised): return {v['total_return']:+.2%}  sharpe {v['sharpe']:.3f}  "
              f"maxDD {v['max_drawdown_daily']:.2%}  not modelled: {', '.join(v['not_modelled'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
