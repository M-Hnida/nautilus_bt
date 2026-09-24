#!/usr/bin/env python3
"""Dual-engine parity audit (AGENTS.md Rule 8) for any `vectorflow.sim` RunSpec.

Runs the research simulator and NautilusTrader on the same canonical panel and signal,
then reconciles them bar by bar: equity path, every fill, commission, funding and the
prop verdict. The VectorBT screen is reported alongside to show how far the fast idealised
path sits from the exact one.

    python -m hyperbot.validation.parity propr_prop_firm_mf [--online]
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

import numpy as np
import pandas as pd

from hyperbot.backtest.target_weight_harness import run_nautilus
from vectorflow.core.paths import PROJECT_ROOT
from vectorflow.sim import compute_signal, load_market, load_run_spec, run_simulation, run_vectorbt_screen
from vectorflow.sim.simulator import EngineResult
from vectorflow.sim.spec import RunSpec

# Engines share every decision, so the only admissible gap is floating-point / Money rounding.
EQUITY_TOLERANCE_FRACTION: float = 1e-6


def compare_engines(research: EngineResult, nautilus: EngineResult, initial_cash: float) -> Dict[str, Any]:
    equity = research.records["equity"].to_frame("research").join(
        nautilus.records["equity"].rename("nautilus"), how="outer"
    )
    missing_bars = int(equity.isna().any(axis=1).sum())
    equity_gap = float((equity["research"] - equity["nautilus"]).abs().max())

    fills = research.fills.merge(
        nautilus.fills, on=["ts", "symbol"], how="outer", suffixes=("_research", "_nautilus"), indicator=True
    )
    matched = fills["_merge"] == "both"
    both = fills.loc[matched]
    qty_gap = float((both["qty_research"] - both["qty_nautilus"]).abs().max()) if len(both) else 0.0
    price_gap = float((both["price_research"] - both["price_nautilus"]).abs().max()) if len(both) else 0.0

    prop_r = research.summary.get("prop") or {}
    prop_n = nautilus.summary.get("prop") or {}
    prop_keys = ("status", "fail_reason", "fail_ts", "pass_ts")
    prop_equal = all(prop_r.get(k) == prop_n.get(k) for k in prop_keys)

    checks = {
        "equity_path": equity_gap <= EQUITY_TOLERANCE_FRACTION * initial_cash and missing_bars == 0,
        "fills_matched": bool(matched.all()),
        "fill_quantities": qty_gap == 0.0,
        "fill_prices": price_gap == 0.0,
        "prop_verdict": prop_equal,
        "no_rejected_orders": nautilus.summary.get("orders_denied_or_rejected", 0) == 0,
    }
    return {
        "verdict": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "max_equity_gap_usd": equity_gap,
        "equity_tolerance_usd": EQUITY_TOLERANCE_FRACTION * initial_cash,
        "bars_missing_in_one_engine": missing_bars,
        "fills": {
            "research": int(len(research.fills)),
            "nautilus": int(len(nautilus.fills)),
            "unmatched": int((~matched).sum()),
            "max_qty_gap": qty_gap,
            "max_price_gap": price_gap,
        },
        "commission_gap_usd": float(research.summary["total_commission"] - nautilus.summary["total_commission"]),
        "funding_gap_usd": float(research.summary["total_funding"] - nautilus.summary["total_funding"]),
    }


def run_parity(spec: RunSpec, signal_mode: str = "precomputed") -> Dict[str, Any]:
    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    research = run_simulation(spec, market, weights)
    nautilus = run_nautilus(spec, market, weights, signal_mode=signal_mode)
    screen = run_vectorbt_screen(spec, market, weights)["summary"]
    return {
        "run": spec.name,
        "strategy": spec.strategy,
        "window": [str(market.close_time[0]), str(market.close_time[-1])],
        "trade_start": None if spec.trade_start is None else str(spec.trade_start),
        "signal_mode": signal_mode,
        "instrument_spec_sources": {s: i.spec_source for s, i in market.instruments.items()},
        "parity": compare_engines(research, nautilus, spec.initial_cash),
        "research": research.summary,
        "nautilus": nautilus.summary,
        "vectorbt_screen": screen,
        "events": [{**e, "ts": str(e["ts"])} for e in research.events],
    }


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (pd.Timestamp, np.bool_)):
        return str(value) if isinstance(value, pd.Timestamp) else bool(value)
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description="Research vs NautilusTrader parity audit for a run spec.")
    parser.add_argument("spec", help="config/runs/<name>.yaml name or a YAML path")
    parser.add_argument("--online", action="store_true", help="Nautilus recomputes the signal from its own bars")
    args = parser.parse_args()

    spec = load_run_spec(args.spec)
    report = _jsonable(run_parity(spec, "online" if args.online else "precomputed"))
    out = PROJECT_ROOT / "reports" / f"parity_{spec.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    parity = report["parity"]
    print(f"PARITY {parity['verdict']}  max equity gap ${parity['max_equity_gap_usd']:.2e}  "
          f"fills {parity['fills']['research']}/{parity['fills']['nautilus']}  "
          f"failed checks: {[k for k, ok in parity['checks'].items() if not ok] or 'none'}")
    for engine in ("research", "nautilus", "vectorbt_screen"):
        s = report[engine]
        print(f"  {engine:16s} return {s['total_return']:+.2%}  sharpe {s['sharpe']:.3f}  "
              f"maxDD(daily) {s['max_drawdown_daily']:.2%}")
    if report["research"].get("prop"):
        print(f"  prop verdict: {report['research']['prop']}")
    print(f"  report: {out}")
    return 0 if parity["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
