#!/usr/bin/env python3
"""
Realism Audit for the Surviving Registered Strategies
=====================================================
Answers one question per surviving strategy: **is the reported backtest number something
that could have happened in a live account?**

Measured, per strategy, on its own production config and full sample, as a clean
cost decomposition: GROSS (no fees, no funding) -> + FEES -> + FUNDING -> NET (config).

1. FEE DRAG vs FUNDING DRAG: the same run is repeated with `fee_rate=0`/`slippage=0`
   (and funding off) and with funding off only, so the two costs are separated instead
   of being reported as one opaque "friction" number.
2. TURNOVER: annualised traded notional / average equity, from the executed order ledger.
   This is the multiplier that decides how much a cost assumption matters at all.
3. LATENCY: `evaluate_execution_delay` (canonical tool) sweeps +0/+1/+2/+4/+8 bars of
   additional execution lag on top of the config's declared `execution_lag_bars`, with a
   Mertens/Lo standard error so a flat surface is not mistaken for robustness.
4. FRICTION CURVE: `evaluate_friction_sensitivity` (canonical tool) at the MEASURED
   turnover, not a guessed one, to find the breakeven cost multiplier.

What this script deliberately does NOT do: it never re-runs a strategy through a different
engine. Numbers come from the same `create_portfolio` callable the production runner uses.

Run: python scripts/research/realism_audit.py [--strategies a,b] [--time-range RANGE]
"""

# ruff: noqa: E402

from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
warnings.filterwarnings("ignore")

from vectorflow.backtest.runner import BacktestRunner
from vectorflow.strategies import STRATEGIES
from vectorflow.utils.stats import annualized_sharpe, max_drawdown
from vectorflow.validation.execution_sensitivity import (
    evaluate_execution_delay,
    evaluate_friction_sensitivity,
)

logger = logging.getLogger("RealismAudit")

ZERO_COST_OVERRIDES = {"fee_rate": 0.0, "slippage": 0.0, "use_funding": False}


def _equity(portfolio: Any) -> pd.Series:
    eq = portfolio.value()
    if isinstance(eq, pd.DataFrame):
        eq = eq.sum(axis=1)
    return eq.astype(float)


def _turnover(portfolio: Any, equity: pd.Series) -> Tuple[float, int]:
    """Annualised turnover = traded notional / mean equity / years, from the order ledger."""
    orders = portfolio.orders.records_readable
    n_orders = int(len(orders))
    if n_orders == 0:
        return 0.0, 0
    notional = float((orders["Size"].abs() * orders["Price"]).sum())
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    avg_equity = max(float(equity.mean()), 1e-9)
    return float(notional / avg_equity / years), n_orders


def _block(equity: pd.Series) -> Dict[str, Any]:
    returns = equity.pct_change().dropna()
    return {
        "total_return_pct": 100.0 * float((1.0 + returns).prod() - 1.0),
        "sharpe": annualized_sharpe(returns, 365.25, ddof=1),
        "max_drawdown_pct": 100.0 * max_drawdown(equity),
        "n_days": int(len(equity)),
        "start": str(equity.index[0].date()),
        "end": str(equity.index[-1].date()),
    }


def audit_strategy(name: str, time_range: str | None) -> Dict[str, Any]:
    runner = BacktestRunner(strategy_name=name, time_range=time_range)
    data = runner.load_data()
    params = dict(runner.config.get("parameters", {}))

    declared_lag = params.get("execution_lag_bars", "<unset -> helper default 1>")
    fee = float(params.get("fee_rate", float("nan")))
    slip = float(params.get("slippage", float("nan")))

    net_pf = runner.strategy_function(data, params)
    net_equity = _equity(net_pf)
    net = _block(net_equity)
    turnover, n_orders = _turnover(net_pf, net_equity)

    # Funding off, fees on: isolates the funding charge from the exchange friction.
    unfunded_pf = runner.strategy_function(data, dict(params, use_funding=False))
    unfunded = _block(_equity(unfunded_pf))

    # No fees, no funding: the price-only counterfactual.
    gross_pf = runner.strategy_function(data, dict(params, **ZERO_COST_OVERRIDES))
    gross = _block(_equity(gross_pf))

    # Canonical latency gate: sweeps ADDITIONAL lag on top of the declared baseline.
    latency = evaluate_execution_delay(
        portfolio_factory=runner.strategy_function, data=data, base_parameters=params
    )

    # Canonical friction curve, driven by the MEASURED turnover rather than a default.
    friction = evaluate_friction_sensitivity(
        net_equity.pct_change().dropna(),
        annual_turnover=turnover,
        base_fee_rate=fee if fee == fee else 0.00055,
        base_slippage=slip if slip == slip else 0.0001,
        returns_include_base_costs=True,
    )

    return {
        "strategy": name,
        "config": {
            "fee_rate": fee,
            "slippage": slip,
            "cost_bps_round_trip": 2.0 * (fee + slip) * 10000.0 if fee == fee else None,
            "execution_lag_bars": declared_lag,
            "n_assets": len(runner.config.get("csv_path", []) or []),
        },
        "net": net,
        "unfunded": unfunded,
        "gross": gross,
        "fee_drag_pct": gross["total_return_pct"] - unfunded["total_return_pct"],
        "funding_drag_pct": unfunded["total_return_pct"] - net["total_return_pct"],
        "total_cost_drag_pct": gross["total_return_pct"] - net["total_return_pct"],
        "funding_drag_pct_per_year": (
            (unfunded["total_return_pct"] - net["total_return_pct"]) / (net["n_days"] / 365.25)
            if net["n_days"]
            else None
        ),
        "annual_turnover_x": turnover,
        "orders_executed": n_orders,
        "latency": latency,
        "friction": friction,
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Realism audit of surviving registered strategies.")
    parser.add_argument("--strategies", type=str, default="", help="Comma-separated subset (default: all registered)")
    parser.add_argument("--time-range", type=str, default=None, help="Optional data range override, e.g. 2024-01-01:2025-01-01")
    parser.add_argument("--output", type=str, default="reports/realism_audit.json", help="JSON artifact path")
    args = parser.parse_args(argv)

    names = [s.strip() for s in args.strategies.split(",") if s.strip()] or sorted(STRATEGIES)
    logger.info(f"Realism audit over {len(names)} strategies: {names}")

    results: List[Dict[str, Any]] = []
    for name in names:
        logger.info(f"--- {name} ---")
        try:
            results.append(audit_strategy(name, args.time_range))
        except Exception as exc:  # noqa: BLE001 - a strategy that cannot run is itself a finding
            logger.error(f"{name}: audit failed ({type(exc).__name__}: {exc})")
            results.append({"strategy": name, "error": f"{type(exc).__name__}: {exc}"})

    print("\n" + "=" * 108)
    print(" REALISM AUDIT - cost decomposition: gross (no fees/funding) -> + fees -> + funding -> NET")
    print("=" * 108)
    header = (
        f"{'strategy':<28}{'gross':>9}{'fee drag':>10}{'fnd drag':>10}{'NET':>9}"
        f"{'fnd %/yr':>10}{'Sharpe':>8}{'MaxDD':>8}{'turn/y':>8}"
    )
    print(header)
    print("-" * 108)
    for r in results:
        if "error" in r:
            print(f"{r['strategy']:<28}{'ERROR':<24}{r['error'][:44]}")
            continue
        print(
            f"{r['strategy']:<28}{r['gross']['total_return_pct']:>8.1f}%"
            f"{-r['fee_drag_pct']:>9.2f}pt{-r['funding_drag_pct']:>9.2f}pt"
            f"{r['net']['total_return_pct']:>8.1f}%{r['funding_drag_pct_per_year']:>10.2f}"
            f"{r['net']['sharpe']:>8.2f}{r['net']['max_drawdown_pct']:>7.1f}%"
            f"{r['annual_turnover_x']:>8.1f}"
        )

    print("-" * 108)
    print("\n LATENCY GATE (canonical evaluate_execution_delay, additional bars on top of declared baseline)")
    print("-" * 108)
    for r in results:
        if "error" in r:
            continue
        lat = r["latency"]
        sharpe_path = " -> ".join(f"{p['sharpe_ratio']:.2f}" for p in lat["delay_sweep"])
        print(f"{r['strategy']:<28} {sharpe_path}")
        print(
            f"{'':<28} robust={lat['is_latency_robust']!s:<6} monotonic_decay={lat['is_monotonic_decay']!s:<6}"
            f" lag_honored={lat['lag_parameter_honored']!s:<6} evidence={lat['evidence_quality']}"
        )
        print(
            f"{'':<28} worst-case Sharpe {lat['worst_case_sharpe']:.2f} at +{lat['worst_case_additional_delay_bars']} bars"
            f" (decay ratio {lat['worst_case_decay_ratio']:.2f}); baseline SE {lat['baseline_sharpe_standard_error']:.2f}"
        )

    print("\n FRICTION CURVE (canonical evaluate_friction_sensitivity at measured turnover)")
    print("-" * 108)
    for r in results:
        if "error" in r:
            continue
        fr = r["friction"]
        curve = " | ".join(f"{p['multiplier']}x:{p['net_cagr']:+.1%}" for p in fr["friction_curve"])
        be = fr["breakeven_multiplier"]
        print(f"{r['strategy']:<28} {curve}")
        print(
            f"{'':<28} survives_2x={fr['survives_2x_costs']!s:<6} "
            f"breakeven={'unmeasured' if be is None else f'{be:.2f}x ({fr['breakeven_cost_bps']:.1f} bps)'}"
        )
    print("=" * 108 + "\n")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    print(f"Artifact written: {out}\n")
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sys.exit(main())
