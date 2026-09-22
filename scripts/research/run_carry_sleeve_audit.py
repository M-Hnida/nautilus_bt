#!/usr/bin/env python3
"""
Audit of the carry family winner from scripts/run_signal_composite.py
======================================================================
The composite experiment (plots/signal_composite.json) is only believable
if the carry sleeve's funding cash flows are at TRUE scale. Iteration 1 of
the experiment credited carry P&L with daily funding summed from an hourly
column that forward-fills the RAW 8h rate onto every row
(vectorflow/core/binance_client.py::build_hourly_frame) -- an ~8x inflation
that manufactured a ~+40%/yr funding accrual and a fake composite Sharpe of
2.716. The corrected experiment divides by FUNDING_FFILL_FACTOR = 8; this
audit re-checks the corrected numbers:

1. P&L decomposition of the carry family winner: price / funding / friction.
2. Funding flow sanity: per-leg mean daily funding flows (positive = the leg
   receives); their sum must equal the funding accrual, at believable
   magnitude (~bp/day, not ~10 bp/day).
3. Stability: Sharpe by calendar year and sample half for the book, the
   sleeve, and the experiment's winning composite.
4. Friction sensitivity at 1x / 2x the cost rate.
5. Per-symbol leg attribution.

Same data, same construction, same causal .shift(1) as the experiment.

Run: python scripts/research/run_carry_sleeve_audit.py
"""
# ruff: noqa: F841

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from run_signal_composite import (  # noqa: E402
    COST_RATE,
    FLUSH_SYMBOLS,
    FUNDING_FFILL_FACTOR,
    N_LEGS,
    VOL_WINDOW,
    composite_stream,
    flush_engine_daily_returns,
    leg_weights,
    load_universe,
    rebalance,
    sleeve_returns,
)
from vectorflow.core.config_manager import load_strategy_config  # noqa: E402
from vectorflow.strategies.daily_multi_factor import extract_resampled_series  # noqa: E402
from vectorflow.validation.intraday_brackets import (  # noqa: E402
    ANNUAL_DAYS,
    build_hourly_ohlc,
    build_signal_weights,
    simulate_bracket_execution,
)

WIDTH: int = 100
TAKER_FEE: float = 0.00055
SLIPPAGE: float = 0.0001
EXPERIMENT_JSON = Path("plots/signal_composite.json")


def rule(char: str = "=") -> None:
    print(char * WIDTH)


def section(title: str) -> None:
    print()
    rule()
    print(f"  {title}")
    rule()


def sharpe(r: pd.Series) -> float:
    std = float(r.std(ddof=1))
    return float(r.mean() / (std + 1e-12) * np.sqrt(ANNUAL_DAYS))


def rebuild_stream(
    name: str,
    data: Dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    rets: pd.DataFrame,
    vol: pd.DataFrame,
    fundings: pd.DataFrame,
    book: pd.Series,
) -> pd.Series:
    """Rebuild any experiment stream by name (same construction, corrected funding)."""
    if name == "book":
        return book
    match = re.fullmatch(r"carry(\d+)(?:_r(\d+))?", name)
    if match:
        window = int(match.group(1))
        every = int(match.group(2) or 1)
        signal = fundings if window == 1 else fundings.rolling(window).mean()
        weights = rebalance(leg_weights(signal, vol, N_LEGS), every)
        stream, _ = sleeve_returns(weights, rets, fundings)
        return stream
    match = re.fullmatch(r"(rev|mom)(\d+)", name)
    if match:
        sign = 1.0 if match.group(1) == "rev" else -1.0
        weights = leg_weights(sign * closes.pct_change(int(match.group(2))), vol, N_LEGS)
        stream, _ = sleeve_returns(weights, rets, None)
        return stream
    if name.startswith("flush"):
        stream, _ = flush_engine_daily_returns(data, FLUSH_SYMBOLS, allow_short=(name == "flush_both"))
        return stream
    raise ValueError(f"unknown stream name: {name}")


def main() -> None:
    started = time.time()
    report: Dict[str, Any] = {}

    experiment = json.loads(EXPERIMENT_JSON.read_text(encoding="utf-8"))
    carry_name = experiment["family_best"]["carry"]["stream"]
    winner_names = experiment["composites"][0]["streams"]
    match = re.fullmatch(r"carry(\d+)(?:_r(\d+))?", carry_name)
    if not match:
        raise ValueError(f"unexpected carry winner name: {carry_name}")
    carry_window = int(match.group(1))
    carry_every = int(match.group(2) or 1)
    report["audited"] = {
        "carry_sleeve": carry_name,
        "carry_window": carry_window,
        "carry_rebalance_days": carry_every,
        "winner_composite": list(winner_names),
        "funding_ffill_factor": FUNDING_FFILL_FACTOR,
    }

    section("0. SETUP")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    params = load_strategy_config("prop_firm_multi_factor").get("parameters", {})
    signal_weights = build_signal_weights(data, params)
    simulation = simulate_bracket_execution(
        ohlc, symbols, hour_index, signal_weights,
        stop_loss_pct=None, trailing_take_profit_pct=None,
        fee_rate=TAKER_FEE, slippage=SLIPPAGE,
        cascade_range_threshold=None,
    )
    book = pd.Series(simulation.unit_daily_paths, index=simulation.day_index)
    closes, volumes, fundings = extract_resampled_series(data, timeframe="1D")
    fundings = fundings / FUNDING_FFILL_FACTOR  # true daily funding (see experiment docstring)
    rets = closes.pct_change()
    vol = rets.rolling(VOL_WINDOW).std()
    print(f"  days: {len(book):,}   cross-section: {closes.shape[1]} symbols")
    print(f"  audited sleeve: {carry_name} (window {carry_window}, rebalance every {carry_every} day(s))")
    print(f"  winning composite: {'+'.join(winner_names)}")

    # Rebuild the audited carry sleeve exactly as the experiment did.
    signal = fundings if carry_window == 1 else fundings.rolling(carry_window).mean()
    weights = rebalance(leg_weights(signal, vol, N_LEGS), carry_every)
    executed = weights.shift(1).fillna(0.0)

    price_pnl = (executed * rets).sum(axis=1)
    funding_pnl = -(executed * fundings).sum(axis=1)
    turnover = executed.diff().abs().sum(axis=1)
    turnover.iloc[0] = executed.iloc[0].abs().sum()
    friction = turnover * COST_RATE
    carry = price_pnl + funding_pnl - friction

    common = carry.index.intersection(book.index)
    carry = carry.loc[common]
    book = book.loc[common]
    price_pnl = price_pnl.loc[common]
    funding_pnl = funding_pnl.loc[common]
    friction = friction.loc[common]

    section(f"1. P&L DECOMPOSITION ({carry_name})")
    comp_total = float((1.0 + (price_pnl + funding_pnl - friction)).prod() - 1.0)
    comp_price = float((1.0 + price_pnl).prod() - 1.0)
    comp_funding = float((1.0 + funding_pnl).prod() - 1.0)
    comp_friction = float((1.0 - friction).prod() - 1.0)
    print(f"  3-year compounded:  total {comp_total:+.1%}")
    print(f"    price leg:        {comp_price:+.1%}   (Sharpe of price leg alone {sharpe(price_pnl):+.2f})")
    print(f"    funding accrual:  {comp_funding:+.1%}   (Sharpe of funding leg alone {sharpe(funding_pnl):+.2f})")
    print(f"    friction:         {comp_friction:+.1%}")
    print(f"    annualized funding accrual: {funding_pnl.mean() * ANNUAL_DAYS:+.2%}")
    print(f"    mean daily turnover {turnover.mean():.1%} -> friction drag {friction.mean() * ANNUAL_DAYS:+.2%}/yr")
    report["decomposition"] = {
        "compounded_total": comp_total,
        "compounded_price": comp_price,
        "compounded_funding": comp_funding,
        "compounded_friction": comp_friction,
        "sharpe_price_leg": sharpe(price_pnl),
        "sharpe_funding_leg": sharpe(funding_pnl),
        "annualized_funding_accrual": float(funding_pnl.mean() * ANNUAL_DAYS),
        "annualized_friction_drag": float(friction.mean() * ANNUAL_DAYS),
    }

    section("2. FUNDING FLOW SANITY (true scale after /8 correction)")
    long_flow = -(executed.clip(lower=0.0) * fundings).sum(axis=1).loc[common]
    short_flow = -(executed.clip(upper=0.0) * fundings).sum(axis=1).loc[common]
    print("  mean daily funding flow per leg (positive = the leg RECEIVES):")
    print(f"    long leg:  {long_flow.mean():+.4%}/day  ({long_flow.mean() * ANNUAL_DAYS:+.2%}/yr)")
    print(f"    short leg: {short_flow.mean():+.4%}/day  ({short_flow.mean() * ANNUAL_DAYS:+.2%}/yr)")
    print(f"    sum:       {(long_flow + short_flow).mean():+.4%}/day  "
          f"(must equal the accrual {funding_pnl.mean():+.4%}/day above)")
    report["funding_sanity"] = {
        "long_leg_flow_per_day": float(long_flow.mean()),
        "short_leg_flow_per_day": float(short_flow.mean()),
        "sum_per_day": float((long_flow + short_flow).mean()),
        "accrual_per_day": float(funding_pnl.mean()),
    }

    section("3. STABILITY BY PERIOD")
    streams = {n: rebuild_stream(n, data, closes, rets, vol, fundings, book) for n in winner_names}
    idx = common
    for s in streams.values():
        idx = idx.intersection(s.index)
    streams = {n: s.loc[idx] for n, s in streams.items()}
    composite = composite_stream(streams)
    book_a = book.loc[idx]
    carry_a = carry.loc[idx]

    print(f"  {'period':<12}{'book Sharpe':>13}{carry_name + ' Sharpe':>18}{'composite':>12}{'corr':>8}")
    print("  " + "-" * (WIDTH - 4))
    years = sorted(set(common.year))
    for year in years:
        mask = common.year == year
        b, c, k = book_a[book_a.index.year == year], carry_a[carry_a.index.year == year], composite[composite.index.year == year]
        print(
            f"  {year:<12}{sharpe(b):>13.2f}{sharpe(c):>18.2f}{sharpe(k):>12.2f}"
            f"{float(b.corr(c)):>8.2f}"
        )
    half = len(idx) // 2
    for label, sl in (("H1", slice(0, half)), ("H2", slice(half, None))):
        b, c, k = book_a.iloc[sl], carry_a.iloc[sl], composite.iloc[sl]
        print(
            f"  {label:<12}{sharpe(b):>13.2f}{sharpe(c):>18.2f}{sharpe(k):>12.2f}"
            f"{float(b.corr(c)):>8.2f}"
        )
    print(f"  full        {sharpe(book_a):>13.2f}{sharpe(carry_a):>18.2f}{sharpe(composite):>12.2f}"
          f"{float(book_a.corr(carry_a)):>8.2f}")
    report["stability"] = {
        "years": {int(y): {"book": sharpe(book_a[book_a.index.year == y]),
                           carry_name: sharpe(carry_a[carry_a.index.year == y])} for y in years},
        "full": {"book": sharpe(book_a), carry_name: sharpe(carry_a), "composite": sharpe(composite)},
    }

    section("4. FRICTION SENSITIVITY")
    for mult in (1.0, 2.0):
        stream = price_pnl + funding_pnl - friction * mult
        print(f"  {mult:.0f}x friction ({mult * COST_RATE:.4%}/traded notional): "
              f"{carry_name} Sharpe {sharpe(stream):+.2f}")
    report["friction_sensitivity"] = {
        f"{mult:.0f}x": sharpe(price_pnl + funding_pnl - friction * mult) for mult in (1.0, 2.0)
    }

    section("5. LEG ATTRIBUTION")
    long_days = (executed > 0.0).sum(axis=0)
    short_days = (executed < 0.0).sum(axis=0)
    price_attr = (executed * rets).sum()
    funding_attr = -(executed * fundings).sum()
    attr = pd.DataFrame({
        "days_long": long_days,
        "days_short": short_days,
        "price_pnl": price_attr,
        "funding_pnl": funding_attr,
        "total_pnl": price_attr + funding_attr,
    }).sort_values("total_pnl", ascending=False)
    print(f"  {'symbol':<10}{'long d':>8}{'short d':>9}{'price P&L':>11}{'funding P&L':>13}{'total':>9}")
    print("  " + "-" * (WIDTH - 4))
    for symbol, row in attr.iterrows():
        print(
            f"  {symbol:<10}{int(row['days_long']):>8}{int(row['days_short']):>9}"
            f"{row['price_pnl']:>11.2%}{row['funding_pnl']:>13.2%}{row['total_pnl']:>9.2%}"
        )
    report["attribution"] = {
        symbol: {k: float(v) for k, v in row.items()} for symbol, row in attr.iterrows()
    }

    section("6. ARTIFACTS")
    payload = Path("plots/carry_sleeve_audit.json")
    payload.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {payload.resolve()}")
    print()
    print(f"  total runtime {time.time() - started:.1f}s")
    rule()


if __name__ == "__main__":
    main()
