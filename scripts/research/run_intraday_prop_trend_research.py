#!/usr/bin/env python3
"""Research battery for the experimental low-R:R intraday prop strategy.

The script is intentionally a research harness, not a deployment command.  It
selects from a six-member predeclared grid on the first 70% of the chronology,
then reports the untouched 30% holdout, a true stationary bootstrap, three
walk-forward folds, a doubled-friction run, and a -15% price-level shock.

The bootstrap operates on daily close-to-close portfolio returns.  The actual
historical prop-firm audit remains hourly, so the bootstrap result is labelled
as a daily-path estimate rather than being presented as an intraday guarantee.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from vectorflow.backtest.metrics import evaluate_prop_firm_barriers
from vectorflow.core.data_loader import load_universe
from vectorflow.strategies.experimental_intraday_prop_trend import (
    IntradayPropTrendParams,
    create_portfolio,
)
from vectorflow.validation.quant_validator import (
    estimate_optimal_block_length,
    stationary_block_resample,
)


INITIAL_CASH = 25_000.0
IS_RATIO = 0.70
TARGET_RETURN = 0.10
STATIC_FLOOR = 23_500.0
DAILY_LOSS = 0.03

RESEARCH_UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
    "AAVEUSDT", "ARBUSDT", "ATOMUSDT", "BCHUSDT", "DOTUSDT",
    "FILUSDT", "INJUSDT", "LDOUSDT", "LTCUSDT", "OPUSDT",
    "RUNEUSDT", "SEIUSDT", "SUIUSDT", "TRXUSDT", "UNIUSDT", "XRPUSDT",
]


def research_grid() -> List[IntradayPropTrendParams]:
    """Small, predeclared grid; no post-hoc parameter expansion is allowed."""

    base = dict(
        rsi_window=2,
        pullback_ema=12,
        pullback_atr=0.25,
        trigger_mode="pullback",
        pullback_lookback=6,
        breakout_window=3,
        atr_window=24,
        volume_window=28,
        # The top-volume-session gate already selects one causal UTC session;
        # a second same-hour threshold would double-filter the signal.
        volume_ratio_min=0.0,
        session_mode="top_volume_session",
        session_hours=8,
        session_lookback=14,
        max_entries_per_day=1,
        allow_shorts=False,
        asset_gate_mode="residual_fip",
        asset_gate_top_n=4,
        position_pct=0.04,
        flat_hour_utc=22,
    )
    specs = [
        ("pullback_rsi5_sl3_tp075", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=5, pullback_atr=0.25, stop_atr=3.00, target_atr=0.75)),
        ("pullback_rsi10_sl3_tp075", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=10, pullback_atr=0.25, stop_atr=3.00, target_atr=0.75)),
        ("pullback_rsi5_nodistance_sl3_tp075", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=5, pullback_atr=0.00, stop_atr=3.00, target_atr=0.75)),
        ("pullback_rsi10_nodistance_sl3_tp075", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=10, pullback_atr=0.00, stop_atr=3.00, target_atr=0.75)),
        ("pullback_rsi5_sl2_tp050", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=5, pullback_atr=0.25, stop_atr=2.00, target_atr=0.50)),
        ("pullback_rsi10_sl2_tp050", dict(trend_fast=48, trend_slow=192, rsi_long_threshold=10, pullback_atr=0.25, stop_atr=2.00, target_atr=0.50)),
    ]
    return [IntradayPropTrendParams(**{**base, **values}) for _name, values in specs]


def candidate_name(params: IntradayPropTrendParams) -> str:
    return (
        f"{params.trigger_mode}_f{params.trend_fast}_s{params.trend_slow}_rsi{params.rsi_long_threshold:g}_"
        f"pb{params.pullback_atr:g}_"
        f"sl{params.stop_atr:g}_tp{params.target_atr:g}"
    )


def portfolio_series(portfolio: Any) -> pd.Series:
    value = portfolio.value()
    if isinstance(value, pd.DataFrame):
        value = value.sum(axis=1)
    return pd.Series(value, dtype=float).sort_index()


def returns_from_value(value: pd.Series) -> pd.Series:
    return value.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(abs(drawdown.min()))


def return_metrics(returns: pd.Series, periods_per_year: float = 365.25 * 24.0) -> Dict[str, float]:
    clean = pd.Series(returns, dtype=float).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    wealth = (1.0 + clean).cumprod()
    total = float(wealth.iloc[-1] - 1.0) if len(wealth) else 0.0
    years = max(len(clean) / periods_per_year, 1.0 / periods_per_year)
    cagr = float(max(wealth.iloc[-1], 1e-12) ** (1.0 / years) - 1.0) if len(wealth) else 0.0
    std = float(clean.std(ddof=1)) if len(clean) > 1 else 0.0
    sharpe = float(clean.mean() / std * np.sqrt(periods_per_year)) if std > 0.0 else 0.0
    return {
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown(clean),
        "worst_bar": float(clean.min()) if len(clean) else 0.0,
        "positive_bars": float((clean > 0.0).mean()) if len(clean) else 0.0,
    }


def split_metrics(value: pd.Series, split: int) -> Dict[str, Dict[str, float]]:
    rets = returns_from_value(value)
    return {
        "is": return_metrics(rets.iloc[:split]),
        "oos": return_metrics(rets.iloc[split:]),
    }


def daily_returns(value: pd.Series) -> pd.Series:
    return value.resample("1D").last().pct_change().dropna()


def bootstrap_barriers(
    daily: pd.Series,
    *,
    simulations: int,
    seed: int,
    horizon_days: int | None = None,
) -> Dict[str, float]:
    """Stationary bootstrap with static floor, daily loss, and target barriers."""

    clean = daily.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)
    if len(clean) < 30:
        raise ValueError(f"Need at least 30 daily observations, got {len(clean)}")
    horizon = int(horizon_days or len(clean))
    block_length = estimate_optimal_block_length(clean)
    rng = np.random.default_rng(seed)
    max_dds: List[float] = []
    pass_count = 0
    ruin_count = 0
    days_to_pass: List[int] = []
    for _ in range(simulations):
        path = stationary_block_resample(clean, horizon, block_length, rng)
        equity = 1.0
        peak = 1.0
        path_max_dd = 0.0
        passed = False
        ruined = False
        for day, ret in enumerate(path, 1):
            if ret <= -DAILY_LOSS:
                ruined = True
                break
            equity *= 1.0 + ret
            peak = max(peak, equity)
            path_max_dd = max(path_max_dd, 1.0 - equity / peak)
            if equity <= 1.0 - (1.0 - STATIC_FLOOR / INITIAL_CASH):
                ruined = True
                break
            if equity >= 1.0 + TARGET_RETURN:
                passed = True
                days_to_pass.append(day)
                break
        max_dds.append(path_max_dd)
        pass_count += int(passed and not ruined)
        ruin_count += int(ruined and not passed)
    return {
        "simulations": float(simulations),
        "block_length_days": float(block_length),
        "pass_probability": float(pass_count / simulations),
        "ruin_probability": float(ruin_count / simulations),
        "median_days_to_pass": float(np.median(days_to_pass)) if days_to_pass else float(horizon * 2),
        "max_dd_var95": float(np.percentile(max_dds, 95)),
        "max_dd_var99": float(np.percentile(max_dds, 99)),
    }


def historical_barrier_summary(portfolio: Any) -> Dict[str, Any]:
    return evaluate_prop_firm_barriers(
        portfolio,
        initial_capital=INITIAL_CASH,
        static_floor=STATIC_FLOOR,
        daily_loss_limit_pct=DAILY_LOSS,
        target_profit_pct=TARGET_RETURN,
    )


def shock_data(data: Dict[str, pd.DataFrame], shock: float = -0.15) -> Dict[str, pd.DataFrame]:
    """Apply a persistent -15% level gap at the midpoint UTC day."""

    common = next(iter(data.values())).index
    shock_day = common[len(common) // 2].normalize()
    shock_idx = common[common >= shock_day][0]
    stressed: Dict[str, pd.DataFrame] = {}
    for symbol, frame in data.items():
        copy = frame.copy()
        mask = copy.index >= shock_idx
        for column in ("open", "high", "low", "close"):
            copy.loc[mask, column] = copy.loc[mask, column] * (1.0 + shock)
        stressed[symbol] = copy
    return stressed


def select_on_is(data: Dict[str, pd.DataFrame], candidates: Sequence[IntradayPropTrendParams], split: int) -> Tuple[IntradayPropTrendParams, List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    best: Tuple[float, IntradayPropTrendParams] | None = None
    for params in candidates:
        portfolio = create_portfolio(data, params, initial_cash=INITIAL_CASH)
        value = portfolio_series(portfolio)
        metrics = split_metrics(value, split)
        score = metrics["is"]["sharpe"]
        row = {"candidate": candidate_name(params), "parameters": asdict(params), "is": metrics["is"], "oos": metrics["oos"], "is_score_sharpe": score}
        rows.append(row)
        if best is None or score > best[0]:
            best = (score, params)
    if best is None:
        raise RuntimeError("No candidate completed")
    return best[1], rows


def walk_forward(data: Dict[str, pd.DataFrame], candidates: Sequence[IntradayPropTrendParams]) -> Dict[str, Any]:
    n = len(next(iter(data.values())))
    bars_per_day = 24
    train = 365 * bars_per_day
    test = 90 * bars_per_day
    rows: List[Dict[str, Any]] = []
    for fold, start in enumerate((0, test, 2 * test), 1):
        train_end = start + train
        test_end = train_end + test
        if test_end > n:
            break
        train_data = {symbol: frame.iloc[start:train_end] for symbol, frame in data.items()}
        warmup_start = max(0, train_end - 300)
        test_data = {symbol: frame.iloc[warmup_start:test_end] for symbol, frame in data.items()}
        best, candidates_result = select_on_is(train_data, candidates, int(len(train_data[next(iter(train_data))]) * IS_RATIO))
        test_pf = create_portfolio(test_data, best, initial_cash=INITIAL_CASH)
        test_value = portfolio_series(test_pf)
        test_returns = returns_from_value(test_value)
        test_start_timestamp = next(iter(data.values())).index[train_end]
        selected_train_row = next(row for row in candidates_result if row["candidate"] == candidate_name(best))
        rows.append({
            "fold": fold,
            "train_start": str(next(iter(data.values())).index[start]),
            "test_start": str(test_start_timestamp),
            "test_end": str(next(iter(data.values())).index[test_end - 1]),
            "selected": candidate_name(best),
            "train": selected_train_row["is"],
            "test": return_metrics(test_returns.loc[test_start_timestamp:]),
            "train_candidates": [{"candidate": row["candidate"], "is_sharpe": row["is"]["sharpe"]} for row in candidates_result],
        })
    selections = [row["selected"] for row in rows]
    train_total = float(sum(row["train"]["total_return"] for row in rows))
    test_total = float(sum(row["test"]["total_return"] for row in rows))
    return {
        "folds": rows,
        "selected_candidates": selections,
        "selection_stability": float(max(selections.count(name) for name in set(selections)) / len(selections)) if selections else 0.0,
        "avg_test_sharpe": float(np.mean([row["test"]["sharpe"] for row in rows])) if rows else 0.0,
        "walk_forward_efficiency": float(test_total / train_total) if train_total != 0.0 else 0.0,
    }


def run_research(symbols: Sequence[str], simulations: int = 1000, seed: int = 42) -> Dict[str, Any]:
    data = load_universe(list(symbols))
    n = len(next(iter(data.values())))
    split = int(n * IS_RATIO)
    candidates = research_grid()
    selected, candidate_rows = select_on_is(data, candidates, split)
    selected_pf = create_portfolio(data, selected, initial_cash=INITIAL_CASH)
    selected_value = portfolio_series(selected_pf)
    selected_daily = daily_returns(selected_value)
    full_metrics = return_metrics(returns_from_value(selected_value))
    split_result = split_metrics(selected_value, split)
    prop = historical_barrier_summary(selected_pf)
    bootstrap = bootstrap_barriers(selected_daily, simulations=simulations, seed=seed)
    doubled = create_portfolio(
        data,
        selected,
        initial_cash=INITIAL_CASH,
        fee_rate=2.0 * 5.5e-4,
        slippage=2.0e-4,
    )
    friction_metrics = return_metrics(returns_from_value(portfolio_series(doubled)))
    shocked = create_portfolio(shock_data(data), selected, initial_cash=INITIAL_CASH)
    shock_prop = historical_barrier_summary(shocked)
    wf = walk_forward(data, candidates)
    return {
        "strategy_status": "EXPERIMENTAL",
        "universe": list(symbols),
        "bars": n,
        "split": {"is_ratio": IS_RATIO, "is_bars": split, "oos_bars": n - split},
        "selection_rule": "maximum IS hourly Sharpe across the six predeclared candidates",
        "selected_candidate": candidate_name(selected),
        "selected_parameters": asdict(selected),
        "candidates": candidate_rows,
        "selected_full_history": full_metrics,
        "selected_is_oos": split_result,
        "historical_prop_barriers_hourly": prop,
        "stationary_bootstrap_daily_close_to_close": bootstrap,
        "double_friction": friction_metrics,
        "minus_15pct_level_shock": shock_prop,
        "walk_forward": wf,
        "approval": {
            "oos_sharpe_ratio_over_is": float(split_result["oos"]["sharpe"] / split_result["is"]["sharpe"]) if split_result["is"]["sharpe"] > 0 else 0.0,
            "oos_ratio_threshold": 0.60,
            "bootstrap_var99_dd_threshold": 0.06,
            "status": "NOT_APPROVED_UNTIL_ALL_BATTERY_PASSES",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=list(RESEARCH_UNIVERSE))
    parser.add_argument("--simulations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_research(args.symbols, simulations=args.simulations, seed=args.seed)
    print(json.dumps(result, indent=2, default=str))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
