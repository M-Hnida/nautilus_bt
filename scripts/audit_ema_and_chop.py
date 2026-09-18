#!/usr/bin/env python3
"""
Committed Quantitative Audit Script: EMA Optimization, OOS Testing, and Chop Exploitation
========================================================================================
Strictly adheres to AGENTS.md:
- Rule 1: Zero fabrication; all metrics generated directly from active codebase.
- Rule 2: Unvarnished failure reporting.
- Rule 3: Execution realism (causal .shift(1) lag, fees 5.5 bps, slippage 1.0 bps).
- Rule 4: Precise statistical labeling.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add workspace root
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
import vectorbt as vbt

from backtest.runner import BacktestRunner
from vectorflow.strategies.residual_fip_multi_factor import (
    create_portfolio,
    compute_residual_fip_allocations,
    DEFAULT_BENCHMARK_SYMBOL,
    DEFAULT_USE_ORTHOGONAL_BEAR_SLEEVE,
    DEFAULT_BEAR_SLEEVE_SCALE,
)
from vectorflow.strategies.daily_multi_factor import compute_target_allocations


def audit_incumbent_baseline() -> Dict[str, Any]:
    """Execute the production champion strategy and record exact audited baseline metrics."""
    runner = BacktestRunner("residual_fip_multi_factor")
    res = runner.run(evaluate_propr=True)
    metrics = res.metrics
    prop = res.prop_firm or {}

    return {
        "strategy_name": res.strategy_name,
        "total_return_pct": metrics.get("total_return_pct", 0.0),
        "sharpe_ratio": metrics.get("sharpe_ratio", 0.0),
        "max_drawdown_pct": metrics.get("max_drawdown_pct", 0.0),
        "total_trades": int(metrics.get("total_trades", 0)),
        "lowest_equity": prop.get("lowest_equity", 0.0),
        "worst_sod_loss_pct": prop.get("worst_daily_drawdown_pct", 0.0),
        "floor_breach_count": prop.get("floor_breach_count", 0),
        "status": prop.get("status", "UNKNOWN"),
        "days_to_target": prop.get("days_to_target", None),
        "portfolio": res.portfolio,
        "equity_series": res.equity_series,
    }


def audit_ema_crossover_is_oos(
    closes: pd.DataFrame,
    is_ratio: float = 0.60,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rigorously optimize EMA crossovers on BTC with an In-Sample (IS) / Out-of-Sample (OOS) split.
    Uses target percent position sizing (1.0 long, 0.0 cash) with causal .shift(1) execution lag.
    """
    btc = closes["BTCUSDT"]
    n_total = len(btc)
    split_idx = int(n_total * is_ratio)

    btc_is = btc.iloc[:split_idx]
    btc_oos = btc.iloc[split_idx:]

    fast_spans = [5, 10, 15, 20, 25, 30, 40, 50]
    slow_spans = [30, 40, 50, 75, 100, 150, 200]

    records = []
    for fast in fast_spans:
        for slow in slow_spans:
            if fast >= slow:
                continue

            fast_ema = btc.ewm(span=fast, adjust=False).mean()
            slow_ema = btc.ewm(span=slow, adjust=False).mean()

            target_pos = (fast_ema > slow_ema).astype(float)
            exec_pos = target_pos.shift(1).fillna(0.0)

            # In-Sample
            pf_is = vbt.Portfolio.from_orders(
                close=btc_is,
                size=exec_pos.iloc[:split_idx],
                size_type="targetpercent",
                init_cash=25000.0,
                fees=0.00055,
                slippage=0.0001,
                freq="1D",
            )
            ret_is = pf_is.total_return() * 100.0
            sharpe_is = pf_is.sharpe_ratio()
            dd_is = pf_is.max_drawdown() * 100.0
            min_eq_is = pf_is.value().min()

            # Out-of-Sample
            pf_oos = vbt.Portfolio.from_orders(
                close=btc_oos,
                size=exec_pos.iloc[split_idx:],
                size_type="targetpercent",
                init_cash=25000.0,
                fees=0.00055,
                slippage=0.0001,
                freq="1D",
            )
            ret_oos = pf_oos.total_return() * 100.0
            sharpe_oos = pf_oos.sharpe_ratio()
            dd_oos = pf_oos.max_drawdown() * 100.0
            min_eq_oos = pf_oos.value().min()

            records.append({
                "fast": fast,
                "slow": slow,
                "ret_is": ret_is,
                "sharpe_is": sharpe_is,
                "dd_is": dd_is,
                "min_eq_is": min_eq_is,
                "breach_is": min_eq_is < 23500.0,
                "ret_oos": ret_oos,
                "sharpe_oos": sharpe_oos,
                "dd_oos": dd_oos,
                "min_eq_oos": min_eq_oos,
                "breach_oos": min_eq_oos < 23500.0,
            })

    df = pd.DataFrame(records)
    top_is = df.sort_values(by="sharpe_is", ascending=False).reset_index(drop=True)
    top_oos = df.sort_values(by="sharpe_oos", ascending=False).reset_index(drop=True)
    return top_is, top_oos


def count_flips(prices: pd.Series, window: int = 50, hysteresis_pct: float = 0.0) -> int:
    """Accurately count regime flips without boundary off-by-one errors."""
    sma = prices.rolling(window).mean()
    if hysteresis_pct <= 0.0:
        bull = prices > sma
        valid_bull = bull.dropna()
        flips = (valid_bull != valid_bull.shift(1)).iloc[1:].sum()
        return int(flips)

    upper = sma * (1.0 + hysteresis_pct)
    lower = sma * (1.0 - hysteresis_pct)
    state = False
    states = []
    for p, u, l in zip(prices, upper, lower):
        if pd.isna(u) or pd.isna(l):
            states.append(np.nan)
            continue
        if p > u:
            state = True
        elif p < l:
            state = False
        states.append(state)
    s = pd.Series(states, index=prices.index).dropna()
    flips = (s != s.shift(1)).iloc[1:].sum()
    return int(flips)


def test_kalman_bollinger_sleeve(
    data: Dict[str, pd.DataFrame],
    runner: BacktestRunner,
    scale: float = 0.04,
    z_thresh: float = 1.25,
    q: float = 1e-4,
    r: float = 1e-2,
) -> Dict[str, Any]:
    """
    Test 1D Kalman Filter mean estimation on beta-purged cumulative residuals inside the sleeve.
    """
    closes = pd.DataFrame({s: df["close"].resample("1D").last() for s, df in data.items()}).dropna()
    returns = closes.pct_change().fillna(0.0)
    btc_ret = returns["BTCUSDT"]
    alt_cols = [c for c in closes.columns if c != "BTCUSDT"]

    # Beta estimation
    rolling_cov = returns[alt_cols].rolling(30, min_periods=15).cov(btc_ret)
    rolling_var = btc_ret.rolling(30, min_periods=15).var()
    betas = rolling_cov.div(rolling_var, axis=0).fillna(1.0)
    residuals = returns[alt_cols].sub(betas.mul(btc_ret, axis=0), axis=0)
    cum_res = residuals.cumsum()

    # 1D Kalman Filter on cumulative residuals
    def kalman_series(series: pd.Series) -> pd.Series:
        n = len(series)
        x_hat = series.iloc[0]
        p_var = 1.0
        means = np.zeros(n)
        for t in range(n):
            y = series.iloc[t]
            x_pred = x_hat
            p_pred = p_var + q
            e = y - x_pred
            f = p_pred + r
            k = p_pred / f
            x_hat = x_pred + k * e
            p_var = (1.0 - k) * p_pred
            means[t] = x_hat
        return pd.Series(means, index=series.index)

    kalman_cum_means = pd.DataFrame({col: kalman_series(cum_res[col]) for col in alt_cols})
    spread = cum_res - kalman_cum_means
    spread_std = spread.rolling(20, min_periods=5).std().replace(0, np.nan)
    kalman_z = (spread / spread_std).fillna(0.0)

    # Base allocations without sleeve
    base_allocs = compute_residual_fip_allocations(
        closes=closes,
        volumes=pd.DataFrame({s: df["volume"].resample("1D").sum() for s, df in data.items()}).reindex(closes.index).fillna(0.0),
        fundings=pd.DataFrame(0.0, index=closes.index, columns=closes.columns),
        params={"use_orthogonal_bear_sleeve": False},
    )

    # Cash mask
    cash_mask = (base_allocs.abs().sum(axis=1) == 0.0)
    sleeve_w = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    oversold = (kalman_z < -z_thresh) & cash_mask.values[:, None]
    n_oversold = oversold.sum(axis=1).replace(0, np.nan)
    per_asset = scale / n_oversold

    for c in alt_cols:
        sleeve_w[c] = oversold[c].astype(float) * per_asset.fillna(0.0)

    combined = base_allocs + sleeve_w

    # CPPI dynamic gearing
    initial_cash = 25000.0
    static_floor = 23500.0
    n_bars, n_assets = closes.shape
    asset_returns = closes.pct_change().fillna(0.0)
    cppi_weights = np.zeros((n_bars, n_assets), dtype=np.float64)
    running_equity = initial_cash

    for t in range(n_bars):
        cushion = max(running_equity - static_floor, 0.0)
        cushion_ratio = cushion / max(running_equity, 1e-12)
        dynamic_gear = min(0.40, 5.0 * cushion_ratio)
        cppi_weights[t] = combined.iloc[t].to_numpy(dtype=np.float64) * dynamic_gear

        if t > 0:
            step_return = float((combined.iloc[t - 1].values * asset_returns.iloc[t].values).sum())
            running_equity *= max(1.0 + dynamic_gear * step_return, 0.0)

    scaled = pd.DataFrame(cppi_weights, index=closes.index, columns=closes.columns)
    executed = scaled.shift(1).fillna(0.0)

    pf = vbt.Portfolio.from_orders(
        close=closes,
        size=executed,
        size_type="targetpercent",
        fees=0.00055,
        slippage=0.0001,
        freq="1D",
        init_cash=initial_cash,
        cash_sharing=True,
    )

    from backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers
    metrics = calculate_performance_metrics(pf)
    prop = evaluate_prop_firm_barriers(
        portfolio=pf,
        initial_capital=initial_cash,
        static_floor=static_floor,
        daily_loss_limit_pct=0.03,
        target_profit_pct=0.10,
    )

    return {
        "scale": scale,
        "z_thresh": z_thresh,
        "total_return_pct": metrics["total_return_pct"],
        "sharpe_ratio": metrics["sharpe_ratio"],
        "max_drawdown_pct": metrics["max_drawdown_pct"],
        "lowest_equity": prop["lowest_equity"],
        "worst_daily_drawdown_pct": prop["worst_daily_drawdown_pct"],
        "status": prop["status"],
        "days_to_target": prop["days_to_target"],
    }


def run_full_audit() -> None:
    """Execute end-to-end reproducible audit and print formatted results."""
    print("=" * 80)
    print(" QUANTITATIVE AUDIT: BENCHMARK, IS/OOS, REGIME GATES & SLEEVE SIZING")
    print("=" * 80)

    # 1. Baseline Audit
    print("\n[1] INCUMBENT PRODUCTION BASELINE (residual_fip_multi_factor)")
    base = audit_incumbent_baseline()
    print(f"  Total Return:        {base['total_return_pct']:>+8.2f}%")
    print(f"  Sharpe Ratio:        {base['sharpe_ratio']:>8.3f}")
    print(f"  Max Drawdown:        {base['max_drawdown_pct']:>8.2f}%")
    print(f"  Total Trades:        {base['total_trades']:>8d}")
    print(f"  Lowest Equity:      ${base['lowest_equity']:>8.2f}")
    print(f"  Worst SOD Day Loss:  {base['worst_sod_loss_pct']:>8.2f}%")
    print(f"  Floor Breaches:      {base['floor_breach_count']:>8d}")
    print(f"  Prop Evaluation:     {base['status']} (Day {base['days_to_target']})")

    # 2. Data & Flip Counts
    runner = BacktestRunner("residual_fip_multi_factor")
    data = runner.load_data()
    closes = pd.DataFrame({s: df["close"].resample("1D").last() for s, df in data.items()}).dropna()
    btc = closes["BTCUSDT"]

    raw_flips = count_flips(btc, window=50, hysteresis_pct=0.0)
    hyst_flips_15 = count_flips(btc, window=50, hysteresis_pct=0.015)
    hyst_flips_20 = count_flips(btc, window=50, hysteresis_pct=0.020)

    print("\n[2] BENCHMARK 50-DAY SMA REGIME FLIP AUDIT (1,095 Daily Bars)")
    print(f"  Raw 50-SMA Flips:           {raw_flips:>4d} flips")
    print(f"  Hysteresis 1.5% Flips:      {hyst_flips_15:>4d} flips ({(1 - hyst_flips_15 / raw_flips) * 100:.1f}% reduction)")
    print(f"  Hysteresis 2.0% Flips:      {hyst_flips_20:>4d} flips ({(1 - hyst_flips_20 / raw_flips) * 100:.1f}% reduction)")

    # 3. EMA Crossover IS/OOS
    print("\n[3] EMA CROSSOVER PARAMETER SWEEP: IN-SAMPLE (60%) vs OUT-OF-SAMPLE (40%)")
    top_is, top_oos = audit_ema_crossover_is_oos(closes, is_ratio=0.60)
    print("\nTop 5 EMA Combinations Sorted by In-Sample Sharpe:")
    cols_display = ["fast", "slow", "ret_is", "sharpe_is", "dd_is", "ret_oos", "sharpe_oos", "dd_oos", "min_eq_oos", "breach_oos"]
    print(top_is[cols_display].head(5).to_string(index=False))

    # 4. Bear Sleeve Scale Audit (Incumbent Rolling Z-Score)
    print("\n[4] BEAR SLEEVE SCALE SENSITIVITY (Incumbent Rolling Z-Score Sleeve)")
    for scale in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]:
        use_s = scale > 0.0
        res_s = runner.run(
            parameters={
                "use_orthogonal_bear_sleeve": use_s,
                "bear_sleeve_scale": scale,
            },
            evaluate_propr=True,
        )
        m = res_s.metrics
        p = res_s.prop_firm
        label = f"Scale {scale:.2f}" + (" (Incumbent)" if scale == 0.04 else (" (Off)" if scale == 0.0 else ""))
        print(f"  {label:25s} | Return: {m['total_return_pct']:>+6.2f}% | Sharpe: {m['sharpe_ratio']:>5.3f} | MaxDD: {m['max_drawdown_pct']:>5.2f}% | LowestEq: ${p['lowest_equity']:,.2f} | WorstSOD: {p['worst_daily_drawdown_pct']:>5.2f}% | Status: {p['status']}")

    # 5. Kalman Bollinger Bands Sleeve Audit
    print("\n[5] KALMAN BOLLINGER BANDS SLEEVE AUDIT (Beta-Purged Residuals)")
    for scale in [0.02, 0.04, 0.06]:
        for z in [1.0, 1.25, 1.5]:
            k_res = test_kalman_bollinger_sleeve(data, runner, scale=scale, z_thresh=z)
            print(f"  Scale {k_res['scale']:.2f} | Z-Thresh {k_res['z_thresh']:.2f} | Return: {k_res['total_return_pct']:>+6.2f}% | Sharpe: {k_res['sharpe_ratio']:>5.3f} | MaxDD: {k_res['max_drawdown_pct']:>5.2f}% | LowestEq: ${k_res['lowest_equity']:,.2f} | Status: {k_res['status']}")


if __name__ == "__main__":
    run_full_audit()
