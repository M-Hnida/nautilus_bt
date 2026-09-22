#!/usr/bin/env python3
"""
Cross-Universe Generalization Test: US Equities (S&P 500 / Nasdaq Megacaps)
==========================================================================
Tests the Residual Multi-Factor Strategy on US Equities:
- Benchmark: SPY (S&P 500 ETF)
- Universe: 9 Liquid Equities (AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, AMD, QCOM)
- Academic Origin: Blitz & Hanauer (2024), Da Gurun & Warachka (2014)
"""

import sys
from pathlib import Path


def main() -> int:
    global alt_cols, asset_returns, base_score, closes, composite, corr_scale, cppi_weights, executed, fip_penalty, initial_cash, inv_vol, m, ma30, mom, p, pf, ranks, raw, raw_weights, res_rank, res_z, ret_fast, ret_slow, returns, running_equity, scaled, selected, spy_bull, spy_ma50, static_floor, symbols, target_allocs, trend, vol, volume_vol, volumes, z_mom, z_trend, z_vol

    sys.path.insert(0, str(Path.cwd()))

    import numpy as np
    import pandas as pd
    import yfinance as yf
    import vectorbt as vbt

    from vectorflow.strategies.residual_fip_multi_factor import (
        compute_residual_momentum_rank,
        compute_frog_in_the_pan_penalty,
        compute_correlation_shock_governor,
    )
    from vectorflow.core.indicators import cross_sectional_zscore
    from vectorflow.backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers

    symbols = ['SPY', 'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'AMD', 'QCOM']
    raw = yf.download(symbols, period='3y', interval='1d', progress=False)
    closes = raw['Close'].dropna()
    volumes = raw['Volume'].reindex(closes.index).fillna(0.0)

    print(f"Loaded {len(closes)} daily bars from {closes.index[0].strftime('%Y-%m-%d')} to {closes.index[-1].strftime('%Y-%m-%d')}")

    # 1. Base Multi-Factor Scores
    ret_fast = closes.pct_change(3)
    ret_slow = closes.pct_change(14)
    mom = 0.5 * ret_fast + 0.5 * ret_slow

    ma30 = closes.rolling(30).mean()
    trend = (closes - ma30) / ma30.replace(0, np.nan)
    volume_vol = volumes.pct_change().rolling(14).std()

    z_mom = cross_sectional_zscore(mom)
    z_trend = cross_sectional_zscore(trend)
    z_vol = cross_sectional_zscore(volume_vol)

    base_score = 0.40 * z_mom + 0.40 * z_trend - 0.20 * z_vol
    res_rank = compute_residual_momentum_rank(closes.pct_change().fillna(0.0), benchmark_symbol='SPY', lookback_window=30, momentum_window=14)
    res_z = (res_rank - 0.5) / 0.288
    returns = closes.pct_change().fillna(0.0)
    fip_penalty = compute_frog_in_the_pan_penalty(closes, returns, window=14)

    composite = 0.70 * base_score + 0.30 * res_z - fip_penalty
    composite = composite.drop(columns=['SPY'])

    # 2. Daily Top-4 Selection & Inverse Volatility Weights
    returns = closes.pct_change().fillna(0.0)
    alt_cols = [c for c in closes.columns if c != 'SPY']
    vol = returns[alt_cols].rolling(20).std() * np.sqrt(252)
    inv_vol = 1.0 / vol.replace(0, np.nan)

    ranks = composite.rank(axis=1, ascending=False)
    selected = ranks <= 4

    raw_weights = inv_vol.where(selected, 0.0)
    target_allocs = raw_weights.div(raw_weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    # SPY Macro Regime Filter: Cash when SPY <= 50-day SMA
    spy_ma50 = closes['SPY'].rolling(50).mean()
    spy_bull = closes['SPY'] > spy_ma50
    target_allocs = target_allocs.where(spy_bull, 0.0)

    # Correlation Shock Governor
    corr_scale = compute_correlation_shock_governor(returns[alt_cols], window=20, shock_threshold=0.60, min_scale=0.60)
    target_allocs = target_allocs.mul(corr_scale, axis=0)

    # CPPI Dynamic Gearing on $25,000 capital ($23,500 static floor)
    initial_cash = 25000.0
    static_floor = 23500.0
    n_bars, n_assets = target_allocs.shape
    asset_returns = returns[alt_cols]
    cppi_weights = np.zeros((n_bars, n_assets), dtype=np.float64)
    running_equity = initial_cash

    for t in range(n_bars):
        cushion = max(running_equity - static_floor, 0.0)
        cushion_ratio = cushion / max(running_equity, 1e-12)
        dynamic_gear = min(0.40, 5.0 * cushion_ratio)
        cppi_weights[t] = target_allocs.iloc[t].to_numpy(dtype=np.float64) * dynamic_gear

        if t > 0:
            step_return = float((target_allocs.iloc[t - 1].values * asset_returns.iloc[t].values).sum())
            running_equity *= max(1.0 + dynamic_gear * step_return, 0.0)

    scaled = pd.DataFrame(cppi_weights, index=closes.index, columns=alt_cols)
    # Realistic 1-bar execution lag
    executed = scaled.shift(1).fillna(0.0)

    pf = vbt.Portfolio.from_orders(
        close=closes[alt_cols],
        size=executed,
        size_type="targetpercent",
        fees=0.0001,  # 1.0 bps equity broker commission
        slippage=0.0001,
        freq="1D",
        init_cash=25000.0,
        cash_sharing=True,
    )

    m = calculate_performance_metrics(pf)
    p = evaluate_prop_firm_barriers(pf, 25000.0, 23500.0, 0.03, 0.10)

    print("\n" + "=" * 80)
    print(" CROSS-UNIVERSE RESULTS: US EQUITIES (TOP-9 MEGACAPS vs SPY)")
    print("=" * 80)
    print(f"  Total Return:              {m['total_return_pct']:>+7.2f}%")
    print(f"  Annualized Return:         {m['annualized_return_pct']:>+7.2f}%")
    print(f"  Sharpe Ratio:               {m['sharpe_ratio']:>6.3f}")
    print(f"  Sortino Ratio:              {m['sortino_ratio']:>6.3f}")
    print(f"  Max Drawdown:               {m['max_drawdown_pct']:>6.2f}%")
    print(f"  Calmar Ratio:               {m['calmar_ratio']:>6.3f}")
    print("-" * 80)
    print(f"  Challenge Status:           {p['status']}")
    print(f"  Ending Equity:             ${pf.final_value():,.2f}")
    print(f"  Lowest Equity:             ${p['lowest_equity']:,.2f} (Floor: $23,500)")
    print(f"  Worst SOD Daily Loss:       {p['worst_daily_drawdown_pct']:>5.2f}% (Limit: -3.00%)")
    print(f"  Floor Breaches:             {p['floor_breach_count']}")
    print(f"  Target +10% Hit:            {'YES (Day ' + str(p['days_to_target']) + ')' if p['target_hit'] else 'NO'}")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
