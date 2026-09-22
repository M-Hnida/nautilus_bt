#!/usr/bin/env python3
"""
Multi-Asset Macro Futures / CFD Multi-Factor Strategy
=====================================================
Applies the verified academic multi-factor architecture (Blitz & Hanauer 2024,
Da Gurun & Warachka 2014, Colin Bennett 2014) across liquid Global Macro assets:
- Equities/Indices: SPY, QQQ, IWM
- Commodities: GLD (Gold), SLV (Silver), USO (Oil)
- Currencies/Bonds: UUP (US Dollar), TLT (20y Treasuries)
- Macro Benchmark: SPY
- Frequency: Daily
"""

import sys
from pathlib import Path


def main() -> int:
    global asset_returns, base_score, closes, composite, corr_scale, cppi_weights, executed, fip_penalty, initial_cash, inv_vol, m, ma30, macro_cols, mom, p, pf, ranks, raw, raw_weights, res_rank, res_z, ret_fast, ret_slow, returns, running_equity, scaled, selected, spy_bull, spy_ma50, static_floor, symbols, target_allocs, trend, vol, volume_vol, volumes, z_mom, z_trend, z_vol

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

    symbols = ['SPY', 'QQQ', 'IWM', 'GLD', 'SLV', 'USO', 'UUP', 'TLT']
    raw = yf.download(symbols, period='3y', interval='1d', progress=False)

    closes = raw['Close'].dropna()
    volumes = raw['Volume'].reindex(closes.index).fillna(0.0)

    print(f"Loaded {len(closes)} daily bars from {closes.index[0].strftime('%Y-%m-%d')} to {closes.index[-1].strftime('%Y-%m-%d')}")

    # 1. Multi-factor signals
    ret_fast = closes.pct_change(5)
    ret_slow = closes.pct_change(15)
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
    macro_cols = [c for c in closes.columns if c != 'SPY']
    composite = composite[macro_cols]

    # 2. Daily Top-3 Selection & Inverse Volatility Risk Parity
    vol = returns[macro_cols].rolling(20).std() * np.sqrt(252)
    inv_vol = 1.0 / vol.replace(0, np.nan)

    ranks = composite.rank(axis=1, ascending=False)
    selected = ranks <= 4

    raw_weights = inv_vol.where(selected, 0.0)
    target_allocs = raw_weights.div(raw_weights.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    target_allocs = target_allocs.clip(upper=0.25)
    target_allocs = target_allocs.div(target_allocs.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    # Macro SPY Trend Gate: Cash when SPY <= 50-day SMA
    spy_ma50 = closes['SPY'].rolling(50).mean()
    spy_bull = closes['SPY'] > spy_ma50
    target_allocs = target_allocs.where(spy_bull, 0.0)

    # Colin Bennett Correlation Shock Governor
    corr_scale = compute_correlation_shock_governor(returns[macro_cols], window=20, shock_threshold=0.60, min_scale=0.60)
    target_allocs = target_allocs.mul(corr_scale, axis=0)

    # CPPI Dynamic Gearing on $25,000 capital ($22,500 floor for 10% max DD FTMO limit)
    initial_cash = 25000.0
    static_floor = 22500.0  # 10% FTMO floor
    n_bars, n_assets = target_allocs.shape
    asset_returns = returns[macro_cols]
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

    scaled = pd.DataFrame(cppi_weights, index=closes.index, columns=macro_cols)
    executed = scaled.shift(1).fillna(0.0)

    pf = vbt.Portfolio.from_orders(
        close=closes[macro_cols],
        size=executed,
        size_type="targetpercent",
        fees=0.0001,
        slippage=0.0001,
        freq="1D",
        init_cash=25000.0,
        cash_sharing=True,
    )

    m = calculate_performance_metrics(pf)
    p = evaluate_prop_firm_barriers(pf, 25000.0, 22500.0, 0.05, 0.10)

    print("\n" + "=" * 80)
    print(" MULTI-ASSET MACRO RESULTS (INDICES, GOLD, OIL, BONDS vs SPY)")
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
    print(f"  Lowest Equity:             ${p['lowest_equity']:,.2f} (Floor: $22,500)")
    print(f"  Worst SOD Daily Loss:       {p['worst_daily_drawdown_pct']:>5.2f}% (Limit: -5.00%)")
    print(f"  Floor Breaches:             {p['floor_breach_count']}")
    print(f"  Target +10% Hit:            {'YES (Day ' + str(p['days_to_target']) + ')' if p['target_hit'] else 'NO'}")
    print("=" * 80)
    return 0


# Module-level handles consumed by scripts/research/test_macro_gearing.py. They are
# populated by main(); importing this module alone no longer runs the backtest.
raw = None
target_allocs = None
returns = None
macro_cols = None


if __name__ == "__main__":
    raise SystemExit(main())
