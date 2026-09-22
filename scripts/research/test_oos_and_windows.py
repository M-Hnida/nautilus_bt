#!/usr/bin/env python3
"""
Empirical Out-Of-Sample (OOS) Validation and Window Parameter Sweep
===================================================================
Strictly adheres to AGENTS.md:
- Rule 1: Direct code provenance.
- Rule 2: Unvarnished failure reporting.
- Rule 3: Execution realism (causal .shift(1) lag, fees, slippage).
"""

import sys
from pathlib import Path


def main() -> int:
    global closes, data, fundings, n_total, runner, split_idx, volumes

    sys.path.insert(0, str(Path.cwd()))

    import numpy as np
    import pandas as pd
    import vectorbt as vbt
    from vectorflow.backtest.runner import BacktestRunner
    from vectorflow.strategies.residual_fip_multi_factor import (
        compute_residual_fip_allocations,
    )
    from vectorflow.backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers

    runner = BacktestRunner('residual_fip_multi_factor')
    data = runner.load_data()

    closes = pd.DataFrame({s: df['close'].resample('1D').last() for s, df in data.items()}).dropna()
    volumes = pd.DataFrame({s: df['volume'].resample('1D').sum() for s, df in data.items()}).reindex(closes.index).fillna(0.0)
    fundings = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    n_total = len(closes)
    split_idx = int(n_total * 0.60)

    print(f"Total Daily Bars: {n_total}")
    print(f"In-Sample (IS: 60%):     {closes.index[0].strftime('%Y-%m-%d')} to {closes.index[split_idx-1].strftime('%Y-%m-%d')} ({split_idx} bars)")
    print(f"Out-of-Sample (OOS: 40%): {closes.index[split_idx].strftime('%Y-%m-%d')} to {closes.index[-1].strftime('%Y-%m-%d')} ({n_total - split_idx} bars)")

    def evaluate_is_oos(params_override, label):
        p = runner.config.get("parameters", {}).copy()
        p.update(params_override)

        allocs = compute_residual_fip_allocations(closes, volumes, fundings, p)

        # CPPI simulation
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
            cppi_weights[t] = allocs.iloc[t].to_numpy(dtype=np.float64) * dynamic_gear

            if t > 0:
                step_return = float((allocs.iloc[t - 1].values * asset_returns.iloc[t].values).sum())
                running_equity *= max(1.0 + dynamic_gear * step_return, 0.0)

        scaled = pd.DataFrame(cppi_weights, index=closes.index, columns=closes.columns)
        executed = scaled.shift(1).fillna(0.0)

        # IS Portfolio
        pf_is = vbt.Portfolio.from_orders(
            close=closes.iloc[:split_idx],
            size=executed.iloc[:split_idx],
            size_type="targetpercent",
            fees=0.00055,
            slippage=0.0001,
            freq="1D",
            init_cash=25000.0,
            cash_sharing=True,
        )
        m_is = calculate_performance_metrics(pf_is)
        p_is = evaluate_prop_firm_barriers(pf_is, 25000.0, 23500.0, 0.03, 0.10)

        # OOS Portfolio
        pf_oos = vbt.Portfolio.from_orders(
            close=closes.iloc[split_idx:],
            size=executed.iloc[split_idx:],
            size_type="targetpercent",
            fees=0.00055,
            slippage=0.0001,
            freq="1D",
            init_cash=25000.0,
            cash_sharing=True,
        )
        m_oos = calculate_performance_metrics(pf_oos)
        p_oos = evaluate_prop_firm_barriers(pf_oos, 25000.0, 23500.0, 0.03, 0.10)

        # Full Portfolio
        pf_full = vbt.Portfolio.from_orders(
            close=closes,
            size=executed,
            size_type="targetpercent",
            fees=0.00055,
            slippage=0.0001,
            freq="1D",
            init_cash=25000.0,
            cash_sharing=True,
        )
        m_full = calculate_performance_metrics(pf_full)
        p_full = evaluate_prop_firm_barriers(pf_full, 25000.0, 23500.0, 0.03, 0.10)

        print(f"\n[{label}]")
        print(f"  FULL: Return {m_full['total_return_pct']:>+6.2f}% | Sharpe {m_full['sharpe_ratio']:>5.3f} | MaxDD {m_full['max_drawdown_pct']:>5.2f}% | WorstSOD {p_full['worst_daily_drawdown_pct']:>5.2f}% | Status: {p_full['status']}")
        print(f"  IS:   Return {m_is['total_return_pct']:>+6.2f}% | Sharpe {m_is['sharpe_ratio']:>5.3f} | MaxDD {m_is['max_drawdown_pct']:>5.2f}% | WorstSOD {p_is['worst_daily_drawdown_pct']:>5.2f}% | Status: {p_is['status']}")
        print(f"  OOS:  Return {m_oos['total_return_pct']:>+6.2f}% | Sharpe {m_oos['sharpe_ratio']:>5.3f} | MaxDD {m_oos['max_drawdown_pct']:>5.2f}% | WorstSOD {p_oos['worst_daily_drawdown_pct']:>5.2f}% | Status: {p_oos['status']}")
        return m_full, m_is, m_oos

    print("=" * 80)
    print(" 1. PRUNING CANDIDATE: use_asset_trend_gate (TRUE vs FALSE)")
    print("=" * 80)
    evaluate_is_oos({"use_asset_trend_gate": True}, "Incumbent: use_asset_trend_gate = TRUE")
    evaluate_is_oos({"use_asset_trend_gate": False}, "Pruned:    use_asset_trend_gate = FALSE")

    print("\n" + "=" * 80)
    print(" 2. WINDOW PARAMETER EXPERIMENTATION (IS vs OOS)")
    print("=" * 80)

    # Sweep btc_regime_window
    for btc_win in [30, 40, 50, 60, 70]:
        evaluate_is_oos({"btc_regime_window": btc_win}, f"btc_regime_window = {btc_win}")

    # Sweep residual_momentum_window
    for mom_win in [7, 10, 14, 21]:
        evaluate_is_oos({"residual_momentum_window": mom_win}, f"residual_momentum_window = {mom_win}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
