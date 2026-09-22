import sys
from pathlib import Path


def main() -> int:
    sys.path.insert(0, str(Path.cwd()))

    import numpy as np
    import pandas as pd
    import vectorbt as vbt
    from vectorflow.backtest.metrics import calculate_performance_metrics, evaluate_prop_firm_barriers
    from scripts.research import test_macro_multi_factor as macro

    # The macro panels are produced by that module's main(); build them on demand so
    # importing this script stays side-effect free.
    if macro.raw is None:
        macro.main()
    raw, target_allocs, returns, macro_cols = (
        macro.raw, macro.target_allocs, macro.returns, macro.macro_cols
    )

    for gear_cap in [0.40, 0.50, 0.60, 0.70, 0.80]:
        initial_cash = 25000.0
        static_floor = 22500.0
        n_bars, n_assets = target_allocs.shape
        asset_returns = returns[macro_cols]
        cppi_weights = np.zeros((n_bars, n_assets), dtype=np.float64)
        running_equity = initial_cash

        for t in range(n_bars):
            cushion = max(running_equity - static_floor, 0.0)
            cushion_ratio = cushion / max(running_equity, 1e-12)
            dynamic_gear = min(gear_cap, 5.0 * cushion_ratio)
            cppi_weights[t] = target_allocs.iloc[t].to_numpy(dtype=np.float64) * dynamic_gear
            if t > 0:
                step_return = float((target_allocs.iloc[t - 1].values * asset_returns.iloc[t].values).sum())
                running_equity *= max(1.0 + dynamic_gear * step_return, 0.0)

        scaled = pd.DataFrame(cppi_weights, index=target_allocs.index, columns=macro_cols)
        executed = scaled.shift(1).fillna(0.0)
        pf = vbt.Portfolio.from_orders(
            close=raw['Close'].dropna()[macro_cols],
            size=executed,
            size_type='targetpercent',
            fees=0.0001,
            slippage=0.0001,
            freq='1D',
            init_cash=25000.0,
            cash_sharing=True,
        )
        m = calculate_performance_metrics(pf)
        p = evaluate_prop_firm_barriers(pf, 25000.0, 22500.0, 0.05, 0.10)
        print(f"Gear {gear_cap:.2f} | Return: {m['total_return_pct']:>+6.2f}% | Sharpe: {m['sharpe_ratio']:>5.3f} | MaxDD: {m['max_drawdown_pct']:>5.2f}% | WorstSOD: {p['worst_daily_drawdown_pct']:>5.2f}% | DaysToTarget: {p['days_to_target']} | Status: {p['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
