#!/usr/bin/env python3
"""
Demonstrate Enhanced Visual Plotter:
- Individual trade threads ('fils') connecting entries to exits with differentiated palettes
- Projected Take-Profit (TP) and Stop-Loss (SL) boundary lines per trade
- Multi-indicator overlays (Supertrend band + Kalman smoothed price)
- Generates and saves an interactive Plotly HTML report
"""

from pathlib import Path
import pandas as pd
import vectorbt as vbt

from vectorflow.core.paths import get_data_path, PLOTS_DIRECTORY
from vectorflow.strategies.supertrend_kalman import (
    compute_kalman_smoother,
    compute_supertrend,
    create_portfolio,
)
from vectorflow.visualization.indicators import PlotSettings
from vectorflow.visualization.plotters import plot_portfolio_with_trades


def main() -> None:
    data_path = get_data_path("BTCUSDT_1h_futures_with_funding.csv")
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, utc=True)
    elif df.index.tz is None:
        df.index = df.index.tz_localize("UTC")

    # Filter to recent 60 days for visual clarity of individual trade threads
    sample_df = df.iloc[-24 * 60:].copy()

    # Generate Supertrend Kalman portfolio with tight grid
    portfolio = create_portfolio(sample_df, {
        "supertrend_length": 10,
        "supertrend_multiplier": 3.0,
        "atr_multiplier": 2.0,
        "max_consecutive_buys": 6,
    })

    print(f"Generated backtest with {portfolio.trades.count()} trades.")

    # Compute indicator overlays
    smoothed = compute_kalman_smoother(sample_df["close"].to_numpy())
    kalman_series = pd.Series(smoothed, index=sample_df.index)
    supertrend_band, _ = compute_supertrend(
        sample_df["high"],
        sample_df["low"],
        sample_df["close"],
        length=10,
        multiplier=3.0,
        use_kalman=True,
    )

    indicators = {
        "Kalman Filter (Smoothed Price)": kalman_series,
        "Supertrend Band": supertrend_band,
    }

    # Configure enhanced plotter settings
    settings = PlotSettings(
        show_trade_threads=True,
        differentiate_trades=True,
        show_tp_sl=True,
        default_tp_stop=0.035,  # 3.5% Take-Profit projection
        default_sl_stop=0.018,  # 1.8% Stop-Loss projection
        show_markers=True,
        show_direction=True,
        thread_line_width=2,
    )

    fig = plot_portfolio_with_trades(
        portfolio=portfolio,
        strategy_name="Supertrend Kalman Grid (BTCUSDT)",
        settings=settings,
        indicators=indicators,
    )

    output_path = PLOTS_DIRECTORY / "supertrend_kalman_trades_with_tpsl.html"
    fig.write_html(str(output_path))
    print(f"Interactive visual report saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()
