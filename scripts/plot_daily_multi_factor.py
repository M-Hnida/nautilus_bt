#!/usr/bin/env python3
"""
Generate Performance and Signal Diagnostics Plot for DMFD Strategy
===================================================================
Saves a 4-panel plot:
1. Cumulative Equity (Strategy vs. BTC, ETH, SOL buy-and-hold)
2. Underwater Drawdown Curve
3. Daily Asset Allocation (BTC, ETH, SOL, Cash)
4. 3-Day Perpetual Funding Rates & Regime Filter
"""

from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.paths import get_data_path
from vectorflow.strategies.daily_multi_factor import create_portfolio

DEFAULT_SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "LINKUSDT",
    "BNBUSDT",
    "ADAUSDT",
    "APTUSDT",
]
OUTPUT_PATH = Path("plots/daily_multi_factor_performance.png")
ARTIFACT_PATH = Path(r"C:\Users\got\.gemini\antigravity\brain\b20bfb11-15a3-4654-87c8-f1c14b17b588\daily_multi_factor_performance.png")


def load_dataset(symbol: str) -> pd.DataFrame:
    file_path = get_data_path(f"{symbol}_1h_futures_with_funding.csv")
    dataframe = pd.read_csv(file_path, index_col=0, parse_dates=True)
    if not isinstance(dataframe.index, pd.DatetimeIndex):
        dataframe.index = pd.to_datetime(dataframe.index, utc=True)
    elif dataframe.index.tz is None:
        dataframe.index = dataframe.index.tz_localize("UTC")
    return dataframe


def main() -> None:
    config = load_strategy_config("daily_multi_factor")
    params = config.get("parameters", {})
    symbols = params.get("universe", DEFAULT_SYMBOLS)

    data_dict = {s: load_dataset(s) for s in symbols}

    # Generate strategy portfolio
    portfolio = create_portfolio(data_dict, params)

    # Extract daily series for plotting
    daily_closes = pd.DataFrame({s: df["close"].resample("1D").last() for s, df in data_dict.items()}).dropna()
    daily_fundings = pd.DataFrame({s: df["funding"].resample("1D").sum() for s, df in data_dict.items()}).reindex(daily_closes.index).fillna(0.0)

    equity_curve = portfolio.value()
    drawdown_curve = portfolio.drawdown() * 100.0
    asset_values = portfolio.asset_value(group_by=False)
    cash_values = portfolio.cash()
    total_values = equity_curve.replace(0, np.nan)

    # Calculate weight percentages
    weights_df = asset_values.div(total_values, axis=0) * 100.0
    weights_df["CASH"] = (cash_values / total_values) * 100.0

    # Normalized benchmark equities
    init_cash = float(params.get("initial_cash", 10000.0))
    btc_bench = (daily_closes["BTCUSDT"] / daily_closes["BTCUSDT"].iloc[0]) * init_cash
    eth_bench = (daily_closes["ETHUSDT"] / daily_closes["ETHUSDT"].iloc[0]) * init_cash
    sol_bench = (daily_closes["SOLUSDT"] / daily_closes["SOLUSDT"].iloc[0]) * init_cash

    # BTC Drawdown
    btc_peak = daily_closes["BTCUSDT"].cummax()
    btc_dd = ((daily_closes["BTCUSDT"] - btc_peak) / btc_peak) * 100.0

    # Set styling
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")
    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True, gridspec_kw={"height_ratios": [3, 1.5, 2, 1.5]})
    fig.suptitle(f"Daily Multi-Factor Strategy (DMFD) — 10-Asset Universe & Alpha-Weighted Risk Parity\nBacktest 2023 - 2026 (Fees: 0.02% maker + 0.01% slippage)", fontsize=15, fontweight="bold", y=0.99)

    # 1. Equity Curve
    ax1 = axes[0]
    ax1.plot(equity_curve.index, equity_curve.values, label=f"DMFD 10-Asset Risk Parity (+{portfolio.total_return():.1%}, Sharpe: {portfolio.sharpe_ratio():.2f})", color="#00C853", linewidth=2.5)
    ax1.plot(btc_bench.index, btc_bench.values, label=f"BTC Buy & Hold (+{(btc_bench.iloc[-1]/init_cash - 1):.1%})", color="#F7931A", linestyle="--", alpha=0.7)
    ax1.plot(eth_bench.index, eth_bench.values, label=f"ETH Buy & Hold (+{(eth_bench.iloc[-1]/init_cash - 1):.1%})", color="#627EEA", linestyle=":", alpha=0.7)
    ax1.plot(sol_bench.index, sol_bench.values, label=f"SOL Buy & Hold (+{(sol_bench.iloc[-1]/init_cash - 1):.1%})", color="#9945FF", linestyle="-.", alpha=0.7)
    ax1.set_ylabel("Portfolio Value ($USD)", fontsize=11, fontweight="bold")
    ax1.set_yscale("log")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")
    ax1.grid(True, which="both", alpha=0.3)

    # 2. Drawdowns
    ax2 = axes[1]
    ax2.fill_between(drawdown_curve.index, drawdown_curve.values, 0, color="#FF5252", alpha=0.4, label=f"Portfolio Drawdown (Max: {portfolio.max_drawdown():.1%})")
    ax2.plot(btc_dd.index, btc_dd.values, color="#F7931A", linestyle="--", linewidth=1.2, label=f"BTC Drawdown (Max: {btc_dd.min():.1f}%)", alpha=0.8)
    ax2.set_ylabel("Drawdown (%)", fontsize=11, fontweight="bold")
    ax2.set_ylim(-60, 2)
    ax2.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="none")

    # 3. Dynamic Allocation Stack
    ax3 = axes[2]
    # Sum invested assets and cash
    invested_pct = 100.0 - weights_df["CASH"]
    ax3.fill_between(weights_df.index, 0, invested_pct, color="#1976D2", alpha=0.7, label="Active Crypto Allocation (Top Leaders Risk Parity)")
    ax3.fill_between(weights_df.index, invested_pct, 100.0, color="#B0BEC5", alpha=0.7, label="Defensive CASH (Bearish / Uncertainty)")
    ax3.set_ylabel("Allocation (%)", fontsize=11, fontweight="bold")
    ax3.set_ylim(0, 100)
    ax3.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")


    # 4. Perpetual Funding Rate
    ax4 = axes[3]
    funding_smoothed = daily_fundings.rolling(3).mean() * 100.0
    ax4.plot(funding_smoothed.index, funding_smoothed["BTCUSDT"], label="BTC 3d Funding %", color="#F7931A", linewidth=1.0)
    ax4.plot(funding_smoothed.index, funding_smoothed["SOLUSDT"], label="SOL 3d Funding %", color="#9945FF", linewidth=1.0)
    ax4.axhline(0, color="black", linestyle="--", alpha=0.5, linewidth=0.8)
    ax4.set_ylabel("Funding Rate (%/day)", fontsize=11, fontweight="bold")
    ax4.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none")

    # Formatting date axis
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()

    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    print(f"Plot saved to: {OUTPUT_PATH}")

    # Copy to artifact directory if directory exists or configured
    if ARTIFACT_PATH.parent.exists():
        shutil.copy2(OUTPUT_PATH, ARTIFACT_PATH)
        print(f"Plot copied to artifact path: {ARTIFACT_PATH}")



if __name__ == "__main__":
    main()
