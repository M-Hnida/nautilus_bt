#!/usr/bin/env python3
"""
Generate Comprehensive All-Indicators & Features Multi-Panel Visualization
===========================================================================
Produces an institutional-grade, publication-quality 6-panel chart displaying
every single indicator, signal layer, risk governor, dynamic gear, and equity
curve from the champion production strategy:

Panel 1: Macro Regime Filter — BTC/USDT Price vs 50-day SMA & Bull/Cash Zones
Panel 2: Cross-Sectional Factor Scores — Bayesian Shrunk IC vs Residual Momentum
Panel 3: Information Discreteness (FIP) & Systemic Correlation Shock Governor
Panel 4: Production Portfolio Allocations — Sortino Downside Risk Parity Weights
Panel 5: CPPI Dynamic Sizing Gear ($g_t$) & Cushion Distance to $23,500 Static Floor
Panel 6: Propr Account Equity Curve ($25k -> $27.5k Pass) vs Barriers & Daily PnL

Saves to both:
- artifacts directory: <appDataDir>/brain/<conversation-id>/all_indicators_and_features.png
- plots/ directory: plots/all_indicators_and_features.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_residual_fip_multi_factor import (
    DEFAULT_SYMBOLS,
    PROPR_CAPITAL,
    PROPR_TARGET,
    PROPR_STATIC_BARRIER,
    PROPR_DAILY_LOSS,
    CUSHION_MULTIPLIER,
    GEAR_CAP,
    TAKER_FEE,
    SLIPPAGE,
    load_universe,
)
from vectorflow.core.config_manager import load_strategy_config
from vectorflow.strategies.residual_fip_multi_factor import (
    DEFAULT_BENCHMARK_SYMBOL,
    compute_correlation_shock_governor,
    compute_frog_in_the_pan_penalty,
    compute_residual_fip_allocations,
    compute_residual_fip_scores,
    compute_residual_momentum_rank,
)
from vectorflow.strategies.daily_multi_factor import compute_composite_scores
from vectorflow.validation.intraday_brackets import (
    build_hourly_ohlc,
    dynamic_gear_walk,
    simulate_bracket_execution,
)

ARTIFACT_DIR = Path(r"C:\Users\got\.gemini\antigravity\brain\6965bac2-f0d0-46f2-9fae-fa1d3c491748")


def generate_plot():
    print("Loading universe datasets...")
    data = load_universe()
    ohlc, symbols, hour_index = build_hourly_ohlc(data)

    closes_dict = {s: df["close"].resample("1D").last() for s, df in data.items()}
    closes = pd.DataFrame(closes_dict).dropna()
    volumes = pd.DataFrame({s: df["volume"].resample("1D").sum() for s, df in data.items()}).reindex(closes.index).fillna(0.0)
    fundings = pd.DataFrame(
        {s: df["funding"].resample("1D").sum() if "funding" in df.columns else df["fundingRate"].resample("1D").sum() for s, df in data.items()}
    ).reindex(closes.index).fillna(0.0)

    config = load_strategy_config("residual_fip_multi_factor")
    params = config.get("parameters", {})

    print("Computing features and signal layers...")
    returns = closes.pct_change().fillna(0.0)
    btc_sym = DEFAULT_BENCHMARK_SYMBOL
    btc_prices = closes[btc_sym]
    btc_sma50 = btc_prices.rolling(50).mean()
    bull_mask = btc_prices > btc_sma50

    # 1. Base IC scores
    base_scores = compute_composite_scores(
        closes=closes, volumes=volumes, fundings=fundings,
        lookback_fast=3, lookback_slow=14, trend_window=30,
        funding_window=3, volume_vol_window=14, use_dynamic_ic=True, ic_lookback_days=30,
    )

    # 2. Residual momentum rank
    resid_ranks = compute_residual_momentum_rank(returns, btc_sym, 30, 14)

    # 3. FIP information discreteness
    fip_penalty = compute_frog_in_the_pan_penalty(closes, returns, window=14)

    # 4. Correlation shock governor
    corr_governor = compute_correlation_shock_governor(returns, window=20, shock_threshold=0.60, min_scale=0.60)

    # 5. Production target allocations
    allocations = compute_residual_fip_allocations(closes, volumes, fundings, params)

    # 6. Extract executed trades from backtest runner for trade line overlays
    print("Running backtest to extract executed trade threads...")
    from backtest.runner import BacktestRunner
    bt_runner = BacktestRunner("residual_fip_multi_factor")
    bt_result = bt_runner.run()
    pf = bt_result.portfolio
    btc_col_idx = int(pf.wrapper.columns.get_loc(btc_sym)) if btc_sym in pf.wrapper.columns else 0
    trades_df = pd.DataFrame(pf.trades.records)
    btc_trades = trades_df[trades_df["col"] == btc_col_idx].reset_index(drop=True)

    # 7. Extract authentic strategy portfolio equity and dynamic gears
    print("Extracting authentic strategy portfolio equity and dynamic gears...")
    dates = closes.index
    n_days = len(dates)
    equity_series = pf.value().reindex(dates).ffill()
    target_equity = PROPR_CAPITAL * (1.0 + PROPR_TARGET)
    floor_equity = PROPR_CAPITAL * (1.0 - PROPR_STATIC_BARRIER)
    cushion_series = np.maximum(equity_series - floor_equity, 0.0)
    cushion_ratio = cushion_series / equity_series
    gears = np.minimum(CUSHION_MULTIPLIER * cushion_ratio, GEAR_CAP).to_numpy()

    # Daily returns
    daily_ret = equity_series.pct_change().fillna(0.0)

    # Drawdown series
    peak = equity_series.cummax()
    dd_series = (equity_series - peak) / peak

    print("Rendering 6-panel institutional plot...")
    plt.style.use("dark_background")
    fig, axes = plt.subplots(6, 1, figsize=(16, 22), sharex=True, gridspec_kw={"height_ratios": [1.4, 1.1, 1.0, 1.2, 1.0, 1.5]})
    fig.patch.set_facecolor("#0b0e14")

    for ax in axes:
        ax.set_facecolor("#11151c")
        ax.grid(True, linestyle="--", alpha=0.15, color="#8b949e")
        ax.tick_params(colors="#c9d1d9", labelsize=9)
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    # -------------------------------------------------------------
    # Panel 1: Macro Regime Filter (BTC vs 50 SMA) & Connected Trade Threads
    # -------------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(dates, btc_prices.iloc[:n_days], color="#f7931a", linewidth=1.8, label="BTC/USDT Close", zorder=2)
    ax1.plot(dates, btc_sma50.iloc[:n_days], color="#58a6ff", linestyle="--", linewidth=1.4, label="50-Day Regime SMA", zorder=2)
    
    # Shade bull vs cash zones
    bull_regime = bull_mask.iloc[:n_days].values
    ax1.fill_between(dates, btc_prices.iloc[:n_days].min() * 0.9, btc_prices.iloc[:n_days].max() * 1.1,
                     where=bull_regime, color="#238636", alpha=0.10, label="Bull Regime (Champion Active)")
    ax1.fill_between(dates, btc_prices.iloc[:n_days].min() * 0.9, btc_prices.iloc[:n_days].max() * 1.1,
                     where=~bull_regime, color="#da3633", alpha=0.08, label="Bear/Chop Regime (100% Cash Defense)")
    
    # Draw connected trade lines (Entry to Exit)
    win_count = 0
    loss_count = 0
    for _, tr in btc_trades.iterrows():
        en_idx = int(tr["entry_idx"])
        ex_idx = int(tr["exit_idx"])
        if en_idx < len(pf.wrapper.index) and ex_idx < len(pf.wrapper.index):
            t_en = pf.wrapper.index[en_idx]
            t_ex = pf.wrapper.index[ex_idx]
            p_en = float(tr["entry_price"]) if "entry_price" in tr and not pd.isna(tr["entry_price"]) else btc_prices.asof(t_en)
            p_ex = float(tr["exit_price"]) if "exit_price" in tr and not pd.isna(tr["exit_price"]) else btc_prices.asof(t_ex)
            is_win = float(tr["pnl"]) > 0
            if is_win:
                win_count += 1
            else:
                loss_count += 1
            tr_color = "#00e396" if is_win else "#ff4560"
            ax1.plot([t_en, t_ex], [p_en, p_ex], color=tr_color, linewidth=1.2, alpha=0.80, zorder=3)

    # Plot Entry and Exit Markers
    long_entries = btc_trades[btc_trades["direction"] == 0]
    short_entries = btc_trades[btc_trades["direction"] == 1]
    if not long_entries.empty:
        t_en_l = [pf.wrapper.index[int(i)] for i in long_entries["entry_idx"] if int(i) < len(pf.wrapper.index)]
        p_en_l = [float(tr["entry_price"]) if not pd.isna(tr["entry_price"]) else btc_prices.asof(t) for t, tr in zip(t_en_l, long_entries.to_dict("records"))]
        ax1.scatter(t_en_l, p_en_l, marker="^", color="#00e396", s=25, label="Long Entry (▲)", zorder=4)

    if not short_entries.empty:
        t_en_s = [pf.wrapper.index[int(i)] for i in short_entries["entry_idx"] if int(i) < len(pf.wrapper.index)]
        p_en_s = [float(tr["entry_price"]) if not pd.isna(tr["entry_price"]) else btc_prices.asof(t) for t, tr in zip(t_en_s, short_entries.to_dict("records"))]
        ax1.scatter(t_en_s, p_en_s, marker="v", color="#ff4560", s=25, label="Short Entry (▼)", zorder=4)

    t_ex_all = [pf.wrapper.index[int(i)] for i in btc_trades["exit_idx"] if int(i) < len(pf.wrapper.index)]
    p_ex_all = [float(tr["exit_price"]) if not pd.isna(tr["exit_price"]) else btc_prices.asof(t) for t, tr in zip(t_ex_all, btc_trades.to_dict("records"))]
    ax1.scatter(t_ex_all, p_ex_all, marker="x", color="#ffffff", s=20, label="Trade Exit (✕)", zorder=4)

    # Add proxy legend entries for connected trade lines
    import matplotlib.lines as mlines
    win_proxy = mlines.Line2D([], [], color="#00e396", linewidth=1.5, label=f"Winning Trades ({win_count})")
    loss_proxy = mlines.Line2D([], [], color="#ff4560", linewidth=1.5, label=f"Losing Trades ({loss_count})")

    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([win_proxy, loss_proxy])
    labels.extend([win_proxy.get_label(), loss_proxy.get_label()])

    ax1.set_yscale("log")
    ax1.set_ylabel("BTC Price (USD, Log)", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax1.set_title("RESIDUAL MOMENTUM & FIP MULTI-FACTOR: COMPLETE INDICATORS & CONNECTED TRADE EXECUTIONS",
                  color="#ffffff", fontsize=13, fontweight="bold", pad=12)
    ax1.legend(handles=handles, labels=labels, loc="upper left", framealpha=0.5, fontsize=8, ncol=3)

    # -------------------------------------------------------------
    # Panel 2: Cross-Sectional Factors (Bayesian IC vs Residual Momentum)
    # -------------------------------------------------------------
    ax2 = axes[1]
    # Plot top 3 representative assets: ETH, SOL, NEAR
    sample_assets = ["ETHUSDT", "SOLUSDT", "NEARUSDT"]
    colors_assets = {"ETHUSDT": "#627eea", "SOLUSDT": "#14f195", "NEARUSDT": "#ff6b4a"}
    for sym in sample_assets:
        if sym in resid_ranks.columns:
            ax2.plot(dates, resid_ranks[sym].iloc[:n_days], color=colors_assets[sym], linewidth=1.2,
                     alpha=0.85, label=f"Residual Mom Rank: {sym.replace('USDT','')}")
    ax2.axhline(0.5, color="#8b949e", linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Residual Mom Rank (0-1)", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc="upper left", framealpha=0.4, fontsize=8, ncol=3)

    # -------------------------------------------------------------
    # Panel 3: FIP Discreteness & Correlation Governor
    # -------------------------------------------------------------
    ax3 = axes[2]
    ax3.plot(dates, corr_governor.iloc[:n_days], color="#f0883e", linewidth=1.8, label="Correlation Shock Governor (Scale 0.6-1.0)")
    ax3.axhline(0.60, color="#f85149", linestyle="--", linewidth=1.0, label="Correlation Floor (0.60)")
    # Mean FIP across universe
    mean_fip = fip_penalty.iloc[:n_days].mean(axis=1)
    ax3.plot(dates, mean_fip, color="#a371f7", linewidth=1.4, alpha=0.8, label="Universe Mean FIP Continuity Multiplier")
    ax3.set_ylabel("Governor / Penalty", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax3.set_ylim(0.4, 1.1)
    ax3.legend(loc="lower left", framealpha=0.4, fontsize=8, ncol=3)

    # -------------------------------------------------------------
    # Panel 4: Production Target Allocations (Top Perpetuals)
    # -------------------------------------------------------------
    ax4 = axes[3]
    top_cols = ["SOLUSDT", "ETHUSDT", "AVAXUSDT", "NEARUSDT", "BTCUSDT"]
    color_map = ["#14f195", "#627eea", "#e84142", "#ff6b4a", "#f7931a"]
    stack_data = [allocations[c].iloc[:n_days].values for c in top_cols]
    ax4.stackplot(dates, *stack_data, labels=[c.replace("USDT","") for c in top_cols], colors=color_map, alpha=0.75)
    gross_exp = allocations.iloc[:n_days].sum(axis=1)
    ax4.plot(dates, gross_exp, color="#ffffff", linewidth=1.2, label="Gross Portfolio Weight")
    ax4.set_ylabel("Unit Allocation", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax4.set_ylim(0.0, 0.50)
    ax4.legend(loc="upper left", framealpha=0.4, fontsize=8, ncol=6)

    # -------------------------------------------------------------
    # Panel 5: Dynamic CPPI Gear & Cushion Distance
    # -------------------------------------------------------------
    ax5 = axes[4]
    ax5.plot(dates, gears, color="#58a6ff", linewidth=1.8, label="CPPI Dynamic Gear: g_t = min(5 * C_t / E_t, 0.40)")
    ax5.axhline(GEAR_CAP, color="#3fb950", linestyle=":", linewidth=1.0, label=f"Gear Cap ({GEAR_CAP:.2f})")
    ax5_twin = ax5.twinx()
    ax5_twin.plot(dates, cushion_series, color="#d29922", linewidth=1.2, alpha=0.7, linestyle="-.", label="Cushion to Floor ($)")
    ax5_twin.tick_params(colors="#d29922", labelsize=8)
    ax5_twin.set_ylabel("Cushion ($)", color="#d29922", fontsize=9)
    ax5.set_ylabel("Dynamic Gear", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax5.set_ylim(0.0, 0.48)
    ax5.legend(loc="upper left", framealpha=0.4, fontsize=8)

    # -------------------------------------------------------------
    # Panel 6: Account Equity Curve vs Prop Firm Barriers
    # -------------------------------------------------------------
    ax6 = axes[5]
    ax6.plot(dates, equity_series, color="#3fb950", linewidth=2.2, label="Mark Equity ($)")
    ax6.axhline(target_equity, color="#2ea043", linestyle="--", linewidth=1.6, label=f"+10% Profit Target (${target_equity:,.0f})")
    ax6.axhline(PROPR_CAPITAL, color="#8b949e", linestyle=":", linewidth=1.0, label=f"Starting Capital (${PROPR_CAPITAL:,.0f})")
    ax6.axhline(floor_equity, color="#da3633", linestyle="-", linewidth=1.8, label=f"-6.0% Static Floor (${floor_equity:,.0f})")

    # Mark pass day (+10% target hit)
    pass_mask = equity_series >= target_equity
    if pass_mask.any():
        pass_date = equity_series[pass_mask].index[0]
        pass_idx = int(equity_series.index.get_loc(pass_date))
        pass_val = float(equity_series.loc[pass_date])
        ax6.scatter([pass_date], [pass_val], color="#f1e05a", s=90, zorder=6, label=f"Target Hit: Day {pass_idx} (${pass_val:,.0f})")
        ax6.annotate(f"PASSED (Day {pass_idx})\n${pass_val:,.0f}",
                     xy=(mdates.date2num(pass_date), pass_val),
                     xytext=(15, -25), textcoords="offset points",
                     arrowprops=dict(arrowstyle="->", color="#f1e05a", lw=1.5),
                     color="#f1e05a", fontsize=9, fontweight="bold")

    ax6.set_ylabel("Account Equity (USD)", color="#c9d1d9", fontsize=10, fontweight="bold")
    ax6.set_ylim(floor_equity * 0.98, equity_series.max() * 1.06)
    ax6.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax6.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax6.legend(loc="lower right", framealpha=0.4, fontsize=8, ncol=2)

    plt.tight_layout()

    # Save to artifacts directory
    artifact_png = ARTIFACT_DIR / "all_indicators_and_features.png"
    plt.savefig(artifact_png, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved artifact plot to: {artifact_png}")

    # Also save to plots/ directory
    os.makedirs("plots", exist_ok=True)
    plots_png = Path("plots/all_indicators_and_features.png")
    plt.savefig(plots_png, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Saved local plot to: {plots_png}")
    plt.close()


if __name__ == "__main__":
    generate_plot()
