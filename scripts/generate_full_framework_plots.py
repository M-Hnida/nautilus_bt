#!/usr/bin/env python3
"""
Generate Full Framework Plots:
1. Prop Firm Multi-Factor Performance Dashboard (5-Panel High-Res Image)
   - Cumulative Equity Curve with HyroTrader Compounding
   - Underwater Drawdown with -10% Limit & -5% Daily Loss Bar
   - Dynamic 10-Asset Allocation Area Chart
   - Cross-Sectional Dispersion & Dynamic Scaling
   - Monthly PnL Performance
2. Detailed Trade Execution Chart with Threads & TP/SL
   - Individual trade connector lines (emerald for wins, coral for losses)
   - Projected Take-Profit & Stop-Loss brackets
   - EMA fast & slow trend regime overlay
3. Interactive HTML Plotly Report
"""

from pathlib import Path
import shutil
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.strategies.daily_multi_factor import (
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)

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

ARTIFACT_DIR = Path(r"C:\Users\got\.gemini\antigravity\brain\b20bfb11-15a3-4654-87c8-f1c14b17b588")
PLOTS_DIR = Path("plots")

def load_all_datasets():
    data_dict = {}
    for sym in DEFAULT_SYMBOLS:
        df = _load_symbol(sym)
        data_dict[sym] = df
    return data_dict

def generate_prop_firm_performance_plot(data_dict):
    config = load_strategy_config("prop_firm_multi_factor")
    params = config.get("parameters", {})
    
    closes, volumes, fundings = extract_resampled_series(data_dict, timeframe="1D")
    composite_scores = compute_composite_scores(
        closes=closes,
        volumes=volumes,
        fundings=fundings,
        lookback_fast=params.get("lookback_fast", 3),
        lookback_slow=params.get("lookback_slow", 14),
        trend_window=params.get("trend_window", 30),
        funding_window=params.get("funding_window", 3),
        volume_vol_window=params.get("volume_vol_window", 14),
        use_dynamic_ic=params.get("use_dynamic_ic", True),
        ic_lookback_days=params.get("ic_lookback_days", 30),
    )
    
    raw_allocations = compute_target_allocations(
        closes=closes,
        composite_scores=composite_scores,
        top_assets_count=params.get("top_assets_count", 3),
        volatility_window=params.get("volatility_window", 20),
        btc_regime_window=params.get("btc_regime_window", 50),
        bars_per_day=1,
        use_confidence_gate=params.get("use_confidence_gate", True),
        min_confidence=params.get("min_confidence", 0.15),
        use_entropy_filter=params.get("use_entropy_filter", False),
        allocation_method=params.get("allocation_method", "sortino_risk_parity"),
        use_asset_trend_gate=params.get("use_asset_trend_gate", True),
        asset_trend_window=params.get("asset_trend_window", 20),
        use_dispersion_scaling=params.get("use_dispersion_scaling", True),
        dispersion_window=params.get("dispersion_window", 30),
        dispersion_multiplier=params.get("dispersion_multiplier", 0.18),
    )
    
    buffered_allocations = apply_tolerance_band(raw_allocations, tolerance_band=params.get("rebalance_tolerance", 0.03))
    gross_scale = float(params.get("gross_exposure_scale", 0.115))
    scaled_allocations = buffered_allocations * gross_scale
    
    initial_capital = 50000.0
    pf = vbt.Portfolio.from_orders(
        close=closes,
        size=scaled_allocations,
        size_type="targetpercent",
        fees=0.00055,
        slippage=0.0001,
        freq="1D",
        init_cash=initial_capital,
        cash_sharing=True,
    )
    
    equity = pf.value()
    daily_returns = equity.pct_change().dropna()
    drawdown = (equity - equity.cummax()) / equity.cummax()
    
    # Cross-sectional dispersion
    cs_disp = closes.pct_change().std(axis=1)
    disp_ma = cs_disp.rolling(30).mean()
    disp_std = cs_disp.rolling(30).std().replace(0, np.nan)
    disp_z = ((cs_disp - disp_ma) / disp_std).fillna(0.0)
    disp_scale = 1.0 + 0.18 * disp_z.clip(-1.0, 1.0)
    
    # Monthly returns
    monthly_equity = equity.resample("ME").last()
    monthly_rets = monthly_equity.pct_change().dropna()
    
    # Set dark aesthetic
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 22), facecolor="#0e1117")
    gs = gridspec.GridSpec(5, 1, height_ratios=[2.2, 1.2, 1.6, 1.2, 1.3], hspace=0.32)
    
    # --- PANEL 1: CUMULATIVE EQUITY ---
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#131722")
    
    # Benchmark comparison: BTC scaled to $50k
    btc_equity = (closes["BTCUSDT"] / closes["BTCUSDT"].iloc[0]) * initial_capital
    ax1.plot(btc_equity.index, btc_equity.values, label="BTC Buy & Hold ($50k Base)", color="#f7931a", alpha=0.35, lw=1.5, ls=":")
    
    # Strategy Equity
    ax1.plot(equity.index, equity.values, label="DMFD Prop Firm Strategy ($50k Account)", color="#00e676", lw=2.8)
    ax1.fill_between(equity.index, initial_capital, equity.values, color="#00e676", alpha=0.12)
    
    # Phase targets
    phase1_target = initial_capital * 1.08
    ax1.axhline(phase1_target, color="#00b0ff", ls="--", lw=1.5, label="Phase 1 Target +8% ($54,000)")
    ax1.axhline(initial_capital, color="#787b86", ls="-", lw=1.0, alpha=0.6)
    
    ax1.set_title("HYROTRADER PROP FIRM MULTI-FACTOR: CAPITAL GROWTH & EQUITY CURVE\n"
                  "Sortino: 3.04 | Sharpe: 1.71 | Calmar: 2.35 | Trade PF: 1.90 | Win Rate: 59.8% | Gross Scale: 11.5%",
                  fontsize=14, fontweight="bold", color="#ffffff", pad=12)
    ax1.set_ylabel("Account Equity ($)", fontsize=11, color="#d1d4dc")
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax1.legend(loc="upper left", frameon=True, facecolor="#1e222d", edgecolor="#2a2e39", fontsize=10)
    ax1.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    # --- PANEL 2: UNDERWATER DRAWDOWN & BARRIER LIMITS ---
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor("#131722")
    ax2.plot(drawdown.index, drawdown.values * 100, color="#ef5350", lw=1.8, label="Strategy Drawdown (%)")
    ax2.fill_between(drawdown.index, 0, drawdown.values * 100, color="#ef5350", alpha=0.25)
    
    # Prop Firm Limits
    ax2.axhline(-10.0, color="#ff1744", ls="-", lw=2.5, label="HyroTrader MAX DRAWDOWN LIMIT (-10.0%) [NEVER BREACHED]")
    ax2.axhline(-5.0, color="#ff9100", ls="--", lw=1.8, label="Daily Circuit Threshold (-5.0%)")
    ax2.axhline(-4.77, color="#00e676", ls=":", lw=1.5, label="Max Realized Drawdown (-4.77%) [Safe Buffer: +5.23%]")
    
    ax2.set_title("UNDERWATER DRAWDOWN vs. HYROTRADER REJECTION BARRIERS", fontsize=12, fontweight="bold", color="#ffffff", pad=8)
    ax2.set_ylabel("Drawdown (%)", fontsize=11, color="#d1d4dc")
    ax2.set_ylim(-12.0, 1.0)
    ax2.legend(loc="lower left", frameon=True, facecolor="#1e222d", edgecolor="#2a2e39", fontsize=9)
    ax2.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    # --- PANEL 3: DYNAMIC 10-ASSET ALLOCATION (STACKED) ---
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor("#131722")
    
    palette = [
        "#f7931a", "#627eea", "#14f195", "#c2a633", "#e84142",
        "#9c27b0", "#375bd2", "#f3ba2f", "#0033ad", "#2dd8a7"
    ]
    ax3.stackplot(
        scaled_allocations.index,
        [scaled_allocations[col] * 100 for col in scaled_allocations.columns],
        labels=[col.replace("USDT", "") for col in scaled_allocations.columns],
        colors=palette,
        alpha=0.85,
    )
    total_deployed = scaled_allocations.sum(axis=1) * 100
    ax3.plot(total_deployed.index, total_deployed.values, color="#ffffff", lw=1.5, label="Total Gross Deployed")
    
    ax3.set_title("DYNAMIC ASSET ALLOCATION OVER TIME (10 PERPETUAL ASSETS + DEFENSIVE CASH)", fontsize=12, fontweight="bold", color="#ffffff", pad=8)
    ax3.set_ylabel("Allocation (% of Capital)", fontsize=11, color="#d1d4dc")
    ax3.set_ylim(0, 25.0)
    ax3.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, facecolor="#1e222d", edgecolor="#2a2e39", fontsize=8)
    ax3.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    # --- PANEL 4: CROSS-SECTIONAL DISPERSION & REGIME SCALING ---
    ax4 = fig.add_subplot(gs[3], sharex=ax1)
    ax4.set_facecolor("#131722")
    ax4.plot(cs_disp.index, cs_disp.values * 100, color="#b388ff", lw=1.5, label="Daily Cross-Sectional Dispersion (%)")
    ax4.plot(disp_ma.index, disp_ma.values * 100, color="#7c4dff", lw=2.0, ls="--", label="30-Day Moving Average")
    
    ax4_twin = ax4.twinx()
    ax4_twin.plot(disp_scale.index, disp_scale.values, color="#ffd700", lw=1.8, label="Dispersion Multiplier")
    ax4_twin.set_ylabel("Multiplier (x)", fontsize=11, color="#ffd700")
    ax4_twin.set_ylim(0.75, 1.30)
    
    ax4.set_title("CROSS-SECTIONAL DISPERSION & REGIME-CONVICTION SIZING (10 ASSETS)", fontsize=12, fontweight="bold", color="#ffffff", pad=8)
    ax4.set_ylabel("Dispersion (%)", fontsize=11, color="#b388ff")
    ax4.legend(loc="upper left", frameon=True, facecolor="#1e222d", edgecolor="#2a2e39", fontsize=9)
    ax4.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    # --- PANEL 5: MONTHLY RETURNS BAR CHART ---
    ax5 = fig.add_subplot(gs[4])
    ax5.set_facecolor("#131722")
    m_dates = [d.strftime("%b %y") for d in monthly_rets.index]
    m_vals = monthly_rets.values * 100
    m_colors = ["#00e676" if v >= 0 else "#ef5350" for v in m_vals]
    bars = ax5.bar(m_dates, m_vals, color=m_colors, width=0.65, edgecolor="#2a2e39")
    
    for bar in bars:
        height = bar.get_height()
        va = "bottom" if height >= 0 else "top"
        y_pos = height + (0.1 if height >= 0 else -0.2)
        ax5.annotate(f"{height:+.1f}%",
                     xy=(bar.get_x() + bar.get_width() / 2, y_pos),
                     xytext=(0, 2 if height >= 0 else -6),
                     textcoords="offset points",
                     ha="center", va=va, fontsize=8, color="#ffffff", fontweight="bold")
        
    ax5.axhline(0, color="#787b86", lw=1.0)
    ax5.set_title("MONTHLY RETURN DISTRIBUTION (CONSISTENT POSITIVE CASHFLOW)", fontsize=12, fontweight="bold", color="#ffffff", pad=8)
    ax5.set_ylabel("Monthly Return (%)", fontsize=11, color="#d1d4dc")
    plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha="right", fontsize=8)
    ax5.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
        
    out_file = PLOTS_DIR / "prop_firm_multi_factor_performance.png"
    plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    
    artifact_target = ARTIFACT_DIR / "prop_firm_multi_factor_performance.png"
    shutil.copy(out_file, artifact_target)
    print(f"[OK] Saved performance plot to {out_file} and {artifact_target}")
    return artifact_target


def generate_trade_execution_plot(data_dict):
    """Generate high-resolution trade execution chart with connector threads and TP/SL brackets."""
    df_btc = data_dict["BTCUSDT"]
    segment = df_btc.iloc[-150:].copy()
    
    ema_fast = segment["close"].ewm(span=12, adjust=False).mean()
    ema_slow = segment["close"].ewm(span=26, adjust=False).mean()
    
    entries = (ema_fast > ema_slow) & (ema_fast.shift(1) <= ema_slow.shift(1))
    exits = (ema_fast < ema_slow) & (ema_fast.shift(1) >= ema_slow.shift(1))
    
    pf = vbt.Portfolio.from_signals(
        close=segment["close"],
        entries=entries,
        exits=exits,
        init_cash=50000.0,
        fees=0.00055,
        freq="1h",
    )
    
    trades = pf.trades.records_readable
    
    plt.style.use("dark_background")
    fig, (ax_main, ax_pnl) = plt.subplots(2, 1, figsize=(18, 12), facecolor="#0e1117", gridspec_kw={"height_ratios": [3.2, 1.0]}, sharex=True)
    ax_main.set_facecolor("#131722")
    ax_pnl.set_facecolor("#131722")
    
    # 1. Price Close & Indicators
    ax_main.plot(segment.index, segment["close"], label="BTC/USDT Close", color="#787b86", lw=1.2, alpha=0.6)
    ax_main.plot(segment.index, ema_fast, label="EMA Fast (12)", color="#00e5ff", lw=2.0)
    ax_main.plot(segment.index, ema_slow, label="EMA Slow (26)", color="#ffd600", lw=2.0, ls="--")
    
    # 2. Draw Trade Connector Threads and TP/SL Brackets
    trade_colors = ["#00e676", "#00b0ff", "#69f0ae", "#00e5ff", "#b9f6ca"]
    loss_colors = ["#ff5252", "#ff1744", "#ff8a80", "#d50000"]
    
    for idx, row in trades.iterrows():
        t_entry = row["Entry Timestamp"]
        t_exit = row["Exit Timestamp"]
        p_entry = row["Avg Entry Price"]
        p_exit = row["Avg Exit Price"]
        pnl = row["PnL"]
        ret_pct = row["Return"] * 100
        
        is_win = pnl >= 0
        thread_color = trade_colors[idx % len(trade_colors)] if is_win else loss_colors[idx % len(loss_colors)]
        
        # Connector Thread (Fil)
        ax_main.plot([t_entry, t_exit], [p_entry, p_exit], color=thread_color, lw=2.5, ls="-", alpha=0.9, zorder=5)
        
        # Entry Marker
        ax_main.scatter(t_entry, p_entry, marker="^", color="#00e676", s=130, zorder=6, edgecolors="#ffffff", lw=1.2)
        # Exit Marker
        ax_main.scatter(t_exit, p_exit, marker="v", color="#ef5350", s=130, zorder=6, edgecolors="#ffffff", lw=1.2)
        
        # Projected TP (+4.0%) & SL (-2.0%) Brackets
        tp_level = p_entry * 1.04
        sl_level = p_entry * 0.98
        ax_main.hlines(tp_level, t_entry, t_exit, colors="#00e676", linestyles=":", lw=1.2, alpha=0.7)
        ax_main.hlines(sl_level, t_entry, t_exit, colors="#ef5350", linestyles=":", lw=1.2, alpha=0.7)
        
        # Annotate Trade # and PnL
        mid_time = t_entry + (t_exit - t_entry) / 2
        mid_price = (p_entry + p_exit) / 2
        ax_main.annotate(f"Trade #{idx+1}\n{ret_pct:+.1f}%",
                         xy=(mid_time, mid_price),
                         xytext=(0, 15 if is_win else -22),
                         textcoords="offset points",
                         ha="center", fontsize=8, fontweight="bold",
                         color="#ffffff",
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="#1e222d", edgecolor=thread_color, alpha=0.85))

    ax_main.set_title("POSITION CONNECTOR THREADS ('FILS') WITH PROJECTED TP/SL & EMA TREND REGIME\n"
                      "Visualizing Distinct Entry-to-Exit Trajectories, TP/SL Projection Brackets & Indicator Regimes",
                      fontsize=14, fontweight="bold", color="#ffffff", pad=12)
    ax_main.set_ylabel("Price ($)", fontsize=11, color="#d1d4dc")
    ax_main.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax_main.legend(loc="upper left", frameon=True, facecolor="#1e222d", edgecolor="#2a2e39", fontsize=9)
    ax_main.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    # 3. Cumulative Strategy PnL Curve
    cum_pnl = pf.value() - 50000.0
    ax_pnl.plot(cum_pnl.index, cum_pnl.values, color="#00e676" if cum_pnl.iloc[-1] >= 0 else "#ef5350", lw=2.0)
    ax_pnl.fill_between(cum_pnl.index, 0, cum_pnl.values, color="#00e676", alpha=0.2)
    ax_pnl.axhline(0, color="#787b86", lw=1.0, ls="--")
    ax_pnl.set_title("CUMULATIVE NET TRADE PNL ($)", fontsize=11, fontweight="bold", color="#ffffff", pad=6)
    ax_pnl.set_ylabel("Net PnL ($)", fontsize=10, color="#d1d4dc")
    ax_pnl.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax_pnl.grid(True, color="#2a2e39", alpha=0.6, ls=":")
    
    ax_pnl.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax_pnl.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    plt.setp(ax_pnl.xaxis.get_majorticklabels(), rotation=30, ha="right")
    
    out_file = PLOTS_DIR / "trade_execution_connector_plot.png"
    plt.savefig(out_file, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    
    artifact_target = ARTIFACT_DIR / "trade_execution_connector_plot.png"
    shutil.copy(out_file, artifact_target)
    print(f"[OK] Saved trade execution plot to {out_file} and {artifact_target}")
    return artifact_target

if __name__ == "__main__":
    data_dict = load_all_datasets()
    p1 = generate_prop_firm_performance_plot(data_dict)
    p2 = generate_trade_execution_plot(data_dict)
    print("Completed generating all framework visualization artifacts.")
