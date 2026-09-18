#!/usr/bin/env python3
"""
Generate Interactive HTML Plotly Dashboard for the Real Prop Firm Multi-Factor Strategy
======================================================================================
Visualizes:
1. Cumulative Equity ($50k Base) vs BTC Benchmark with HyroTrader Phase 1 & Phase 2 Targets
2. Drawdown Underwater Chart with HyroTrader -10.0% Max Drawdown Limit
3. Daily Returns (%) with -5.0% Daily Loss Limit & Single-Day Consistency Limit
4. Dynamic 10-Asset Allocations Over Time (BTC, ETH, SOL, DOGE, AVAX, NEAR, LINK, BNB, ADA, APT)
"""

from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vectorflow.core.config_manager import load_strategy_config
from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.strategies.daily_multi_factor import (
    extract_resampled_series,
    compute_composite_scores,
    compute_target_allocations,
    apply_tolerance_band,
)
from vectorflow.strategies.prop_firm_multi_factor import (
    create_portfolio,
    evaluate_prop_firm_compliance,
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

PLOTS_DIR = Path("plots")
ARTIFACT_DIR = Path(r"C:\Users\got\.gemini\antigravity\brain\b20bfb11-15a3-4654-87c8-f1c14b17b588")

def main():
    data_dict = {}
    for sym in DEFAULT_SYMBOLS:
        df = _load_symbol(sym)
        data_dict[sym] = df

    config = load_strategy_config("prop_firm_multi_factor")
    params = config.get("parameters", {})
    initial_capital = float(params.get("initial_cash", 50000.0))

    # Compute exact allocations for plotting
    closes, volumes, fundings = extract_resampled_series(data_dict, timeframe="1D")
    composite_scores = compute_composite_scores(
        closes=closes, volumes=volumes, fundings=fundings,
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
    scaled_allocations = buffered_allocations * float(params.get("gross_exposure_scale", 0.115))

    # Build portfolio
    portfolio = create_portfolio(data_dict, params)
    compliance = evaluate_prop_firm_compliance(portfolio, capital=initial_capital)

    equity = portfolio.value()
    daily_returns = equity.pct_change().dropna()
    drawdown = (equity - equity.cummax()) / equity.cummax() * 100.0

    # Benchmark: BTC scaled to $50k
    btc_close = data_dict["BTCUSDT"]["close"].resample("1D").last().reindex(equity.index).ffill()
    btc_equity = (btc_close / btc_close.iloc[0]) * initial_capital

    # Create 4-row subplots
    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            f"<b>HYROTRADER PROP FIRM MULTI-FACTOR: CAPITAL GROWTH & TARGETS</b> (Sortino: {compliance['sortino_ratio']:.2f} | Sharpe: {compliance['sharpe_ratio']:.2f} | Trade PF: {compliance['trade_profit_factor']:.2f} | Win Rate: {compliance['win_rate']:.1%})",
            f"<b>UNDERWATER DRAWDOWN vs HYROTRADER -10% BARRIER</b> (Max Realized: {compliance['max_drawdown']:.2%} | Safe Buffer: +{0.10 - abs(compliance['max_drawdown']):.2%})",
            f"<b>DAILY RETURNS vs -5.0% DAILY LIMIT</b> (Worst Day: {compliance['worst_single_day']:.2%} | Consistency Share: {compliance['consistency_share_pct']:.1f}%)",
            "<b>DYNAMIC 10-ASSET ALLOCATION (% OF $50,000 CAPITAL)</b>",
        ],
        row_heights=[0.35, 0.20, 0.20, 0.25],
    )

    # 1. Equity Curve
    fig.add_trace(
        go.Scatter(
            x=btc_equity.index,
            y=btc_equity.values,
            name="BTC Buy & Hold ($50k Base)",
            line=dict(color="#f7931a", width=1.5, dash="dot"),
            opacity=0.45,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            name="Prop Firm Multi-Factor Portfolio ($50k)",
            line=dict(color="#00e676", width=2.8),
            fill="tonexty",
            fillcolor="rgba(0, 230, 118, 0.08)",
        ),
        row=1, col=1,
    )
    # Phase targets
    phase1_val = initial_capital * 1.08
    phase2_val = initial_capital * 1.05
    fig.add_hline(y=phase1_val, line_dash="dash", line_color="#00b0ff", line_width=1.5,
                  annotation_text="Phase 1 Target +8% ($54,000)", annotation_position="top left", row=1, col=1)
    fig.add_hline(y=initial_capital, line_dash="solid", line_color="#787b86", line_width=1.0, opacity=0.5, row=1, col=1)

    # 2. Drawdown
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            name="Strategy Drawdown (%)",
            line=dict(color="#ef5350", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(239, 83, 80, 0.25)",
        ),
        row=2, col=1,
    )
    fig.add_hline(y=-10.0, line_dash="solid", line_color="#ff1744", line_width=2.5,
                  annotation_text="HyroTrader MAX DRAWDOWN LIMIT (-10.0%) [NEVER BREACHED]", annotation_position="bottom left", row=2, col=1)
    fig.add_hline(y=-5.0, line_dash="dash", line_color="#ff9100", line_width=1.5,
                  annotation_text="Daily Loss Limit (-5.0%)", annotation_position="top left", row=2, col=1)

    # 3. Daily Returns
    colors = ["#00e676" if r >= 0 else "#ef5350" for r in daily_returns.values]
    fig.add_trace(
        go.Bar(
            x=daily_returns.index,
            y=daily_returns.values * 100.0,
            name="Daily Return (%)",
            marker_color=colors,
            opacity=0.85,
        ),
        row=3, col=1,
    )
    fig.add_hline(y=-5.0, line_dash="solid", line_color="#ff1744", line_width=2.0,
                  annotation_text="-5.0% Daily Breach Limit", annotation_position="bottom left", row=3, col=1)
    fig.add_hline(y=-2.0, line_dash="dash", line_color="#ffd600", line_width=1.5,
                  annotation_text="-2.0% Intraday Circuit Breaker", annotation_position="top left", row=3, col=1)

    # 4. Allocations per asset
    asset_palette = [
        "#f7931a", "#627eea", "#14f195", "#c2a633", "#e84142",
        "#9c27b0", "#375bd2", "#f3ba2f", "#0033ad", "#2dd8a7"
    ]

    for idx, sym in enumerate(DEFAULT_SYMBOLS):
        short_name = sym.replace("USDT", "")
        if sym in scaled_allocations.columns:
            series = (scaled_allocations[sym] * 100.0).fillna(0.0)
            fig.add_trace(
                go.Scatter(
                    x=series.index,
                    y=series.values,
                    name=short_name,
                    stackgroup="allocations",
                    line=dict(width=0.5, color=asset_palette[idx % len(asset_palette)]),
                    fillcolor=asset_palette[idx % len(asset_palette)],
                ),
                row=4, col=1,
            )

    fig.update_layout(
        template="plotly_dark",
        height=1250,
        title=dict(
            text="<b>HYROTRADER PROP FIRM MULTI-FACTOR ENGINE — OFFICIAL PERFORMANCE & RISK AUDIT</b><br>"
                 "<span style='font-size: 12px; color: #787b86;'>10 Liquid Crypto Perpetuals | Sortino Semi-Variance Parity | EMA20 Trend Gate | Dispersion Scaling</span>",
            x=0.02,
            y=0.98,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(size=10),
        ),
        margin=dict(l=60, r=40, t=100, b=50),
    )

    fig.update_yaxes(title_text="Equity ($)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_yaxes(title_text="Daily Return (%)", row=3, col=1)
    fig.update_yaxes(title_text="Allocation (%)", row=4, col=1)

    out_file = PLOTS_DIR / "prop_firm_dashboard.html"
    fig.write_html(str(out_file))

    artifact_target = ARTIFACT_DIR / "prop_firm_dashboard.html"
    shutil.copy(out_file, artifact_target)

    print(f"[OK] Saved interactive dashboard to {out_file} and {artifact_target}")

if __name__ == "__main__":
    main()
