"""
Plotting utilities for trading strategy analysis.
Refactored for modularity, fail-fast debugging, and UI integration.
"""

import warnings
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import vectorbt as vbt

# --- Global Settings (User Preference) ---
warnings.filterwarnings("ignore")
vbt.settings.set_theme("dark")
vbt.settings["plotting"]["layout"]["template"] = "plotly_dark"


def create_visualizations(
    results: Dict[str, Any], strategy_name: str = "Trading Strategy"
) -> Dict[str, go.Figure]:
    """
    Main entry point. Generates all visualization figures from the results dictionary.

    Returns:
        Dict[str, go.Figure]: A dictionary of Plotly figures ready for rendering or UI embedding.
    """
    figures: Dict[str, go.Figure] = {}

    # 1. Extract and Plot Portfolios (Individual & Comparison)
    portfolios = _extract_portfolios_from_results(results)
    if portfolios:
        # Plot individual portfolios
        for name, pf in portfolios.items():
            figures[f"portfolio_{name}"] = _plot_single_portfolio(
                pf, name, strategy_name
            )

        # Plot comparison if multiple portfolios exist
        if len(portfolios) > 1:
            figures["portfolio_comparison"] = _create_comparison_plot(
                portfolios, strategy_name
            )

    # 2. Monte Carlo Analysis
    if mc_results := results.get("monte_carlo"):
        # Check if it's path MC (has simulated_returns) or parameter MC (has simulations)
        if "simulated_returns" in mc_results:
            # Path MC - only show path results
            figures["monte_carlo_paths"] = plot_path_mc_results(mc_results)
        elif "simulations" in mc_results:
            # Parameter MC - show dashboard
            figures["monte_carlo_dashboard"] = _plot_monte_carlo_dashboard(mc_results)
        else:
            print("⚠️  Warning: Unknown MC results format")

    # 3. Walk-Forward Analysis
    if wf_results := results.get("walkforward"):
        # Detect if multi-asset or single-asset based on result structure
        windows = wf_results.get("windows", [])
        if windows:
            has_multiple_assets = any("asset_results" in w for w in windows)
            if has_multiple_assets:
                figures["walk_forward_analysis"] = _plot_multi_asset_walkforward(
                    wf_results
                )
            else:
                figures["walk_forward_analysis"] = _plot_single_asset_walkforward(
                    wf_results
                )

    # 4. Strategy Optimization Comparison (Default vs Optimized)
    if "default_backtest" in results and "full_backtest" in results:
        figures["optimization_impact"] = _create_optimization_comparison(
            results, strategy_name
        )

    return figures


def render_figures(figures: Dict[str, go.Figure]) -> None:
    """
    Helper function to display all figures.
    Saves the figures as HTML in the plots/ directory to avoid blocking CLI execution.
    """
    if not figures:
        print("No figures generated.")
        return

    from vectorflow.core.paths import PLOTS_DIRECTORY
    PLOTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print(f"Saving {len(figures)} visualization(s) to '{PLOTS_DIRECTORY}' directory...")
    for name, fig in figures.items():
        filename = str(PLOTS_DIRECTORY / f"{name}.html")
        try:
            fig.write_html(filename)
            print(f"Saved plot to {filename}")
        except Exception as e:
            print(f"⚠️  Could not save plot {name}: {e}")



# --- Internal Plotting Logic ---


def _plot_single_portfolio(
    portfolio: Any,
    name: str = "Backtest",
    strategy_name: str = "Strategy",
    settings: Optional[Any] = None,
    symbol: Optional[str] = None,
) -> go.Figure:
    """Generates a comprehensive 3-panel plot for a portfolio with connected trade lines and telemetry."""
    from vectorflow.visualization.indicators import add_trade_signals, PlotSettings

    if settings is None:
        settings = PlotSettings()

    close = portfolio.close
    trades = portfolio.trades.records
    trades_df = trades.to_pd() if hasattr(trades, "to_pd") else pd.DataFrame(trades)

    # Determine symbol and asset price series
    if isinstance(close, pd.DataFrame):
        if symbol is not None and symbol in close.columns:
            selected_symbol = symbol
        elif "col" in trades_df.columns and not trades_df.empty:
            top_col_idx = trades_df["col"].value_counts().index[0]
            selected_symbol = str(close.columns[top_col_idx])
        elif "BTCUSDT" in close.columns:
            selected_symbol = "BTCUSDT"
        else:
            selected_symbol = str(close.columns[0])
        asset_close = close[selected_symbol]
    else:
        selected_symbol = portfolio.wrapper.columns[0] if hasattr(portfolio.wrapper, "columns") else "Price"
        asset_close = close

    val = portfolio.value()
    equity = val.sum(axis=1) if isinstance(val, pd.DataFrame) else val

    peak = equity.cummax()
    dd = (equity - peak) / peak * 100.0

    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.55, 0.25, 0.20],
        subplot_titles=(
            f"{selected_symbol} Price & Connected Trade Executions",
            "Portfolio Equity ($)",
            "Underwater Drawdown (%)",
        ),
    )

    # Row 1: Asset Close Price
    fig.add_trace(
        go.Scatter(
            x=asset_close.index,
            y=asset_close.values,
            name=f"{selected_symbol} Close",
            mode="lines",
            line=dict(color="#58A6FF", width=1.5),
        ),
        row=1,
        col=1,
    )

    # Row 1: Add trade connector lines, markers, and indicator overlays by default
    try:
        fig = add_trade_signals(portfolio, fig, settings=settings, symbol=selected_symbol, row=1, col=1)
    except Exception as e:
        print(f"⚠️  Could not add trade signals: {e}")

    # Row 2: Portfolio Equity Curve & Watermark
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            name="Portfolio Equity",
            mode="lines",
            line=dict(color="#2EA043", width=2.0),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=peak.index,
            y=peak.values,
            name="High Watermark",
            mode="lines",
            line=dict(color="rgba(255, 255, 255, 0.3)", width=1.0, dash="dash"),
        ),
        row=2,
        col=1,
    )

    # Static floor level if prop firm setup
    if hasattr(portfolio, "init_cash"):
        floor_val = float(portfolio.init_cash) * 0.94
        fig.add_trace(
            go.Scatter(
                x=[equity.index[0], equity.index[-1]],
                y=[floor_val, floor_val],
                name="Static Floor ($23.5k)",
                mode="lines",
                line=dict(color="#DA3633", width=1.5, dash="dot"),
            ),
            row=2,
            col=1,
        )

    # Row 3: Underwater Drawdown
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd.values,
            name="Drawdown",
            mode="lines",
            fill="tozeroy",
            line=dict(color="#F85149", width=1.2),
            fillcolor="rgba(248, 81, 73, 0.2)",
        ),
        row=3,
        col=1,
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{strategy_name.upper()}</b> — {name} Telemetry & Trade Executions",
            font=dict(size=16, color="#FFFFFF"),
        ),
        template="plotly_dark",
        hovermode="closest",
        height=900,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10),
        ),
        margin=dict(l=50, r=40, t=80, b=40),
    )
    fig.update_yaxes(title_text=f"{selected_symbol} ($)", row=1, col=1)
    fig.update_yaxes(title_text="Equity ($)", row=2, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=3, col=1)

    return fig


def plot_portfolio_with_trades(
    portfolio: Any,
    strategy_name: str = "Strategy",
    settings: Optional[Any] = None,
    indicators: Optional[Dict[str, Any]] = None,
    symbol: Optional[str] = None,
    **kwargs: Any,
) -> go.Figure:
    """
    Public entry point to generate a comprehensive dark-themed Plotly chart
    with connected entry-to-exit trade lines, markers, and portfolio telemetry.
    """
    from vectorflow.visualization.indicators import PlotSettings

    if settings is None:
        settings = PlotSettings(
            indicators_overlay=indicators,
            **kwargs,
        )
    elif indicators and not settings.indicators_overlay:
        settings.indicators_overlay = indicators

    return _plot_single_portfolio(
        portfolio=portfolio,
        name="Trades & Indicators",
        strategy_name=strategy_name,
        settings=settings,
        symbol=symbol,
    )


def _create_comparison_plot(
    portfolios: Dict[str, Any], strategy_name: str
) -> go.Figure:
    """Creates a normalized comparison plot for multiple portfolios."""
    fig = go.Figure()

    # Sort: Put '_default' strategies first for baseline comparison
    ordered = sorted(
        portfolios.items(), key=lambda kv: (not kv[0].endswith("_default"), kv[0])
    )

    for name, portfolio in ordered:
        value_series = portfolio.value()
        # Normalize to 100 for valid comparison across different asset prices
        normalized_values = (value_series / value_series.iloc[0]) * 100

        fig.add_trace(
            go.Scatter(
                x=normalized_values.index,
                y=normalized_values.values,
                mode="lines",
                name=name,
                line={"width": 3},
            )
        )

    fig.update_layout(
        title=f"{strategy_name} - Portfolio Comparison (Normalized)",
        yaxis_title="Normalized Value (Start = 100)",
        xaxis_title="Date",
        template="plotly_dark",
    )
    return fig


def _plot_monte_carlo_dashboard(mc_results: Dict[str, Any]) -> go.Figure:
    """Generates the main Monte Carlo dashboard (4 subplots)."""
    # Support both parameter MC and quant_validator block-bootstrap MC
    if "simulated_returns" in mc_results or "sharpe_distribution" in mc_results:
        return plot_path_mc_results(mc_results)

    simulations = mc_results.get("simulations", [])
    statistics = mc_results.get("statistics", {})

    if not simulations:
        # Return empty figure with annotation if no data (fail-soft for empty data, fail-fast for bugs)
        fig = go.Figure()
        fig.add_annotation(text="No Monte Carlo simulations found", showarrow=False)
        return fig

    returns_data = [sim["total_return"] for sim in simulations if "total_return" in sim]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Return Distribution",
            "Parameter Sensitivity",
            "Simulation Paths",
            "Performance Comparison",
        ],
    )

    _add_histogram(fig, returns_data, statistics)
    _add_parameter_sensitivity(fig, simulations)
    _add_simulation_paths(fig, simulations, mc_results)
    _add_mc_comparison(fig, statistics)

    fig.update_layout(
        title="Monte Carlo Analysis Dashboard", template="plotly_dark", height=900
    )
    return fig


def plot_path_mc_results(mc_results: Dict[str, Any]) -> go.Figure:
    """
    Plots institutional block-bootstrap Monte Carlo results (returns, Sharpe, paths, max drawdown).
    Supports outputs from run_path_randomization_mc and quant_validator.run_bootstrap_monte_carlo.
    """
    stats = mc_results.get("statistics", {})
    mc_returns = mc_results.get("simulated_returns", [])
    mc_sharpes = mc_results.get("simulated_sharpes", [])
    mc_max_dds = mc_results.get("simulated_max_dds", [])
    equity_paths = mc_results.get("equity_paths")

    # If format comes from quant_validator with distribution summaries
    orig_return = stats.get("original_return", mc_results.get("cagr_distribution", {}).get("median", 0.0) * 100.0)
    orig_sharpe = stats.get("original_sharpe", mc_results.get("sharpe_distribution", {}).get("median", 0.0))
    orig_maxdd = stats.get("original_max_dd", mc_results.get("drawdown_distribution", {}).get("median_max_dd", 0.0) * 100.0)

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Return Distribution (%)",
            "Sharpe Ratio Distribution",
            "Sample Equity Paths",
            "Maximum Drawdown Distribution (%)",
        ),
        specs=[
            [{"type": "histogram"}, {"type": "histogram"}],
            [{"type": "scatter"}, {"type": "histogram"}],
        ],
    )

    # 1. Return distribution
    if len(mc_returns) > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_returns,
                name="MC Returns",
                nbinsx=40,
                marker_color="#00e5ff",
                showlegend=False,
            ),
            row=1,
            col=1,
        )
    fig.add_vline(
        x=orig_return,
        line_dash="dash",
        line_color="#ff1744",
        annotation_text=f"Ref: {orig_return:.2f}%",
        row=1,
        col=1,
    )

    # 2. Sharpe distribution
    if len(mc_sharpes) > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_sharpes,
                name="MC Sharpe",
                nbinsx=40,
                marker_color="#00e676",
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.add_vline(
        x=orig_sharpe,
        line_dash="dash",
        line_color="#ff1744",
        annotation_text=f"Ref: {orig_sharpe:.2f}",
        row=1,
        col=2,
    )

    # 3. Sample equity paths
    if equity_paths is not None and len(equity_paths) > 0:
        for equity in equity_paths[:60]:
            fig.add_trace(
                go.Scatter(
                    y=equity,
                    mode="lines",
                    line=dict(color="rgba(100, 149, 237, 0.25)", width=0.8),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=2,
                col=1,
            )
        median_eq = np.median(equity_paths, axis=0) if isinstance(equity_paths, np.ndarray) else None
        if median_eq is not None:
            fig.add_trace(
                go.Scatter(
                    y=median_eq,
                    mode="lines",
                    name="Median Path",
                    line=dict(color="#ffd600", width=2.5),
                ),
                row=2,
                col=1,
            )

    # 4. Max Drawdown distribution
    if len(mc_max_dds) > 0:
        fig.add_trace(
            go.Histogram(
                x=mc_max_dds,
                name="MC Max DD",
                nbinsx=40,
                marker_color="#ff5252",
                showlegend=False,
            ),
            row=2,
            col=2,
        )
    fig.add_vline(
        x=orig_maxdd,
        line_dash="dash",
        line_color="#ff1744",
        annotation_text=f"Ref: {orig_maxdd:.2f}%",
        row=2,
        col=2,
    )

    p_val = mc_results.get("empirical_p_value")
    title_suffix = f" (p-value = {p_val:.4f})" if p_val is not None else ""
    fig.update_layout(
        title_text=f"Stationary Block-Bootstrap Monte Carlo{title_suffix}",
        template="plotly_dark",
        height=850,
    )
    return fig


def plot_survival_calibration(
    var_frontier: List[Dict[str, Any]],
    equity_paths_dict: Dict[str, pd.Series],
    survival_exposure: float = 0.1232,
    production_exposure: float = 0.115,
    survival_limit: float = 0.05,
    trailing_barrier: float = 0.10,
    initial_capital: float = 50000.0,
) -> go.Figure:
    """
    Interactive 2-Panel Plotly version of the Survival Calibration Chart.
    Panel 1: VaR_0.99(MaxDD) vs Gross Exposure Scale (bisection boundary).
    Panel 2: Hourly bracketed equity curves with HyroTrader trailing drawdown barrier.
    """
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "<b>Drawdown VaR vs Gross Exposure (Stationary Block Bootstrap)</b>",
            "<b>Hourly Bracketed Equity vs Prop Barrier Limit</b>",
        ),
        horizontal_spacing=0.08,
    )

    # 1. Frontier curves
    scales = [row["gross_exposure_scale"] for row in var_frontier]
    var99 = [row["var_99_max_dd"] * 100.0 for row in var_frontier]
    var95 = [row["var_95_max_dd"] * 100.0 for row in var_frontier]

    fig.add_trace(
        go.Scatter(
            x=scales,
            y=var99,
            mode="lines+markers",
            name="VaR<sub>0.99</sub>(MaxDD)",
            line=dict(color="#00b0ff", width=2.5),
            marker=dict(size=8),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=scales,
            y=var95,
            mode="lines+markers",
            name="VaR<sub>0.95</sub>(MaxDD)",
            line=dict(color="#ff9100", width=2.0),
            marker=dict(size=7),
        ),
        row=1,
        col=1,
    )

    # Risk limits
    fig.add_hline(
        y=survival_limit * 100.0,
        line_dash="dash",
        line_color="#ff1744",
        annotation_text=f"{survival_limit * 100:.1f}% Survival Limit",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=survival_exposure,
        line_dash="dot",
        line_color="#00e676",
        annotation_text=f"g* = {survival_exposure:.4f}",
        row=1,
        col=1,
    )
    fig.add_vline(
        x=production_exposure,
        line_dash="dashdot",
        line_color="#787b86",
        annotation_text=f"Prod g = {production_exposure:.3f}",
        row=1,
        col=1,
    )

    # 2. Equity paths
    palette = ["#00b0ff", "#ffd600", "#00e676", "#b388ff"]
    for idx, (label, eq_series) in enumerate(equity_paths_dict.items()):
        fig.add_trace(
            go.Scatter(
                x=eq_series.index,
                y=eq_series.values,
                name=label,
                line=dict(color=palette[idx % len(palette)], width=1.8),
            ),
            row=1,
            col=2,
        )

    # Trailing barrier floor
    trailing_floor = initial_capital * (1.0 - trailing_barrier)
    fig.add_hline(
        y=trailing_floor,
        line_dash="dash",
        line_color="#ff1744",
        annotation_text=f"Prop Floor (${trailing_floor:,.0f})",
        row=1,
        col=2,
    )

    fig.update_layout(
        title="<b>Institutional Survival Calibration & Barrier Risk Frontier</b>",
        template="plotly_dark",
        height=550,
    )
    fig.update_xaxes(title_text="Gross Exposure Scale g", row=1, col=1)
    fig.update_yaxes(title_text="MaxDD Severity (%)", row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=2)
    fig.update_yaxes(title_text="Account Equity ($)", row=1, col=2)

    return fig


def plot_prop_firm_dashboard(
    portfolio: Any,
    benchmark_series: Optional[pd.Series] = None,
    scaled_allocations: Optional[pd.DataFrame] = None,
    initial_capital: float = 50000.0,
    max_drawdown_limit: float = 0.10,
    daily_loss_limit: float = 0.05,
    profit_target: float = 0.08,
) -> go.Figure:
    """
    Generate interactive 4-row Prop Firm Compliance & Allocation Dashboard in Plotly.
    Row 1: Cumulative Equity vs Benchmark & Profit Target
    Row 2: Underwater Drawdown vs Max Drawdown Limit
    Row 3: Daily Returns vs Daily Loss Limit
    Row 4: Dynamic Cross-Sectional Allocations Over Time
    """
    equity = portfolio.value()
    daily_returns = equity.pct_change().dropna()
    drawdown = (equity - equity.cummax()) / equity.cummax() * 100.0

    fig = make_subplots(
        rows=4,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=[
            "<b>Capital Growth vs Profit Target</b>",
            f"<b>Underwater Drawdown vs Barrier (-{max_drawdown_limit*100:.1f}%)</b>",
            f"<b>Daily Returns vs Daily Loss Limit (-{daily_loss_limit*100:.1f}%)</b>",
            "<b>Dynamic Cross-Sectional Asset Allocations</b>",
        ],
        row_heights=[0.35, 0.20, 0.20, 0.25],
    )

    # Row 1: Equity
    if benchmark_series is not None:
        norm_bench = (benchmark_series / benchmark_series.iloc[0]) * initial_capital
        fig.add_trace(
            go.Scatter(
                x=norm_bench.index,
                y=norm_bench.values,
                name="Benchmark (Hold)",
                line=dict(color="#f7931a", width=1.5, dash="dot"),
                opacity=0.5,
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            name="Strategy Equity",
            line=dict(color="#00e676", width=2.5),
            fill="tonexty",
            fillcolor="rgba(0, 230, 118, 0.08)",
        ),
        row=1, col=1,
    )

    target_val = initial_capital * (1.0 + profit_target)
    fig.add_hline(
        y=target_val,
        line_dash="dash",
        line_color="#00e5ff",
        annotation_text=f"Target (+{profit_target*100:.0f}%: ${target_val:,.0f})",
        row=1, col=1,
    )

    # Row 2: Drawdown
    fig.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            name="Strategy Drawdown",
            line=dict(color="#ef5350", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(239, 83, 80, 0.2)",
        ),
        row=2, col=1,
    )
    fig.add_hline(
        y=-max_drawdown_limit * 100.0,
        line_dash="solid",
        line_color="#ff1744",
        annotation_text=f"Barrier (-{max_drawdown_limit*100:.1f}%)",
        row=2, col=1,
    )

    # Row 3: Daily Returns
    ret_pct = daily_returns * 100.0
    bar_colors = ["#00e676" if r >= 0 else "#ef5350" for r in ret_pct.values]
    fig.add_trace(
        go.Bar(
            x=daily_returns.index,
            y=ret_pct.values,
            name="Daily Return (%)",
            marker_color=bar_colors,
        ),
        row=3, col=1,
    )
    fig.add_hline(
        y=-daily_loss_limit * 100.0,
        line_dash="dash",
        line_color="#ff9100",
        annotation_text=f"Daily Limit (-{daily_loss_limit*100:.1f}%)",
        row=3, col=1,
    )

    # Row 4: Allocations
    if scaled_allocations is not None:
        palette = [
            "#f7931a", "#627eea", "#14f195", "#c2a633", "#e84142",
            "#9c27b0", "#375bd2", "#f3ba2f", "#0033ad", "#2dd8a7"
        ]
        for idx, col in enumerate(scaled_allocations.columns):
            alloc_pct = scaled_allocations[col] * 100.0
            fig.add_trace(
                go.Scatter(
                    x=scaled_allocations.index,
                    y=alloc_pct.values,
                    name=col.replace("USDT", ""),
                    stackgroup="allocations",
                    line=dict(width=0.5, color=palette[idx % len(palette)]),
                ),
                row=4, col=1,
            )

    fig.update_layout(
        title="<b>Prop Firm Multi-Factor Compliance & Allocation Dashboard</b>",
        template="plotly_dark",
        height=1000,
        showlegend=True,
    )
    return fig


def _create_optimization_comparison(
    results: Dict[str, Any], strategy_name: str
) -> go.Figure:
    """Creates a bar chart comparing Default vs Optimized metrics."""
    # Logic corrected to handle potential multiple tickers, here we take the average or first valid set
    default_stats = _extract_stats_aggregate(results, "default_backtest")
    optimized_stats = _extract_stats_aggregate(results, "full_backtest")

    if default_stats is None or optimized_stats is None:
        fig = go.Figure()
        fig.add_annotation(text="Insufficient data for comparison", showarrow=False)
        return fig

    metrics_map = {
        "Total Return [%]": "Total Return (%)",
        "Sharpe Ratio": "Sharpe Ratio",
        "Max Drawdown [%]": "Max Drawdown (%)",
        "Win Rate [%]": "Win Rate (%)",
        "Total Trades": "Total Trades",
    }

    metrics_names = list(metrics_map.values())

    # Helper to safely extract and format values
    def get_vals(stats):
        vals = []
        for key in metrics_map.keys():
            val = stats.get(key, 0)
            vals.append(float(val) if val is not None else 0.0)
        return vals

    default_values = get_vals(default_stats)
    optimized_values = get_vals(optimized_stats)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Default Parameters",
            x=metrics_names,
            y=default_values,
            marker_color="lightblue",
            opacity=0.7,
        )
    )
    fig.add_trace(
        go.Bar(
            name="Optimized Parameters",
            x=metrics_names,
            y=optimized_values,
            marker_color="red",
            opacity=0.7,
        )
    )

    fig.update_layout(
        title=f"{strategy_name}: Optimization Impact",
        xaxis_title="Metrics",
        yaxis_title="Values",
        barmode="group",
        template="plotly_dark",
    )
    return fig


def _plot_single_asset_walkforward(wf_results: Dict[str, Any]) -> go.Figure:
    """Walk-forward analysis for a single asset."""
    windows = wf_results["windows"]

    window_nums = [w["window"] for w in windows]
    train_sharpes = [w.get("train_sharpe", 0) for w in windows]
    test_sharpes = [w.get("test_sharpe", 0) for w in windows]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Sharpe by Window",
            "Train vs Test Sharpe",
            "Performance Degradation",
            "Window Summary",
        ],
    )

    # Traces
    fig.add_trace(
        go.Scatter(
            x=window_nums, y=train_sharpes, mode="lines+markers", name="Train Sharpe"
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=window_nums, y=test_sharpes, mode="lines+markers", name="Test Sharpe"
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=train_sharpes, y=test_sharpes, mode="markers", name="Sharpe Correlation"
        ),
        row=1,
        col=2,
    )

    # Diagonal reference line
    if train_sharpes and test_sharpes:
        min_val = min(min(train_sharpes), min(test_sharpes))
        max_val = max(max(train_sharpes), max(test_sharpes))
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode="lines",
                line={"dash": "dash", "color": "gray"},
                name="Perfect Correlation",
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    # Degradation
    degradation = [test - train for train, test in zip(train_sharpes, test_sharpes)]
    fig.add_trace(
        go.Scatter(
            x=window_nums,
            y=degradation,
            mode="lines+markers",
            name="Performance Degradation",
        ),
        row=2,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=min(window_nums),
        x1=max(window_nums),
        y0=0,
        y1=0,
        line={"dash": "dash", "color": "gray"},
        xref="x4",
        yref="y4",
        row=2,
        col=1,
    )

    fig.update_layout(
        title_text="Walk-Forward Analysis (Single Asset)", template="plotly_dark"
    )
    return fig


def _plot_multi_asset_walkforward(wf_results: Dict[str, Any]) -> go.Figure:
    """Walk-forward analysis for multiple assets."""
    windows = wf_results["windows"]
    first_window = windows[0]
    asset_names = list(first_window.get("asset_results", {}).keys())

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "Train Returns by Asset (%)",
            "Test Returns by Asset (%)",
            "Train vs Test Comparison",
            "Asset Performance Ranking",
        ),
    )
    window_nums = [w["window"] for w in windows]
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]

    for i, asset in enumerate(asset_names):
        color = colors[i % len(colors)]
        train_returns = [
            w.get("asset_results", {}).get(asset, {}).get("train_return", 0)
            for w in windows
        ]
        test_returns = [
            w.get("asset_results", {}).get(asset, {}).get("test_return", 0)
            for w in windows
        ]

        fig.add_trace(
            go.Scatter(
                x=window_nums,
                y=train_returns,
                mode="lines+markers",
                name=f"{asset} Train",
                line={"color": color, "width": 2},
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=window_nums,
                y=test_returns,
                mode="lines+markers",
                name=f"{asset} Test",
                line={"color": color, "width": 2, "dash": "dash"},
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=train_returns,
                y=test_returns,
                mode="markers",
                name=f"{asset}",
                marker={"color": color, "size": 8},
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    # Asset ranking (Final window)
    final_window = windows[-1]
    asset_performance = [
        (
            asset,
            final_window.get("asset_results", {}).get(asset, {}).get("test_return", 0),
        )
        for asset in asset_names
    ]
    asset_performance.sort(key=lambda x: x[1], reverse=True)
    assets_sorted, returns_sorted = zip(*asset_performance)

    fig.add_trace(
        go.Bar(
            x=list(assets_sorted), y=list(returns_sorted), name="Final Test Returns"
        ),
        row=2,
        col=2,
    )
    fig.update_layout(
        title_text="Multi-Asset Walk-Forward Analysis",
        template="plotly_dark",
        showlegend=True,
    )
    return fig


# --- Helpers & Data Extraction ---


def _extract_portfolios_from_results(results: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts portfolios into a flat dictionary with unique names."""
    portfolios = {}

    # Determine if we have both default and optimized (real optimization occurred)
    has_default = "default_backtest" in results
    has_optimized = "full_backtest" in results
    both_present = has_default and has_optimized

    # Only add suffix if we have both to compare
    keys_to_check = [
        ("default_backtest", "_default" if both_present else ""),
        ("full_backtest", "_optimized" if both_present else ""),
    ]

    for key, suffix in keys_to_check:
        if key in results:
            data_dict = results[key]
            # Handle nested structure: Symbol -> Timeframe -> Portfolio
            for symbol, timeframes in data_dict.items():
                for timeframe, portfolio in timeframes.items():
                    # Duck typing check for VectorBT portfolio object
                    if hasattr(portfolio, "stats") and hasattr(portfolio, "plot"):
                        portfolios[f"{symbol}_{timeframe}{suffix}"] = portfolio
    return portfolios


def _extract_stats_aggregate(
    results: Dict[str, Any], key: str
) -> Optional[Dict[str, float]]:
    """
    Extracts stats. If multiple portfolios exist for the key (e.g. multiple assets),
    this logic defaults to the FIRST valid one for now to maintain comparison logic.
    TODO: Implement weighted average aggregation if needed for portfolio of portfolios.
    """
    if key in results:
        for symbol, timeframes in results[key].items():
            for tf, portfolio in timeframes.items():
                if hasattr(portfolio, "stats"):
                    # Fail-fast Note: If .stats() fails, we let it crash here.
                    return portfolio.stats()
    return None


# --- Sub-component builders for Monte Carlo (Modularized) ---


def _add_histogram(fig: go.Figure, returns_data: list, statistics: dict) -> None:
    fig.add_trace(
        go.Histogram(
            x=returns_data, nbinsx=30, name="MC Returns", marker_color="lightblue"
        ),
        row=1,
        col=1,
    )

    if actual_return := statistics.get("actual_return"):
        fig.add_vline(
            x=actual_return,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Strategy: {actual_return:.2f}%",
            row=1,
            col=1,
        )


def _add_parameter_sensitivity(fig: go.Figure, simulations: list) -> None:
    """Adds parameter sensitivity bar chart and heatmap."""
    # Logic extracted to keep main function clean
    param_data = _extract_parameter_data(simulations)
    if not param_data:
        return

    param_names = [n for n in param_data.keys() if n != "returns"]
    returns = pd.Series(param_data["returns"], dtype=float)
    if not param_names or returns.empty:
        return

    # Correlation Analysis
    scores = []
    for name in param_names:
        vals = pd.Series(param_data[name])
        mask = ~(vals.isna() | returns.isna())
        if mask.sum() >= 3:
            # We allow correlation calculation to fail silently (math errors)
            # but structure errors will crash
            try:
                corr = float(returns[mask].corr(vals[mask], method="spearman"))
                scores.append((name, abs(corr)))
            except ValueError:
                continue

    if not scores:
        return

    scores.sort(key=lambda x: x[1], reverse=True)
    names, vals = zip(*scores)

    fig.add_trace(
        go.Bar(
            x=[str(n) for n in names],
            y=list(vals),
            marker_color="cornflowerblue",
            name="Param Importance",
        ),
        row=1,
        col=2,
    )

    # Simple Heatmap for top 2 params
    varying = [
        n
        for n in param_names
        if len(set(v for v in param_data[n] if v is not None)) > 1
    ]
    if len(varying) == 2:
        _add_heatmap(fig, varying, param_data, returns)


def _add_heatmap(
    fig: go.Figure, varying_params: list, param_data: dict, returns: pd.Series
):
    x_param, y_param = varying_params
    x_vals, y_vals = pd.Series(param_data[x_param]), pd.Series(param_data[y_param])

    mask = ~(x_vals.isna() | y_vals.isna() | returns.isna())
    if mask.sum() < 4:
        return

    df = pd.DataFrame(
        {
            "x": x_vals[mask].values,
            "y": y_vals[mask].values,
            "ret": returns[mask].values,
        }
    )

    # Simple binning
    df["xb"] = df["x"].astype(str)
    df["yb"] = df["y"].astype(str)

    try:
        piv_pivot = (
            df.groupby(["yb", "xb"])["ret"]
            .mean()
            .reset_index()
            .pivot(index="yb", columns="xb", values="ret")
        )
        fig.add_trace(
            go.Heatmap(
                z=piv_pivot.values,
                x=[str(c) for c in piv_pivot.columns],
                y=[str(i) for i in piv_pivot.index],
                colorscale="RdYlGn",
                colorbar=dict(title="Mean Return", x=1.1),
                name="Heatmap",
            ),
            row=1,
            col=2,
        )
    except Exception:
        # Pivot failures are data-dependent and acceptable to skip in visualization
        pass


def _extract_parameter_data(simulations: list) -> Optional[dict]:
    if not simulations:
        return None
    first_sim = next(
        (s for s in simulations if isinstance(s, dict) and "parameters" in s), None
    )
    if not first_sim:
        return None

    param_names = list(first_sim.get("parameters", {}).keys())
    if not param_names:
        return None

    param_data = {name: [] for name in param_names}
    param_data["returns"] = []

    for sim in simulations:
        if "total_return" not in sim:
            continue
        params = sim.get("parameters", {})
        for name in param_names:
            param_data[name].append(params.get(name))
        param_data["returns"].append(sim["total_return"])

    return param_data


def _add_simulation_paths(
    fig: go.Figure, simulations: list, mc_results: Dict[str, Any]
) -> None:
    path_matrix = mc_results.get("path_matrix")
    if path_matrix is None or path_matrix.size == 0:
        return

    T, N = path_matrix.shape
    time_axis = list(range(T))

    # Plot subset of paths
    max_paths = min(50, N)
    step = max(1, N // max_paths)

    for i in range(0, N, step)[:max_paths]:
        path_values = path_matrix[:, i]
        fig.add_trace(
            go.Scatter(
                x=time_axis,
                y=path_values,
                mode="lines",
                line={"color": "rgba(100,149,237,0.15)", "width": 1},
                showlegend=False,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )

    # Median Path
    median_path = np.nanmedian(path_matrix, axis=1)
    fig.add_trace(
        go.Scatter(
            x=time_axis,
            y=median_path,
            mode="lines",
            name="Median Path",
            line={"color": "orange", "width": 3},
        ),
        row=2,
        col=1,
    )


def _add_mc_comparison(fig: go.Figure, statistics: dict) -> None:
    mean_random = statistics.get("mean_return", 0.0)
    actual_return = statistics.get("actual_return", 0.0)

    categories = ["Random Mean", "Strategy"]
    values = [mean_random, actual_return]
    colors = ["lightgray", "red"]

    fig.add_trace(
        go.Bar(x=categories, y=values, marker_color=colors, name="Perf Comparison"),
        row=2,
        col=2,
    )


def plot_heatmap(
    results_df: pd.DataFrame,
    x_col: str,
    y_col: str,
    metric: str = "Calmar Ratio",
) -> go.Figure:
    """Build a 2-D parameter-surface heatmap from an optimization results table.

    Args:
        results_df: Table with parameter columns and a metric column (e.g. the
            stats_df returned by optimization.grid_search.analyze_optimization).
        x_col: Column for the X axis (a swept parameter).
        y_col: Column for the Y axis (a swept parameter).
        metric: Value column to visualize.

    Returns:
        A Plotly figure; the caller decides whether to render or save it.
    """
    if x_col not in results_df.columns or y_col not in results_df.columns:
        raise ValueError(
            f"Heatmap columns '{x_col}'/'{y_col}' not in results. "
            f"Available: {results_df.columns.tolist()}"
        )
    if metric not in results_df.columns:
        raise ValueError(f"Metric '{metric}' not in results columns.")

    pivot = results_df.pivot(index=y_col, columns=x_col, values=metric)

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns,
            y=pivot.index,
            colorscale="Viridis",
            colorbar=dict(title=metric),
        )
    )
    fig.update_layout(
        title=f"Optimization Heatmap: {metric} ({y_col} vs {x_col})",
        xaxis_title=x_col,
        yaxis_title=y_col,
        template="plotly_dark",
        height=600,
    )
    return fig


def plot_comprehensive_analysis(
    portfolios: Dict[str, Any],
    strategy_name: str,
    mc_results=None,
    wf_results=None,
    default_portfolios: Optional[Dict[str, Any]] = None,
) -> None:
    """Compatibility wrapper for old main.py calls."""
    results = {}

    # Reconstruct the results dict expected by create_visualizations
    # We treat the input portfolios as 'full_backtest' (optimized)

    # We need to convert flat {'sym_tf': pf} to {'sym': {'tf': pf}}
    # Since we don't know the exact split, we'll use the key as symbol and '1h' as timeframe
    # This is a hack but sufficient for visualization which iterates over them
    def _structure(flat: Dict[str, Any]) -> Dict[str, Any]:
        structured: Dict[str, Any] = {}
        for key, pf in flat.items():
            structured.setdefault(key, {})["1h"] = pf
        return structured

    results["full_backtest"] = _structure(portfolios)

    # When the caller also supplies the pre-optimization portfolios, the
    # default-vs-optimized comparison chart becomes available.
    if default_portfolios:
        results["default_backtest"] = _structure(default_portfolios)

    if mc_results:
        results["monte_carlo"] = mc_results
    if wf_results:
        results["walkforward"] = wf_results

    figures = create_visualizations(results, strategy_name)
    render_figures(figures)
