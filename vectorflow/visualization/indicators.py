#!/usr/bin/env python3
"""
Visualization Utilities for Trading Strategy Signals, Positions & Indicators
=============================================================================
Provides industry-grade Plotly visual overlays:
1. Individual trade threads ("fils") connecting entry and exit with distinct palettes.
2. Projected Take-Profit (TP) and Stop-Loss (SL) level boundary lines per trade.
3. Interactive hover tooltips with complete trade telemetry (PnL, duration, R:R).
4. Multi-indicator overlays (Supertrend, Kalman, MAs) and dedicated subplots (Funding, RSI, Entropy).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# =====================================================================
# Visual Styling Constants & High-Contrast Palettes
# =====================================================================
PROFIT_PALETTE: List[str] = [
    "#00E396",  # Emerald Green
    "#00F5D4",  # Neon Mint
    "#70E000",  # Bright Lime
    "#38B000",  # Deep Spring
    "#00B4D8",  # Cyan Blue
    "#06D6A0",  # Caribbean Green
]

LOSS_PALETTE: List[str] = [
    "#FF4560",  # Vivid Crimson
    "#EF476F",  # Neon Watermelon
    "#FF6B6B",  # Pastel Coral
    "#D90429",  # Intense Red
    "#F72585",  # Neon Magenta
    "#E63946",  # Imperial Scarlet
]

DEFAULT_TP_COLOR: str = "rgba(0, 227, 150, 0.75)"
DEFAULT_SL_COLOR: str = "rgba(255, 69, 96, 0.75)"
DEFAULT_CONNECTOR_WIDTH: int = 2
DEFAULT_TP_SL_WIDTH: int = 1


@dataclass
class PlotSettings:
    """Configuration settings for trade signals, TP/SL lines, and indicators."""
    show_trade_threads: bool = True
    differentiate_trades: bool = True
    show_tp_sl: bool = True
    default_tp_stop: Optional[float] = None
    default_sl_stop: Optional[float] = None
    show_markers: bool = True
    show_direction: bool = True
    thread_line_width: int = DEFAULT_CONNECTOR_WIDTH
    tp_sl_line_width: int = DEFAULT_TP_SL_WIDTH
    tp_color: str = DEFAULT_TP_COLOR
    sl_color: str = DEFAULT_SL_COLOR
    start_date: Optional[Union[str, pd.Timestamp]] = None
    end_date: Optional[Union[str, pd.Timestamp]] = None
    indicators_overlay: Optional[Dict[str, Any]] = None
    indicators_subplots: Optional[Dict[str, Any]] = None


def add_indicator(
    fig: go.Figure,
    data: Union[pd.Series, pd.DataFrame, Any],
    subplot: bool = False,
    row: Optional[int] = None,
    name: Optional[str] = None,
    trace_kwargs: Optional[Dict[str, Any]] = None,
    **plot_kwargs: Any,
) -> go.Figure:
    """Add an indicator series to an existing Plotly figure."""
    if trace_kwargs is None:
        trace_kwargs = {}

    target_row = row if row is not None else (len(fig._grid_ref) + 1 if subplot else 1)
    add_trace_kwargs = {"row": target_row, "col": 1}

    if name and isinstance(data, pd.Series):
        data = data.rename(name)

    if isinstance(data, (pd.Series, pd.DataFrame)):
        data.vbt.plot(
            add_trace_kwargs=add_trace_kwargs,
            trace_kwargs=trace_kwargs,
            fig=fig,
            **plot_kwargs,
        ).update_layout(width=None, height=None)
    elif hasattr(data, "plot") and hasattr(data, "wrapper"):
        data.plot(
            add_trace_kwargs=add_trace_kwargs,
            fig=fig,
            trace_kwargs=trace_kwargs,
            **plot_kwargs,
        ).update_layout(width=None, height=None)
    else:
        # Fallback to direct Scatter trace
        series = pd.Series(data)
        fig.add_trace(
            go.Scatter(
                x=series.index,
                y=series.values,
                name=name or "Indicator",
                mode="lines",
                **trace_kwargs,
            ),
            row=target_row,
            col=1,
        )

    return fig


def add_trade_signals(
    portfolio: Any,
    fig: go.Figure,
    settings: Optional[PlotSettings] = None,
    **kwargs: Any,
) -> go.Figure:
    """
    Add profit/loss colored connector lines ('fils') between trade entry and exit points,
    with distinct per-position coloring, rich telemetry tooltips, and projected TP/SL levels.

    Args:
        portfolio: VectorBT Portfolio backtest instance
        fig: Existing Plotly figure
        settings: Optional PlotSettings instance for complete visual customization
        **kwargs: Fallback parameters passed for backwards compatibility

    Returns:
        Enhanced Plotly figure with interactive trade threads and TP/SL levels
    """
    if settings is None:
        settings = PlotSettings(
            show_trade_threads=kwargs.get("show_trade_threads", True),
            differentiate_trades=kwargs.get("differentiate_trades", True),
            show_tp_sl=kwargs.get("show_tp_sl", True),
            default_tp_stop=kwargs.get("default_tp_stop", kwargs.get("tp_stop", None)),
            default_sl_stop=kwargs.get("default_sl_stop", kwargs.get("sl_stop", None)),
            show_markers=kwargs.get("show_markers", True),
            show_direction=kwargs.get("show_direction", True),
            thread_line_width=kwargs.get("line_width", DEFAULT_CONNECTOR_WIDTH),
            start_date=kwargs.get("start_date", None),
            end_date=kwargs.get("end_date", None),
        )

    wrapper = portfolio.wrapper
    close_prices = portfolio.close
    trades = portfolio.trades.records

    if len(trades) == 0:
        return fig

    trades_df = trades.to_pd() if hasattr(trades, "to_pd") else pd.DataFrame(trades)

    # Date range filtering
    if settings.start_date or settings.end_date:
        mask = pd.Series(True, index=trades_df.index)
        if settings.start_date:
            mask &= wrapper.index[trades_df["entry_idx"]] >= pd.Timestamp(settings.start_date)
        if settings.end_date:
            mask &= wrapper.index[trades_df["exit_idx"]] <= pd.Timestamp(settings.end_date)
        trades_df = trades_df[mask].reset_index(drop=True)

        if len(trades_df) == 0:
            return fig

    # Auto-detect portfolio TP/SL if not explicitly provided
    tp_stop = settings.default_tp_stop
    sl_stop = settings.default_sl_stop
    if tp_stop is None and hasattr(portfolio, "tp_stop") and portfolio.tp_stop is not None:
        tp_stop = float(portfolio.tp_stop)
    if sl_stop is None and hasattr(portfolio, "sl_stop") and portfolio.sl_stop is not None:
        sl_stop = float(portfolio.sl_stop)

    # Check whether fig has subplots or is a standalone figure
    grid_kwargs = {"row": 1, "col": 1} if hasattr(fig, "_grid_ref") and fig._grid_ref is not None else {}

    # Collect marker coordinates
    long_entries: List[Tuple[Any, float, str]] = []
    short_entries: List[Tuple[Any, float, str]] = []
    exits_data: List[Tuple[Any, float, str, str]] = []

    profit_idx = 0
    loss_idx = 0

    for idx in range(len(trades_df)):
        trade = trades_df.iloc[idx]
        entry_idx = int(trade["entry_idx"])
        exit_idx = int(trade["exit_idx"])

        # Resolve prices across DataFrame or Series
        col_name = "Price"
        if isinstance(close_prices, pd.DataFrame):
            col_idx = int(trade.get("col", 0))
            col_name = str(close_prices.columns[col_idx])
            entry_price = float(close_prices.iloc[entry_idx, col_idx])
            exit_price = float(close_prices.iloc[exit_idx, col_idx])
        else:
            entry_price = float(close_prices.iloc[entry_idx])
            exit_price = float(close_prices.iloc[exit_idx])

        entry_date = wrapper.index[entry_idx]
        exit_date = wrapper.index[exit_idx]

        # Trade direction and PnL calculation
        size = float(trade.get("size", 1.0))
        is_long = size > 0 if size != 0 else True
        direction_str = "LONG" if is_long else "SHORT"

        pnl = float(trade.get("pnl", (exit_price - entry_price) if is_long else (entry_price - exit_price)))
        pnl_pct = float(trade.get("return", ((exit_price / entry_price - 1.0) if is_long else (1.0 - exit_price / entry_price)))) * 100.0
        duration_bars = exit_idx - entry_idx

        # Assign differentiated thread color
        is_profit = pnl > 0
        if settings.differentiate_trades:
            if is_profit:
                thread_color = PROFIT_PALETTE[profit_idx % len(PROFIT_PALETTE)]
                profit_idx += 1
            else:
                thread_color = LOSS_PALETTE[loss_idx % len(LOSS_PALETTE)]
                loss_idx += 1
        else:
            thread_color = settings.tp_color if is_profit else settings.sl_color

        # Determine exit outcome tag
        outcome_tag = "Signal Exit"
        if tp_stop is not None:
            if (is_long and exit_price >= entry_price * (1.0 + tp_stop * 0.99)) or \
               (not is_long and exit_price <= entry_price * (1.0 - tp_stop * 0.99)):
                outcome_tag = "Take-Profit Hit 🎯"
        if sl_stop is not None:
            if (is_long and exit_price <= entry_price * (1.0 - sl_stop * 1.01)) or \
               (not is_long and exit_price >= entry_price * (1.0 + sl_stop * 1.01)):
                outcome_tag = "Stop-Loss Hit 🛑"

        # 1. Draw Position Thread ('fil') connecting entry to exit
        if settings.show_trade_threads:
            thread_hover = (
                f"<b>Trade #{idx + 1} ({direction_str} {col_name})</b><br>"
                f"Entry: {entry_date.strftime('%Y-%m-%d %H:%M')} @ ${entry_price:,.2f}<br>"
                f"Exit:  {exit_date.strftime('%Y-%m-%d %H:%M')} @ ${exit_price:,.2f}<br>"
                f"PnL:   {'+' if pnl > 0 else ''}${pnl:,.2f} ({pnl_pct:+.2f}%)<br>"
                f"Bars:  {duration_bars} bars<br>"
                f"Exit:  {outcome_tag}"
            )
            fig.add_trace(
                go.Scatter(
                    x=[entry_date, exit_date],
                    y=[entry_price, exit_price],
                    mode="lines",
                    line=dict(color=thread_color, width=settings.thread_line_width),
                    name=f"Trade #{idx + 1} ({direction_str})",
                    hoverinfo="text",
                    hovertext=thread_hover,
                    legendgroup=f"trade_{idx + 1}",
                    showlegend=False,
                ),
                **grid_kwargs,
            )

        # 2. Draw Projected Take-Profit and Stop-Loss lines
        if settings.show_tp_sl and (tp_stop is not None or sl_stop is not None):
            if is_long:
                tp_price = entry_price * (1.0 + tp_stop) if tp_stop is not None else None
                sl_price = entry_price * (1.0 - sl_stop) if sl_stop is not None else None
            else:
                tp_price = entry_price * (1.0 - tp_stop) if tp_stop is not None else None
                sl_price = entry_price * (1.0 + sl_stop) if sl_stop is not None else None

            # Draw TP boundary line
            if tp_price is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[entry_date, exit_date],
                        y=[tp_price, tp_price],
                        mode="lines",
                        line=dict(color=settings.tp_color, width=settings.tp_sl_line_width, dash="dot"),
                        name=f"T#{idx+1} TP",
                        hoverinfo="text",
                        hovertext=f"Trade #{idx+1} TP Level: ${tp_price:,.2f} (+{tp_stop * 100:.1f}%)",
                        legendgroup=f"trade_{idx + 1}",
                        showlegend=False,
                    ),
                    **grid_kwargs,
                )

            # Draw SL boundary line
            if sl_price is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[entry_date, exit_date],
                        y=[sl_price, sl_price],
                        mode="lines",
                        line=dict(color=settings.sl_color, width=settings.tp_sl_line_width, dash="dot"),
                        name=f"T#{idx+1} SL",
                        hoverinfo="text",
                        hovertext=f"Trade #{idx+1} SL Level: ${sl_price:,.2f} (-{sl_stop * 100:.1f}%)",
                        legendgroup=f"trade_{idx + 1}",
                        showlegend=False,
                    ),
                    **grid_kwargs,
                )

        # Collect marker data
        if is_long:
            long_entries.append((entry_date, entry_price, f"Long Entry #{idx+1}<br>Price: ${entry_price:,.2f}"))
        else:
            short_entries.append((entry_date, entry_price, f"Short Entry #{idx+1}<br>Price: ${entry_price:,.2f}"))

        exit_hover = f"Exit #{idx+1}: ${exit_price:,.2f}<br>PnL: {pnl_pct:+.2f}% ({outcome_tag})"
        exits_data.append((exit_date, exit_price, exit_hover, "#00E396" if is_profit else "#FF4560"))

    # 3. Add Entry & Exit Markers
    if settings.show_markers:
        if long_entries and settings.show_direction:
            lx, ly, ltext = zip(*long_entries)
            fig.add_trace(
                go.Scatter(
                    x=list(lx),
                    y=list(ly),
                    mode="markers",
                    marker=dict(color="#00E396", size=10, symbol="triangle-up", line=dict(width=1, color="white")),
                    name="Long Entries",
                    hoverinfo="text",
                    hovertext=list(ltext),
                ),
                **grid_kwargs,
            )

        if short_entries and settings.show_direction:
            sx, sy, stext = zip(*short_entries)
            fig.add_trace(
                go.Scatter(
                    x=list(sx),
                    y=list(sy),
                    mode="markers",
                    marker=dict(color="#FF4560", size=10, symbol="triangle-down", line=dict(width=1, color="white")),
                    name="Short Entries",
                    hoverinfo="text",
                    hovertext=list(stext),
                ),
                **grid_kwargs,
            )

        if exits_data:
            ex_dates, ex_prices, ex_texts, ex_colors = zip(*exits_data)
            fig.add_trace(
                go.Scatter(
                    x=list(ex_dates),
                    y=list(ex_prices),
                    mode="markers",
                    marker=dict(color=list(ex_colors), size=8, symbol="x", line=dict(width=2, color="white")),
                    name="Trade Exits",
                    hoverinfo="text",
                    hovertext=list(ex_texts),
                ),
                **grid_kwargs,
            )

    # 4. Add Indicator Overlays if provided
    if settings.indicators_overlay:
        for ind_name, ind_series in settings.indicators_overlay.items():
            if isinstance(ind_series, (pd.Series, np.ndarray, list)):
                s = pd.Series(ind_series, index=wrapper.index if len(ind_series) == len(wrapper.index) else None)
                fig.add_trace(
                    go.Scatter(
                        x=s.index,
                        y=s.values,
                        mode="lines",
                        name=ind_name,
                        line=dict(width=1.5),
                    ),
                    **grid_kwargs,
                )

    return fig
