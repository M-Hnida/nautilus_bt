#!/usr/bin/env python3
"""
Visualization Utilities for Trading Strategy Signals, Positions & Indicators
=============================================================================
Provides industry-grade Plotly visual overlays:
1. Individual trade threads ("fils") connecting entry and exit with distinct palettes.
2. Projected Take-Profit (TP) and Stop-Loss (SL) level boundary lines per trade.
3. Interactive hover tooltips with complete trade telemetry (PnL, duration, R:R).
4. Multi-indicator overlays (EMA, Bands, MAs) and dedicated subplots (Funding, RSI, Entropy).
"""

from dataclasses import dataclass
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

DEFAULT_TP_COLOR: str = "#00E396"
DEFAULT_SL_COLOR: str = "#FF4560"
DEFAULT_CONNECTOR_WIDTH: int = 2
DEFAULT_TP_SL_WIDTH: int = 1


@dataclass
class PlotSettings:
    """Configuration settings for trade signals, TP/SL lines, and indicators."""
    show_trade_threads: bool = True
    differentiate_trades: bool = False
    show_tp_sl: bool = False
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
    symbol: Optional[str] = None,
    row: int = 1,
    col: int = 1,
    max_trades: Optional[int] = None,
    **kwargs: Any,
) -> go.Figure:
    """
    Add profit/loss colored connector lines ('fils') between trade entry and exit points,
    with distinct per-position coloring, rich telemetry tooltips, and projected TP/SL levels.

    Args:
        portfolio: VectorBT Portfolio backtest instance
        fig: Existing Plotly figure
        settings: Optional PlotSettings instance for complete visual customization
        symbol: Optional symbol filter for multi-asset portfolios
        row: Subplot row index (1-indexed)
        col: Subplot col index (1-indexed)
        max_trades: Optional max trades to render
        **kwargs: Fallback parameters passed for backwards compatibility

    Returns:
        Enhanced Plotly figure with interactive trade threads and TP/SL levels
    """
    if settings is None:
        settings = PlotSettings(
            show_trade_threads=kwargs.get("show_trade_threads", True),
            differentiate_trades=kwargs.get("differentiate_trades", False),
            show_tp_sl=kwargs.get("show_tp_sl", False),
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

    # Asset/symbol filtering
    target_col_idx: Optional[int] = None
    if symbol is not None and isinstance(close_prices, pd.DataFrame):
        if symbol in close_prices.columns:
            target_col_idx = int(close_prices.columns.get_loc(symbol))
            trades_df = trades_df[trades_df["col"] == target_col_idx].reset_index(drop=True)
    elif isinstance(close_prices, pd.DataFrame) and len(close_prices.columns) > 1:
        if "col" in trades_df.columns and not trades_df.empty:
            top_col = trades_df["col"].value_counts().index[0]
            target_col_idx = int(top_col)
            trades_df = trades_df[trades_df["col"] == target_col_idx].reset_index(drop=True)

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

    if max_trades is not None and len(trades_df) > max_trades:
        trades_df = trades_df.iloc[-max_trades:].reset_index(drop=True)

    # Auto-detect portfolio TP/SL if not explicitly provided
    tp_stop = settings.default_tp_stop
    sl_stop = settings.default_sl_stop
    if tp_stop is None and hasattr(portfolio, "tp_stop") and portfolio.tp_stop is not None:
        tp_stop = float(portfolio.tp_stop)
    if sl_stop is None and hasattr(portfolio, "sl_stop") and portfolio.sl_stop is not None:
        sl_stop = float(portfolio.sl_stop)

    # Check whether fig has subplots or is a standalone figure
    grid_kwargs = {"row": row, "col": col} if hasattr(fig, "_grid_ref") and fig._grid_ref is not None else {}

    # --- Group trades by position_id so each position renders as:
    #       ONE entry marker  (first entry bar of the position)
    #       ONE exit marker   (final full-exit bar)
    #       ONE connector     (entry bar → exit bar, horizontal thread at entry price)
    # This eliminates the "fan of lines from one entry to many exits" visual artefact.

    # Check for parent_id (VectorBT default for trade parent order) or position_id
    pos_id_col = "parent_id" if "parent_id" in trades_df.columns else ("position_id" if "position_id" in trades_df.columns else None)

    if pos_id_col is not None:
        groups = trades_df.groupby(pos_id_col, sort=False)
    else:
        # Fallback: treat every trade record as its own position
        trades_df = trades_df.copy()
        trades_df["_pos_id_fallback"] = trades_df.index
        groups = trades_df.groupby("_pos_id_fallback", sort=False)

    win_x: List[Any] = []
    win_y: List[float] = []
    win_text: List[str] = []

    loss_x: List[Any] = []
    loss_y: List[float] = []
    loss_text: List[str] = []

    long_entries: List[Tuple[Any, float, str]] = []
    short_entries: List[Tuple[Any, float, str]] = []
    exits_data: List[Tuple[Any, float, str, str]] = []

    profit_idx = 0
    loss_idx = 0
    pos_number = 0

    for position_id, grp in groups:
        pos_number += 1

        # First entry bar / last exit bar for this position
        first_row = grp.loc[grp["entry_idx"].idxmin()]
        last_row = grp.loc[grp["exit_idx"].idxmax()]

        entry_idx = int(first_row["entry_idx"])
        exit_idx = int(last_row["exit_idx"])

        # Resolve asset name & bar prices (snapped to chart close, never fill price)
        col_name = symbol or "Asset"
        if isinstance(close_prices, pd.DataFrame):
            c_idx = int(first_row.get("col", 0))
            col_name = str(close_prices.columns[c_idx])
            chart_entry_px = float(close_prices.iloc[entry_idx, c_idx])
            chart_exit_px = float(close_prices.iloc[exit_idx, c_idx])
        else:
            chart_entry_px = float(close_prices.iloc[entry_idx])
            chart_exit_px = float(close_prices.iloc[exit_idx])

        entry_date = wrapper.index[entry_idx]
        exit_date = wrapper.index[exit_idx]

        # Direction (use first sub-trade record)
        direction_val = first_row.get("direction", 0)
        is_long = (direction_val == 0) if "direction" in first_row.index else True
        direction_str = "LONG" if is_long else "SHORT"

        # Aggregate metrics across all sub-trades in this position
        net_pnl = float(grp["pnl"].sum()) if "pnl" in grp.columns else 0.0
        total_size = float(grp["size"].sum()) if "size" in grp.columns else 0.0
        total_entry_fees = float(grp["entry_fees"].sum()) if "entry_fees" in grp.columns else 0.0
        total_exit_fees = float(grp["exit_fees"].sum()) if "exit_fees" in grp.columns else 0.0
        total_fees = total_entry_fees + total_exit_fees
        n_sub = len(grp)
        duration_bars = exit_idx - entry_idx
        is_profit = net_pnl > 0

        # Avg fill prices for hover context
        fill_entry_px = float(first_row.get("entry_price", chart_entry_px))
        fill_exit_px = float(last_row.get("exit_price", chart_exit_px))
        pnl_pct = (net_pnl / (total_size * fill_entry_px) * 100.0) if (total_size * fill_entry_px) != 0 else 0.0

        # Outcome tag
        outcome_tag = "Signal Exit"
        if tp_stop is not None:
            if (is_long and fill_exit_px >= fill_entry_px * (1.0 + tp_stop * 0.99)) or \
               (not is_long and fill_exit_px <= fill_entry_px * (1.0 - tp_stop * 0.99)):
                outcome_tag = "Take-Profit Hit 🎯"
        if sl_stop is not None:
            if (is_long and fill_exit_px <= fill_entry_px * (1.0 - sl_stop * 1.01)) or \
               (not is_long and fill_exit_px >= fill_entry_px * (1.0 + sl_stop * 1.01)):
                outcome_tag = "Stop-Loss Hit 🛑"

        # Connector hover
        thread_hover = (
            f"<b>Position #{position_id} ({direction_str} {col_name})</b><br>"
            f"Sub-trades: {n_sub}<br>"
            f"Total Qty:  {total_size:,.4f} units (~${total_size * fill_entry_px:,.2f})<br>"
            f"Entry: {entry_date.strftime('%Y-%m-%d %H:%M')} @ ${chart_entry_px:,.2f}<br>"
            f"Exit:  {exit_date.strftime('%Y-%m-%d %H:%M')} @ ${chart_exit_px:,.2f}<br>"
            f"Net PnL: {'+' if net_pnl > 0 else ''}${net_pnl:,.2f} ({pnl_pct:+.2f}%)<br>"
            f"Total Fees: ${total_fees:,.2f}<br>"
            f"Duration: {duration_bars} bars<br>"
            f"Outcome: {outcome_tag}"
        )

        # Connector: horizontal thread at ENTRY price level (entry_date → exit_date)
        # This visually shows how long the position was held without ever going into the void.
        if settings.show_trade_threads:
            if settings.differentiate_trades and len(groups) <= 50:
                thread_color = PROFIT_PALETTE[profit_idx % len(PROFIT_PALETTE)] if is_profit else LOSS_PALETTE[loss_idx % len(LOSS_PALETTE)]
                if is_profit:
                    profit_idx += 1
                else:
                    loss_idx += 1
                fig.add_trace(
                    go.Scatter(
                        x=[entry_date, exit_date],
                        y=[chart_entry_px, chart_entry_px],
                        mode="lines",
                        line=dict(color=thread_color, width=settings.thread_line_width),
                        name=f"Position #{position_id} ({direction_str})",
                        hoverinfo="text",
                        hovertext=thread_hover,
                        showlegend=False,
                    ),
                    **grid_kwargs,
                )
            else:
                if is_profit:
                    win_x.extend([entry_date, exit_date, None])
                    win_y.extend([chart_entry_px, chart_entry_px, None])
                    win_text.extend([thread_hover, thread_hover, None])
                else:
                    loss_x.extend([entry_date, exit_date, None])
                    loss_y.extend([chart_entry_px, chart_entry_px, None])
                    loss_text.extend([thread_hover, thread_hover, None])

        # TP / SL projections if enabled
        if settings.show_tp_sl and (tp_stop is not None or sl_stop is not None):
            tp_price = chart_entry_px * (1.0 + tp_stop if is_long else 1.0 - tp_stop) if tp_stop is not None else None
            sl_price = chart_entry_px * (1.0 - sl_stop if is_long else 1.0 + sl_stop) if sl_stop is not None else None
            if tp_price is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[entry_date, exit_date],
                        y=[tp_price, tp_price],
                        mode="lines",
                        line=dict(color=settings.tp_color, width=settings.tp_sl_line_width, dash="dot"),
                        name="TP Level",
                        hoverinfo="text",
                        hovertext=f"Pos #{position_id} TP: ${tp_price:,.2f}",
                        showlegend=False,
                    ),
                    **grid_kwargs,
                )
            if sl_price is not None:
                fig.add_trace(
                    go.Scatter(
                        x=[entry_date, exit_date],
                        y=[sl_price, sl_price],
                        mode="lines",
                        line=dict(color=settings.sl_color, width=settings.tp_sl_line_width, dash="dot"),
                        name="SL Level",
                        hoverinfo="text",
                        hovertext=f"Pos #{position_id} SL: ${sl_price:,.2f}",
                        showlegend=False,
                    ),
                    **grid_kwargs,
                )

        # Entry marker hover
        entry_marker_hover = (
            f"<b>{direction_str} ENTRY — Position #{position_id}</b><br>"
            f"Asset: {col_name}<br>"
            f"Time:  {entry_date.strftime('%Y-%m-%d %H:%M')}<br>"
            f"Bar Price:  ${chart_entry_px:,.2f}<br>"
            f"Fill Price: ${fill_entry_px:,.2f}<br>"
            f"Total Qty:  {total_size:,.4f} units (~${total_size * fill_entry_px:,.2f})<br>"
            f"Entry Fees: ${total_entry_fees:,.2f}"
        )
        if is_long:
            long_entries.append((entry_date, chart_entry_px, entry_marker_hover))
        else:
            short_entries.append((entry_date, chart_entry_px, entry_marker_hover))

        # Exit marker hover (aggregated across all sub-trades)
        exit_marker_hover = (
            f"<b>EXIT — Position #{position_id} ({direction_str} {col_name})</b><br>"
            f"Time:  {exit_date.strftime('%Y-%m-%d %H:%M')}<br>"
            f"Bar Price:  ${chart_exit_px:,.2f}<br>"
            f"Fill Price: ${fill_exit_px:,.2f}<br>"
            f"Net PnL:    {'+' if net_pnl > 0 else ''}${net_pnl:,.2f} ({pnl_pct:+.2f}%)<br>"
            f"Total Fees: ${total_fees:,.2f} (Entry: ${total_entry_fees:,.2f}, Exit: ${total_exit_fees:,.2f})<br>"
            f"Duration:   {duration_bars} bars | Sub-trades: {n_sub}<br>"
            f"Exit Status: {outcome_tag}"
        )
        exits_data.append((exit_date, chart_exit_px, exit_marker_hover, settings.tp_color if is_profit else settings.sl_color))

    # Add batched thread traces
    if settings.show_trade_threads and not (settings.differentiate_trades and pos_number <= 50):
        if win_x:
            fig.add_trace(
                go.Scatter(
                    x=win_x,
                    y=win_y,
                    mode="lines",
                    line=dict(color=settings.tp_color, width=settings.thread_line_width),
                    name="Winning Positions (Entry → Exit)",
                    hoverinfo="text",
                    hovertext=win_text,
                    legendgroup="win_trades",
                ),
                **grid_kwargs,
            )
        if loss_x:
            fig.add_trace(
                go.Scatter(
                    x=loss_x,
                    y=loss_y,
                    mode="lines",
                    line=dict(color=settings.sl_color, width=settings.thread_line_width),
                    name="Losing Positions (Entry → Exit)",
                    hoverinfo="text",
                    hovertext=loss_text,
                    legendgroup="loss_trades",
                ),
                **grid_kwargs,
            )

    # Add Markers
    if settings.show_markers:
        if long_entries and settings.show_direction:
            lx, ly, ltext = zip(*long_entries)
            fig.add_trace(
                go.Scatter(
                    x=list(lx),
                    y=list(ly),
                    mode="markers",
                    marker=dict(color=settings.tp_color, size=9, symbol="triangle-up", line=dict(width=1, color="white")),
                    name="Long Entries",
                    hoverinfo="text",
                    hovertext=list(ltext),
                    legendgroup="entries_long",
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
                    marker=dict(color=settings.sl_color, size=9, symbol="triangle-down", line=dict(width=1, color="white")),
                    name="Short Entries",
                    hoverinfo="text",
                    hovertext=list(stext),
                    legendgroup="entries_short",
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
                    marker=dict(color=list(ex_colors), size=7, symbol="x", line=dict(width=1.5, color="white")),
                    name="Trade Exits",
                    hoverinfo="text",
                    hovertext=list(ex_texts),
                    legendgroup="exits",
                ),
                **grid_kwargs,
            )

    # Add Indicator Overlays if provided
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
