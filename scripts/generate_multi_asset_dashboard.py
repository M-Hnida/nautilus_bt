#!/usr/bin/env python3
"""
Multi-Asset Interactive Trade Dashboard with Asset Dropdown & Thread Toggles
=============================================================================
Creates a clean, institutional Plotly dashboard allowing the user to:
1. Switch between assets (BTC, SOL, XRP, DOGE, AVAX, NEAR, ETH) via a dropdown menu.
2. View clean per-asset Candlesticks with Entry Triangles and Exit Markers.
3. Toggle trade connector lines On / Off to eliminate visual clutter.
4. View Portfolio Equity and Drawdown aligned underneath.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from vectorflow.backtest.runner import BacktestRunner

def build_multi_asset_dashboard(output_path: str = "plots/multi_asset_trade_dashboard.html"):
    runner = BacktestRunner("residual_fip_multi_factor")
    res = runner.run(evaluate_propr=True)
    pf = res.portfolio
    
    closes = pf.close
    val = pf.value()
    equity = val.sum(axis=1) if isinstance(val, pd.DataFrame) else val
    peak = equity.cummax()
    dd = (equity - peak) / peak * 100.0
    
    trades = pf.trades.records
    trades_df = trades.to_pd() if hasattr(trades, "to_pd") else pd.DataFrame(trades)
    
    # Priority assets to include in dropdown
    priority_symbols = ["XRPUSDT", "SOLUSDT", "DOGEUSDT", "BTCUSDT", "ETHUSDT", "AVAXUSDT", "NEARUSDT", "LINKUSDT"]
    available_symbols = [s for s in priority_symbols if s in closes.columns]
    
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.55, 0.25, 0.20],
        subplot_titles=(
            f"{available_symbols[0]} Price & Executions (Select asset from dropdown)",
            "Portfolio Equity ($) [All 26 Assets Combined]",
            "Underwater Drawdown (%)",
        ),
    )
    
    # Bottom panels (always visible across all asset selections)
    fig.add_trace(
        go.Scatter(x=equity.index, y=equity.values, mode="lines", line=dict(color="#00ffcc", width=2), name="Equity ($)"),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=equity.index, y=[23500]*len(equity), mode="lines", line=dict(color="#ff3366", width=1.5, dash="dash"), name="Floor ($23.5k)"),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=equity.index, y=[27500]*len(equity), mode="lines", line=dict(color="#22c55e", width=1.5, dash="dash"), name="Target ($27.5k)"),
        row=2, col=1
    )
    fig.add_trace(
        go.Scatter(x=dd.index, y=dd.values, mode="lines", fill="tozeroy", line=dict(color="#ef4444", width=1.5), fillcolor="rgba(239, 68, 68, 0.2)", name="Drawdown (%)"),
        row=3, col=1
    )
    
    base_traces_count = 4  # traces in rows 2 & 3
    
    # Per-asset traces in row 1
    asset_trace_indices = {}
    current_trace_idx = base_traces_count
    
    for sym_idx, sym in enumerate(available_symbols):
        is_active = (sym_idx == 0)
        col_loc = closes.columns.get_loc(sym)
        sym_close = closes[sym]
        
        # 1. Price line
        fig.add_trace(
            go.Scatter(x=sym_close.index, y=sym_close.values, mode="lines", line=dict(color="#38bdf8", width=1.5), name=f"{sym} Price", visible=is_active),
            row=1, col=1
        )
        
        # Filter trades for this symbol
        sym_trades = trades_df[trades_df["col"] == col_loc].reset_index(drop=True)
        
        long_x, long_y, long_text = [], [], []
        short_x, short_y, short_text = [], [], []
        exit_win_x, exit_win_y, exit_win_text = [], [], []
        exit_loss_x, exit_loss_y, exit_loss_text = [], [], []
        
        win_lines_x, win_lines_y, win_lines_text = [], [], []
        loss_lines_x, loss_lines_y, loss_lines_text = [], [], []
        
        for t_idx in range(len(sym_trades)):
            tr = sym_trades.iloc[t_idx]
            en_idx = int(tr["entry_idx"])
            ex_idx = int(tr["exit_idx"])
            en_date = pf.wrapper.index[en_idx]
            ex_date = pf.wrapper.index[ex_idx]
            en_px = float(tr["entry_price"]) if not pd.isna(tr.get("entry_price")) else float(sym_close.iloc[en_idx])
            ex_px = float(tr["exit_price"]) if not pd.isna(tr.get("exit_price")) else float(sym_close.iloc[ex_idx])
            
            pnl = float(tr.get("pnl", 0.0))
            ret_pct = float(tr.get("return", 0.0)) * 100.0
            is_long = tr.get("direction", 0) == 0
            dir_str = "LONG" if is_long else "SHORT"
            
            size_val = float(tr.get("size", 0.0))
            en_fees = float(tr.get("entry_fees", 0.0))
            ex_fees = float(tr.get("exit_fees", 0.0))
            tot_fees = en_fees + ex_fees
            pos_id = tr.get("position_id", t_idx + 1)
            duration = ex_idx - en_idx
            
            en_hover = (
                f"<b>{dir_str} ENTRY (Pos #{pos_id})</b><br>"
                f"Asset: {sym}<br>"
                f"Time:  {en_date.strftime('%Y-%m-%d')}<br>"
                f"Fill Price: ${en_px:,.4f}<br>"
                f"Quantity:   {size_val:,.4f} (~${size_val * en_px:,.2f})<br>"
                f"Entry Fee:  ${en_fees:,.2f}"
            )
            
            ex_hover = (
                f"<b>EXIT (Pos #{pos_id})</b><br>"
                f"Asset: {sym} ({dir_str})<br>"
                f"Time:  {ex_date.strftime('%Y-%m-%d')}<br>"
                f"Exit Price: ${ex_px:,.4f}<br>"
                f"Quantity:   {size_val:,.4f}<br>"
                f"Net PnL:    {'+' if pnl > 0 else ''}${pnl:,.2f} ({ret_pct:+.2f}%)<br>"
                f"Exit Fee:   ${ex_fees:,.2f} (Total Fees: ${tot_fees:,.2f})<br>"
                f"Duration:   {duration} days"
            )
            
            line_hover = (
                f"<b>Trade #{t_idx+1} | Pos #{pos_id} ({dir_str} {sym})</b><br>"
                f"Entry: {en_date.strftime('%Y-%m-%d')} @ ${en_px:,.4f}<br>"
                f"Exit:  {ex_date.strftime('%Y-%m-%d')} @ ${ex_px:,.4f}<br>"
                f"Quantity: {size_val:,.4f} units (~${size_val * en_px:,.2f})<br>"
                f"Net PnL:  {'+' if pnl > 0 else ''}${pnl:,.2f} ({ret_pct:+.2f}%)<br>"
                f"Fees:     ${tot_fees:,.2f} (Entry: ${en_fees:,.2f}, Exit: ${ex_fees:,.2f})<br>"
                f"Duration: {duration} days"
            )
            
            if is_long:
                long_x.append(en_date)
                long_y.append(en_px)
                long_text.append(en_hover)
            else:
                short_x.append(en_date)
                short_y.append(en_px)
                short_text.append(en_hover)
                
            if pnl > 0:
                exit_win_x.append(ex_date)
                exit_win_y.append(ex_px)
                exit_win_text.append(ex_hover)
                win_lines_x.extend([en_date, ex_date, None])
                win_lines_y.extend([en_px, ex_px, None])
                win_lines_text.extend([line_hover, line_hover, None])
            else:
                exit_loss_x.append(ex_date)
                exit_loss_y.append(ex_px)
                exit_loss_text.append(ex_hover)
                loss_lines_x.extend([en_date, ex_date, None])
                loss_lines_y.extend([en_px, ex_px, None])
                loss_lines_text.extend([line_hover, line_hover, None])
                
        # 2. Long Entry Markers
        fig.add_trace(
            go.Scatter(x=long_x, y=long_y, mode="markers", marker=dict(symbol="triangle-up", size=10, color="#22c55e", line=dict(width=1, color="#ffffff")), hoverinfo="text", hovertext=long_text, name=f"{sym} Long Entry", visible=is_active),
            row=1, col=1
        )
        # 3. Short Entry Markers
        fig.add_trace(
            go.Scatter(x=short_x, y=short_y, mode="markers", marker=dict(symbol="triangle-down", size=10, color="#ef4444", line=dict(width=1, color="#ffffff")), hoverinfo="text", hovertext=short_text, name=f"{sym} Short Entry", visible=is_active),
            row=1, col=1
        )
        # 4. Winning Exit Markers
        fig.add_trace(
            go.Scatter(x=exit_win_x, y=exit_win_y, mode="markers", marker=dict(symbol="x", size=9, color="#00ffcc"), hoverinfo="text", hovertext=exit_win_text, name=f"{sym} Win Exit", visible=is_active),
            row=1, col=1
        )
        # 5. Losing Exit Markers
        fig.add_trace(
            go.Scatter(x=exit_loss_x, y=exit_loss_y, mode="markers", marker=dict(symbol="x", size=9, color="#f43f5e"), hoverinfo="text", hovertext=exit_loss_text, name=f"{sym} Loss Exit", visible=is_active),
            row=1, col=1
        )
        # 6. Win Connector Threads
        fig.add_trace(
            go.Scatter(x=win_lines_x, y=win_lines_y, mode="lines", line=dict(color="rgba(0, 255, 204, 0.4)", width=1.5), hoverinfo="text", hovertext=win_lines_text, name=f"{sym} Win Line", visible=is_active),
            row=1, col=1
        )
        # 7. Loss Connector Threads
        fig.add_trace(
            go.Scatter(x=loss_lines_x, y=loss_lines_y, mode="lines", line=dict(color="rgba(244, 63, 94, 0.4)", width=1.5), hoverinfo="text", hovertext=loss_lines_text, name=f"{sym} Loss Line", visible=is_active),
            row=1, col=1
        )
        
        asset_trace_indices[sym] = list(range(current_trace_idx, current_trace_idx + 7))
        current_trace_idx += 7

    # Build Dropdown Menu
    buttons = []
    total_traces = len(fig.data)
    for sym in available_symbols:
        vis_mask = [True] * base_traces_count + [False] * (total_traces - base_traces_count)
        for idx in asset_trace_indices[sym]:
            vis_mask[idx] = True
        buttons.append(
            dict(
                label=sym,
                method="update",
                args=[
                    {"visible": vis_mask},
                    {"title": f"{sym} Trades & Portfolio Telemetry", "annotations[0].text": f"{sym} Price & Executions"}
                ]
            )
        )
        
    fig.update_layout(
        updatemenus=[
            dict(
                type="dropdown",
                direction="down",
                x=0.01,
                y=1.12,
                showactive=True,
                active=0,
                buttons=buttons,
                bgcolor="#1e293b",
                font=dict(color="#ffffff", size=13),
            )
        ],
        template="plotly_dark",
        height=950,
        title=f"{available_symbols[0]} Trades & Portfolio Telemetry (Multi-Asset Selector)",
        showlegend=False,
    )
    
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out))
    print(f"Saved interactive multi-asset dashboard to {out}")

if __name__ == "__main__":
    build_multi_asset_dashboard()
