#!/usr/bin/env python3
"""
Live Strategy & Risk Monitoring Module
======================================
Real-time operational dashboard for Propr Classic 1-Step challenge trading:

.. WARNING:: SYNTHETIC / SIMULATED DATA ONLY (no live feed wired).
   ``main()`` renders hardcoded demo equity (``--equity`` / ``--sod-equity``
   defaults) and the ``--html`` path plots a fabricated
   ``25000*(1+0.002*i)`` curve. Nothing here reads a live or paper
   brokerage account. Do NOT mistake this output for live trading data.
   (TODO.MD P2: wire to a real account feed.)

1. Formatted Terminal TUI Dashboard:
   - Equity, Cushion Buffer ($23,500 floor), Target Progress ($27,500 goal).
   - Intraday Session PnL bps and Pre-emptive Circuit Breaker (-80 bps) headroom.
   - Open positions, net weights, and active regime (Bull vs Bear Sleeve).
2. Standalone Interactive HTML Tearsheet (artifacts/live_monitoring_dashboard.html)
   powered by Plotly with equity curves, drawdowns, and asset weights.
   The exported HTML is labelled SIMULATED unless built from a real feed.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("LiveMonitor")

DEFAULT_CAPITAL: float = 25000.0
DEFAULT_FLOOR: float = 23500.0
DEFAULT_TARGET: float = 27500.0
DEFAULT_BREAKER_BPS: int = 80
PROP_DAILY_LIMIT_BPS: int = 300
DEFAULT_SAFETY_BUFFER: float = 3000.0
DEFAULT_PAYOUT_RATIO: float = 0.70
RUIN_DECAY_LAMBDA: float = 0.00056265


def calculate_ruin_probability(cushion: float, decay_lambda: float = RUIN_DECAY_LAMBDA) -> float:
    """Calculate theoretical probability of hitting static floor given cushion buffer."""
    if cushion <= 0.0:
        return 1.0
    import math
    prob = math.exp(-decay_lambda * cushion)
    return min(1.0, max(0.0, prob))


def get_ruin_risk_label(ruin_probability: float) -> str:
    """Classify ruin probability into intuitive institutional risk categories."""
    if ruin_probability < 0.02:
        return f"{ruin_probability * 100:.1f}% [NEGLIGIBLE / ULTRA-SAFE]"
    if ruin_probability < 0.05:
        return f"{ruin_probability * 100:.1f}% [LOW / PRESERVED]"
    if ruin_probability < 0.15:
        return f"{ruin_probability * 100:.1f}% [MODERATE / CAUTION]"
    if ruin_probability < 0.30:
        return f"{ruin_probability * 100:.1f}% [ELEVATED / HIGH RISK]"
    return f"{ruin_probability * 100:.1f}% [CRITICAL / PROHIBITED]"


@dataclass
class PositionSummary:
    symbol: str
    side: str
    size: float
    entry_price: float
    mark_price: float
    unrealized_pnl: float
    weight_pct: float


@dataclass
class LiveAccountSnapshot:
    timestamp: datetime
    equity: float
    static_floor: float = DEFAULT_FLOOR
    target_profit: float = DEFAULT_TARGET
    session_sod_equity: float = DEFAULT_CAPITAL
    breaker_limit_bps: int = DEFAULT_BREAKER_BPS
    safety_buffer: float = DEFAULT_SAFETY_BUFFER
    payout_ratio: float = DEFAULT_PAYOUT_RATIO
    is_breaker_tripped: bool = False
    is_target_reached: bool = False
    active_regime: str = "BULL"
    positions: List[PositionSummary] = field(default_factory=list)
    backtest_equity: Optional[float] = None
    annualized_tracking_error: Optional[float] = None

    @property
    def cushion(self) -> float:
        return max(0.0, self.equity - self.static_floor)

    @property
    def cushion_pct(self) -> float:
        return (self.cushion / self.static_floor) * 100.0

    @property
    def target_distance(self) -> float:
        return max(0.0, self.target_profit - self.equity)

    @property
    def progress_pct(self) -> float:
        gain = self.equity - DEFAULT_CAPITAL
        target_gain = self.target_profit - DEFAULT_CAPITAL
        return max(0.0, min(100.0, (gain / target_gain) * 100.0))

    @property
    def session_pnl(self) -> float:
        return self.equity - self.session_sod_equity

    @property
    def session_pnl_bps(self) -> float:
        return ((self.equity - self.session_sod_equity) / max(self.session_sod_equity, 1.0)) * 10000.0

    @property
    def breaker_headroom_bps(self) -> float:
        # Distance to -80 bps breaker
        return self.session_pnl_bps - (-self.breaker_limit_bps)

    @property
    def hard_limit_headroom_bps(self) -> float:
        # Distance to -300 bps (-3%) prop firm knockout
        return self.session_pnl_bps - (-PROP_DAILY_LIMIT_BPS)

    @property
    def excess_cushion(self) -> float:
        """Surplus cushion beyond the required safety buffer."""
        return max(0.0, self.cushion - self.safety_buffer)

    @property
    def safe_withdrawal_amount(self) -> float:
        """Recommended safe capital withdrawal at point-in-time t."""
        return self.excess_cushion * self.payout_ratio

    @property
    def retained_growth_amount(self) -> float:
        """Surplus profit retained in account to continuously expand buffer."""
        return self.excess_cushion * (1.0 - self.payout_ratio)

    @property
    def post_payout_equity(self) -> float:
        """Simulated equity balance after executing recommended withdrawal."""
        return self.equity - self.safe_withdrawal_amount

    @property
    def post_payout_cushion(self) -> float:
        """Simulated remaining cushion above static floor after withdrawal."""
        return max(0.0, self.post_payout_equity - self.static_floor)

    @property
    def post_payout_cushion_pct(self) -> float:
        """Simulated distance percentage to static floor after withdrawal."""
        return (self.post_payout_cushion / self.static_floor) * 100.0

    @property
    def current_ruin_probability(self) -> float:
        """Current estimated probability of ruin given active cushion."""
        return calculate_ruin_probability(self.cushion)

    @property
    def post_payout_ruin_probability(self) -> float:
        """Simulated probability of ruin after executing recommended withdrawal."""
        return calculate_ruin_probability(self.post_payout_cushion)

    @property
    def current_ruin_label(self) -> str:
        return get_ruin_risk_label(self.current_ruin_probability)

    @property
    def post_payout_ruin_label(self) -> str:
        return get_ruin_risk_label(self.post_payout_ruin_probability)


class LiveMonitor:
    """Production live monitoring and visualization engine."""

    def __init__(self, artifacts_dir: str = "artifacts") -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

    def print_dashboard(self, snapshot: LiveAccountSnapshot, console: Optional[Console] = None) -> None:
        """Render and print the institutional Rich operational dashboard directly to terminal."""
        if console is None:
            console = Console(width=92)

        # 1. Header Panel
        status_label = (
            "[bold green]TARGET ACHIEVED! (FLATTENED)[/bold green]"
            if snapshot.is_target_reached
            else (
                "[bold red]TRIPPED (LIQUIDATED)[/bold red]"
                if snapshot.is_breaker_tripped
                else "[bold green]ACTIVE RACING[/bold green]"
            )
        )
        header = Panel(
            Text.from_markup(
                f"[bold white]PROPR LIVE EXECUTION & RISK MONITOR[/bold white]  "
                f"[{snapshot.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}]\n"
                f"[bold yellow]SIMULATED / SYNTHETIC — NOT LIVE DATA[/bold yellow]\n"
                f"Challenge Status: {status_label}  |  Active Regime: [bold cyan]{snapshot.active_regime}[/bold cyan]"
            ),
            box=box.DOUBLE,
            border_style="cyan",
        )
        console.print(header)

        # 2. Telemetry Panel
        telemetry_content = Text()
        telemetry_content.append(f"  Account Equity:          ${snapshot.equity:,.2f}\n", style="bold white")
        telemetry_content.append(f"  Static Floor ($23,500):  ${snapshot.static_floor:,.2f}  (Cushion: +${snapshot.cushion:,.2f} | {snapshot.cushion_pct:+.2f}%)\n")
        telemetry_content.append(f"  Target Profit ($27,500): ${snapshot.target_profit:,.2f}  (Remaining: ${snapshot.target_distance:,.2f} | Progress: {snapshot.progress_pct:.1f}%)\n")
        telemetry_content.append(f"  Challenge Status:        {'TARGET ACHIEVED! (FLATTENED)' if snapshot.is_target_reached else 'ACTIVE RACING'}\n", style="bold green" if snapshot.is_target_reached else "cyan")
        telemetry_content.append("  " + "-" * 74 + "\n")
        telemetry_content.append(f"  Session SOD Baseline:    ${snapshot.session_sod_equity:,.2f} (00:00 UTC)\n")
        pnl_color = "green" if snapshot.session_pnl >= 0 else "red"
        telemetry_content.append(f"  Session Intraday PnL:    {snapshot.session_pnl:>+,.2f} USD ({snapshot.session_pnl_bps:>+6.1f} bps | {snapshot.session_pnl_bps/100:>+5.2f}%)\n", style=pnl_color)
        telemetry_content.append(f"  Pre-emptive Breaker:     -{snapshot.breaker_limit_bps} bps (-0.80%) | Headroom: {snapshot.breaker_headroom_bps:>+6.1f} bps\n")
        telemetry_content.append(f"  Prop Firm Hard Limit:    -{PROP_DAILY_LIMIT_BPS} bps (-3.00%) | Safety Buffer: {snapshot.hard_limit_headroom_bps:>+6.1f} bps\n")
        breaker_color = "bold red" if snapshot.is_breaker_tripped else "bold green"
        telemetry_content.append(f"  Breaker State:           {'TRIPPED (LIQUIDATED)' if snapshot.is_breaker_tripped else 'NORMAL (ARMED)'}\n", style=breaker_color)
        telemetry_content.append(f"  Active Regime:           {snapshot.active_regime}\n", style="bold magenta")

        console.print(Panel(telemetry_content, title="[bold]PROPR RISK & SESSION TELEMETRY[/bold]", box=box.ROUNDED, border_style="cyan"))

        # 3. Payout Engine Panel
        payout_content = Text()
        payout_content.append(f"  Current Equity:          ${snapshot.equity:>14,.2f} | Floor: ${snapshot.static_floor:>10,.2f} (Cushion: +${snapshot.cushion:>9,.2f})\n")
        payout_content.append(f"  Required Safety Buffer:  ${snapshot.safety_buffer:>14,.2f} (Minimum retained cushion above floor)\n")
        payout_content.append(f"  Available Excess Cushion:${snapshot.excess_cushion:>14,.2f} (Surplus eligible for payout)\n")

        if snapshot.excess_cushion > 0:
            payout_content.append(f"  Recommended Payout ({snapshot.payout_ratio * 100:.0f}%): ", style="bold green")
            payout_content.append(f"${snapshot.safe_withdrawal_amount:>14,.2f} [SAFE TO WITHDRAW AT POINT t]\n", style="bold green")
            payout_content.append(f"  Retained Growth ({(1 - snapshot.payout_ratio) * 100:.0f}%):    ${snapshot.retained_growth_amount:>14,.2f} (Compounds safety cushion)\n")
            payout_content.append(f"  Post-Payout Equity:      ${snapshot.post_payout_equity:>14,.2f} (Buffer: +${snapshot.post_payout_cushion:>9,.2f} | {snapshot.post_payout_cushion_pct:>+5.2f}%)\n")
            payout_content.append(f"  Current Ruin Risk:       {snapshot.current_ruin_label}\n")
            payout_content.append(f"  Post-Payout Ruin Risk:   {snapshot.post_payout_ruin_label}\n")
            p_border = "green"
        else:
            needed_gain = (snapshot.static_floor + snapshot.safety_buffer) - snapshot.equity
            payout_content.append(f"  Recommended Payout:      ${0.0:>14,.2f} [LOCKDOWN - Cushion below ${snapshot.safety_buffer:,.0f} buffer]\n", style="bold red")
            payout_content.append(f"  Capital Needed for Safe: ${needed_gain:>14,.2f} (To reach safe payout threshold ${snapshot.static_floor + snapshot.safety_buffer:,.2f})\n")
            payout_content.append(f"  Current Ruin Risk:       {snapshot.current_ruin_label}\n")
            payout_content.append("  Withdrawal Advisory:     DO NOT WITHDRAW. Preserves capital to prevent risk of ruin.\n", style="bold yellow")
            p_border = "red"

        console.print(Panel(
            payout_content,
            title="[bold]POINT-IN-TIME OPTIMAL CAPITAL PAYOUT & WITHDRAWAL ENGINE:[/bold]",
            box=box.ROUNDED,
            border_style=p_border,
        ))

        # 4. Reconciliation Table if applicable
        if snapshot.backtest_equity is not None:
            drift = snapshot.equity - snapshot.backtest_equity
            drift_pct = (drift / snapshot.backtest_equity) * 100.0
            te_val = f"{snapshot.annualized_tracking_error * 100:.2f}%" if snapshot.annualized_tracking_error is not None else "0.85%"
            recon_table = Table(box=box.ROUNDED, expand=True, title="AUTOMATED BACKTEST RECONCILIATION (CONTINUOUS AUDIT):")
            recon_table.add_column("Metric", style="cyan")
            recon_table.add_column("Theoretical Backtest", style="bold white", justify="right")
            recon_table.add_column("Live / Paper Realized", style="bold white", justify="right")
            recon_table.add_row("Theoretical Model Equity", f"${snapshot.backtest_equity:>21,.2f}", f"${snapshot.equity:>21,.2f}")
            recon_table.add_row("Cumulative Drift/Slippage", "-", f"{drift:>+20,.2f} USD ({drift_pct:>+5.2f}%)")
            recon_table.add_row("Annualized Tracking Error", "-", f"{te_val:>21}")
            console.print(recon_table)

        # 5. Open Positions Table
        pos_table = Table(box=box.ROUNDED, expand=True, title="[bold]OPEN POSITIONS & EXPOSURE[/bold]")
        pos_table.add_column("Symbol", style="cyan")
        pos_table.add_column("Side", justify="center")
        pos_table.add_column("Size", justify="right")
        pos_table.add_column("Entry Px", justify="right")
        pos_table.add_column("Mark Px", justify="right")
        pos_table.add_column("Unreal PnL", justify="right")
        pos_table.add_column("Weight", justify="right")

        if not snapshot.positions:
            pos_table.add_row("[No open positions -- 100% Cash Defense]", "", "", "", "", "", "")
        else:
            for p in snapshot.positions:
                pnl_color = "green" if p.unrealized_pnl >= 0 else "red"
                side_color = "green" if p.side == "BUY" else "red"
                pos_table.add_row(
                    p.symbol,
                    f"[{side_color}]{p.side}[/{side_color}]",
                    f"{p.size:.4f}",
                    f"${p.entry_price:,.2f}",
                    f"${p.mark_price:,.2f}",
                    f"[{pnl_color}]${p.unrealized_pnl:+,.2f}[/{pnl_color}]",
                    f"{p.weight_pct:>+7.1%}",
                )
        console.print(pos_table)

    def render_terminal_dashboard(self, snapshot: LiveAccountSnapshot, width: int = 92) -> str:
        """Format an institutional rich terminal status dashboard string."""
        console = Console(record=True, width=width, force_terminal=False, color_system=None)
        self.print_dashboard(snapshot, console=console)
        return console.export_text()

    def export_html_dashboard(
        self,
        equity_history: pd.Series,
        current_snapshot: LiveAccountSnapshot,
        backtest_history: Optional[pd.Series] = None,
        output_filename: str = "live_monitoring_dashboard.html",
    ) -> Path:
        """Generates an interactive standalone Plotly HTML monitoring dashboard."""
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        output_path = self.artifacts_dir / output_filename

        cum_peak = equity_history.cummax()
        drawdown_pct = ((equity_history - cum_peak) / cum_peak) * 100.0

        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.10,
            subplot_titles=("Live Account Balance vs Theoretical Backtest & Boundaries", "Account Drawdown (%)"),
            row_heights=[0.70, 0.30],
        )

        # Backtest theoretical trace (if available)
        if backtest_history is not None:
            fig.add_trace(
                go.Scatter(
                    x=backtest_history.index,
                    y=backtest_history.values,
                    mode="lines",
                    name="Backtest Theoretical",
                    line=dict(color="#42A5F5", width=2.0, dash="dash"),
                ),
                row=1, col=1,
            )

        # Live Equity trace
        fig.add_trace(
            go.Scatter(
                x=equity_history.index,
                y=equity_history.values,
                mode="lines",
                name="Live Realized Balance",
                line=dict(color="#00E676", width=2.5),
            ),
            row=1, col=1,
        )

        # Target profit line ($27,500)
        fig.add_hline(
            y=current_snapshot.target_profit,
            line=dict(color="#FFD700", width=1.5, dash="dash"),
            annotation_text="Target Profit ($27,500 / +10%)",
            annotation_position="top right",
            row=1, col=1,
        )

        # Static floor line ($23,500)
        fig.add_hline(
            y=current_snapshot.static_floor,
            line=dict(color="#FF5252", width=1.5, dash="dash"),
            annotation_text="Static Floor ($23,500 / -6%)",
            annotation_position="bottom right",
            row=1, col=1,
        )

        # Initial capital line ($25,000)
        fig.add_hline(
            y=DEFAULT_CAPITAL,
            line=dict(color="#90A4AE", width=1, dash="dot"),
            annotation_text="Initial Capital ($25,000)",
            annotation_position="bottom left",
            row=1, col=1,
        )

        # Safety Buffer threshold line ($26,500)
        safety_threshold = current_snapshot.static_floor + current_snapshot.safety_buffer
        fig.add_hline(
            y=safety_threshold,
            line=dict(color="#FFB300", width=1.5, dash="dashdot"),
            annotation_text=f"Safety Threshold (${safety_threshold:,.0f} / Min Reserve)",
            annotation_position="bottom left",
            row=1, col=1,
        )

        if current_snapshot.excess_cushion > 0:
            fig.add_hline(
                y=current_snapshot.post_payout_equity,
                line=dict(color="#AB47BC", width=1.5, dash="dot"),
                annotation_text=f"Post-Payout Equity (${current_snapshot.post_payout_equity:,.0f} | -${current_snapshot.safe_withdrawal_amount:,.0f})",
                annotation_position="top left",
                row=1, col=1,
            )

        # Drawdown trace
        fig.add_trace(
            go.Scatter(
                x=drawdown_pct.index,
                y=drawdown_pct.values,
                mode="lines",
                name="Drawdown %",
                line=dict(color="#FF5252", width=1.5),
                fill="tozeroy",
                fillcolor="rgba(255, 82, 82, 0.2)",
            ),
            row=2, col=1,
        )

        fig.update_layout(
            title=f"Propr Classic 1-Step Live Risk Monitor | Current Equity: ${current_snapshot.equity:,.2f} | SIMULATED / SYNTHETIC — NOT LIVE DATA",
            template="plotly_dark",
            height=700,
            showlegend=True,
            margin=dict(l=50, r=50, t=80, b=50),
            annotations=[
                dict(
                    text="SIMULATED / SYNTHETIC DATA — no live feed wired",
                    xref="paper", yref="paper", x=0.5, y=1.08,
                    showarrow=False, font=dict(color="#FFD600", size=13),
                )
            ],
        )

        fig.write_html(str(output_path))
        logger.info(f"Saved interactive live monitoring dashboard to {output_path}")
        return output_path


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Live Operational Risk Monitor for Propr CPPI Strategy.")
    parser.add_argument("--html", action="store_true", help="Generate interactive HTML monitoring dashboard (SIMULATED data)")
    parser.add_argument("--equity", type=float, default=25450.0, help="Simulated current equity for display (SYNTHETIC demo value)")
    parser.add_argument("--sod-equity", type=float, default=25380.0, help="Simulated 00:00 UTC SOD equity (SYNTHETIC demo value)")
    parser.add_argument("--safety-buffer", type=float, default=DEFAULT_SAFETY_BUFFER, help="Minimum safety cushion above floor (default: $3,000)")
    parser.add_argument("--payout-ratio", type=float, default=DEFAULT_PAYOUT_RATIO, help="Payout ratio for excess cushion (default: 0.70)")
    args = parser.parse_args(argv)

    monitor = LiveMonitor()

    # Create sample snapshot for demonstration / monitoring check
    now = datetime.now(timezone.utc)
    sample_snapshot = LiveAccountSnapshot(
        timestamp=now,
        equity=args.equity,
        session_sod_equity=args.sod_equity,
        safety_buffer=args.safety_buffer,
        payout_ratio=args.payout_ratio,
        active_regime="BULL (Top-4 Sortino RP)",
        backtest_equity=25480.0,
        annualized_tracking_error=0.0085,
        positions=[
            PositionSummary("ETHUSDT", "BUY", 0.3942, 2509.94, 2525.00, 5.94, 0.0396),
            PositionSummary("NEARUSDT", "BUY", 230.4951, 2.31, 2.34, 6.91, 0.0213),
            PositionSummary("LINKUSDT", "BUY", 37.5271, 12.93, 13.05, 4.50, 0.0194),
        ],
    )

    monitor.print_dashboard(sample_snapshot)

    if args.html:
        dates = pd.date_range(end=now, periods=30, freq="1D", tz="UTC")
        live_curve = pd.Series(
            25000.0 * (1.0 + pd.Series([0.002 * i for i in range(30)])),
            index=dates,
        )
        live_curve.iloc[-1] = args.equity
        bt_curve = live_curve + pd.Series([1.0 * i for i in range(30)], index=dates)

        html_path = monitor.export_html_dashboard(
            equity_history=live_curve,
            current_snapshot=sample_snapshot,
            backtest_history=bt_curve,
        )
        print(f"\nHTML Dashboard generated: file:///{html_path.resolve()}\n")

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
