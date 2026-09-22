"""Shared NautilusTrader base for daily-rebalanced CPPI dispersion books.

Every Propr-style Hyperbot strategy (Propr Classic 1-Step, Residual FIP, ...) runs the
same event-driven skeleton:

  1. buffer daily bars per instrument (close / volume / funding lookup),
  2. wait until every instrument printed today's bar (date-aligned panel),
  3. once per UTC day: reset the SOD equity baseline, ask VectorFlow for the target
     weights, and submit IOC deltas through the Nautilus risk engine,
  4. on every quote tick: pre-emptive SOD daily-loss circuit breaker -> flatten.

Only the allocation call differs, so subclasses implement a single hook
(`_compute_target_weights`) and declare their extra config fields. The Nautilus
backtest harness (`hyperbot.backtest.cppi_harness`) relies on the state attributes
exposed here (`last_target_weights`, `last_rebalance_equity`, `rebalance_count`,
`last_rebalance_bars`, `daily_*` buffers) for its research-parity checks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from vectorflow.core.cppi import (
    DEFAULT_CUSHION_MULTIPLIER,
    DEFAULT_GEAR_CAP,
    DEFAULT_STATIC_FLOOR,
)

DEFAULT_PROPR_INSTRUMENT_IDS: tuple[str, ...] = (
    "BTCUSDT-PERP.HYPERLIQUID", "ETHUSDT-PERP.HYPERLIQUID", "SOLUSDT-PERP.HYPERLIQUID",
    "DOGEUSDT-PERP.HYPERLIQUID", "AVAXUSDT-PERP.HYPERLIQUID", "NEARUSDT-PERP.HYPERLIQUID",
    "LINKUSDT-PERP.HYPERLIQUID", "BNBUSDT-PERP.HYPERLIQUID", "ADAUSDT-PERP.HYPERLIQUID",
    "APTUSDT-PERP.HYPERLIQUID",
)
DEFAULT_FUNDING_FALLBACK: float = 0.0001  # 1 bp when no external funding feed is wired
DAILY_BAR_SUFFIX: str = "-1-DAY-LAST-EXTERNAL"


class CppiDispersionConfigBase(StrategyConfig, frozen=True):
    """Config fields common to every CPPI dispersion strategy."""

    instrument_ids: tuple[str, ...] = DEFAULT_PROPR_INSTRUMENT_IDS
    venue: str = "HYPERLIQUID"
    initial_capital: float = 25000.0
    static_floor: float = DEFAULT_STATIC_FLOOR          # -6.0% Propr Classic 1-Step floor
    cushion_multiplier: float = DEFAULT_CUSHION_MULTIPLIER
    gear_cap: float = DEFAULT_GEAR_CAP
    rebalance_tolerance: float = 0.02                   # 2% aggregate L1 deadband (audited optimal: Sharpe 1.645, MaxDD 7.72%)
    daily_loss_limit_bps: int = 220                     # -2.20% pre-emptive SOD breaker (Propr limit -3.0%)
    top_assets_count: int = 4
    max_asset_weight: float = 0.25
    warmup_bars: int = 5                                # Matches VectorBT min_periods=5 (Rule 8 synchronous warmup)
    # None -> full buffered history; N -> trailing N-bar panel handed to the allocator.
    panel_lookback_bars: Optional[int] = None
    funding_lookup: Optional[Dict[str, Dict[Any, float]]] = None  # {inst_str: {date/ts: rate}}


class CppiDispersionStrategyBase(Strategy):
    """Event-driven skeleton; subclasses implement `_compute_target_weights`."""

    STRATEGY_LABEL: str = "CPPI Dispersion"

    def __init__(self, config: CppiDispersionConfigBase) -> None:
        super().__init__(config)
        self.cfg = config
        self.venue = Venue(config.venue)

        # In-memory daily buffers per instrument
        self.daily_closes: Dict[str, List[float]] = {inst: [] for inst in config.instrument_ids}
        self.daily_volumes: Dict[str, List[float]] = {inst: [] for inst in config.instrument_ids}
        self.daily_fundings: Dict[str, List[float]] = {inst: [] for inst in config.instrument_ids}

        # Risk tracking state
        self.sod_equity: float = config.initial_capital
        self.current_gear: float = 0.30
        self.emergency_halt: bool = False
        # Backtest/audit hooks (no live-behavior effect)
        self.last_rebalance_date: Optional[pd.Timestamp] = None
        self.last_target_weights: Dict[str, float] = {}
        self.last_rebalance_equity: float = config.initial_capital
        self.rebalance_count: int = 0
        self.last_rebalance_bars: int = 0
        self._current_day: Optional[pd.Timestamp] = None
        self._seen_today: set = set()

    # ── Subclass contract ────────────────────────────────────────────────────
    def _compute_target_weights(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        fundings: pd.DataFrame,
        current_equity: float,
    ) -> Dict[str, float]:
        """Return {instrument_id: target weight} already scaled by the CPPI gear."""
        raise NotImplementedError

    # ── Lifecycle ────────────────────────────────────────────────────────────
    def on_start(self) -> None:
        """Subscribe to daily bars and real-time quotes."""
        for inst_str in self.cfg.instrument_ids:
            self.subscribe_bars(BarType.from_str(f"{inst_str}{DAILY_BAR_SUFFIX}"))
            self.subscribe_quote_ticks(InstrumentId.from_str(inst_str))

        account = self.portfolio.account(self.venue)
        if account is not None:
            self.sod_equity = float(account.balance_total())
        self.log.info(
            f"{self.STRATEGY_LABEL} Strategy started. Baseline SOD equity: ${self.sod_equity:,.2f}"
        )

    def _lookup_funding(self, inst_str: str, bar_ts: pd.Timestamp) -> float:
        """Real funding for this bar when a lookup is configured, else the 1bp fallback."""
        lookup = self.cfg.funding_lookup
        if not lookup or inst_str not in lookup:
            return DEFAULT_FUNDING_FALLBACK
        by_date = lookup[inst_str]
        for key in (bar_ts, bar_ts.normalize(), bar_ts.date()):
            if key in by_date:
                return float(by_date[key])
        return DEFAULT_FUNDING_FALLBACK

    def on_bar(self, bar: Bar) -> None:
        """Fires when a daily 00:00 UTC bar concludes for one instrument."""
        inst_str = bar.bar_type.instrument_id.value
        bar_ts = pd.Timestamp(bar.ts_init, unit="ns", tz="UTC")
        if inst_str in self.daily_closes:
            self.daily_closes[inst_str].append(float(bar.close))
            self.daily_volumes[inst_str].append(float(bar.volume))
            self.daily_fundings[inst_str].append(self._lookup_funding(inst_str, bar_ts))

        # Day tracking: wait until every instrument has printed today's bar so the
        # rebalance sees a date-aligned panel.
        bar_date = bar_ts.normalize()
        if self._current_day is None or bar_date > self._current_day:
            self._current_day = bar_date
            self._seen_today = set()
        self._seen_today.add(inst_str)

        min_bars = min(len(v) for v in self.daily_closes.values())
        if min_bars < int(self.cfg.warmup_bars):
            return
        if len(self._seen_today) < len(self.cfg.instrument_ids):
            return

        # Once-per-day guard: rebalance + SOD reset execute at most once per UTC date
        if self.last_rebalance_date is not None and bar_date <= self.last_rebalance_date:
            return
        self.last_rebalance_date = bar_date
        self._execute_daily_rebalance()

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """Sub-millisecond risk daemon: SOD daily-loss barrier -> emergency flatten."""
        if self.emergency_halt:
            return
        account = self.portfolio.account(self.venue)
        if account is None:
            return

        current_equity = float(account.balance_total())
        sod_drawdown_bps = ((current_equity - self.sod_equity) / max(self.sod_equity, 1e-12)) * 10_000.0
        if sod_drawdown_bps <= -self.cfg.daily_loss_limit_bps:
            self.emergency_halt = True
            self.log.error(
                f"PRE-EMPTIVE CIRCUIT BREAKER TRIGGERED: SOD Drawdown {sod_drawdown_bps:.1f} bps "
                f"exceeds limit -{self.cfg.daily_loss_limit_bps} bps! Flattening all positions."
            )
            self._emergency_flatten_book(reason=f"SOD Drawdown breach: {sod_drawdown_bps:.1f} bps")

    # ── Rebalance ────────────────────────────────────────────────────────────
    def _build_panels(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Date-aligned (closes, volumes, fundings) panels from the ragged buffers.

        The engine replays bars in per-instrument batches, so buffers may be ragged
        while the last instrument catches up; all series share one calendar, so the
        first `min_len` entries are aligned and causal. `panel_lookback_bars` trims
        to a trailing window when the allocator does not need the full history.
        """
        min_len = min(len(v) for v in self.daily_closes.values())
        start = 0
        if self.cfg.panel_lookback_bars is not None:
            start = max(0, min_len - int(self.cfg.panel_lookback_bars))
        closes = pd.DataFrame({k: v[start:min_len] for k, v in self.daily_closes.items()})
        volumes = pd.DataFrame({k: v[start:min_len] for k, v in self.daily_volumes.items()})
        fundings = pd.DataFrame({k: v[start:min_len] for k, v in self.daily_fundings.items()})
        return closes, volumes, fundings

    def _read_net_liq_equity(self) -> float:
        """True net-liquidation equity: settled cash + unrealised PnL on open positions.

        The `PortfolioFacade.equity(venue)` inside a Strategy returns a
        ``dict[Currency, Money]`` (same as in DailyEquityRecorder), so we apply
        the same coercion.  Falls back to account.balance_total() (settled cash
        only) when the portfolio facade is unavailable or returns nothing.
        """
        try:
            value = self.portfolio.equity(self.venue)
            if isinstance(value, dict) and value:
                chosen = value.get("USDT") or next(iter(value.values()))
                return float(chosen)
            elif value is not None:
                return float(value)
        except Exception:  # noqa: BLE001
            pass
        account = self.portfolio.account(self.venue)
        return float(account.balance_total()) if account else self.sod_equity

    def _execute_daily_rebalance(self) -> None:
        """Computes CPPI allocations and adjusts portfolio positions.

        Uses Carver aggregate L1 portfolio deadband: only rebalances when the
        SUM of absolute weight changes across the whole portfolio exceeds
        ``rebalance_tolerance`` (matching the VectorBT apply_inertia_deadband
        logic).  Individual instrument drift checks are NOT used — they
        over-trigger on small positions and misalign with research behaviour.
        """
        if self.emergency_halt:
            self.log.warning("Daily rebalance skipped: emergency halt is active.")
            return

        current_equity = self._read_net_liq_equity()
        self.sod_equity = current_equity  # Reset SOD baseline at 00:00 UTC

        closes_df, volumes_df, fundings_df = self._build_panels()
        target_weights = self._compute_target_weights(closes_df, volumes_df, fundings_df, current_equity)

        self.last_target_weights = {k: float(v) for k, v in target_weights.items()}
        self.last_rebalance_equity = float(current_equity)
        self.rebalance_count += 1
        self.last_rebalance_bars = int(len(closes_df))

        # ── Carver aggregate L1 portfolio deadband ─────────────────────────────
        # Compute current held weights from live positions.
        held_weights: Dict[str, float] = {}
        safe_equity = max(current_equity, 1e-12)
        for inst_str in target_weights:
            inst_id = InstrumentId.from_str(inst_str)
            current_qty = float(self.portfolio.net_position(inst_id))
            ref_bar = self.cache.bar(BarType.from_str(f"{inst_str}{DAILY_BAR_SUFFIX}"))
            ref_price = float(ref_bar.close) if ref_bar is not None else 0.0
            held_weights[inst_str] = (current_qty * ref_price) / safe_equity

        # Aggregate churn across the whole portfolio (Carver "inertia deadband")
        portfolio_churn = sum(
            abs(float(target_weights.get(k, 0.0)) - held_weights.get(k, 0.0))
            for k in set(target_weights) | set(held_weights)
        )
        # Always execute if opening a position from full cash (initial entry or
        # coming out of a halt), otherwise gate on aggregate churn threshold.
        any_new_entry = any(
            abs(float(w)) > 0.005 and abs(held_weights.get(k, 0.0)) < 1e-6
            for k, w in target_weights.items()
        )
        any_exit_needed = any(
            abs(float(w)) <= 0.001 and abs(held_weights.get(k, 0.0)) > 1e-6
            for k, w in target_weights.items()
        )
        if not any_new_entry and not any_exit_needed and portfolio_churn <= self.cfg.rebalance_tolerance:
            self.log.debug(
                f"Deadband hold: portfolio churn {portfolio_churn:.4f} <= {self.cfg.rebalance_tolerance}"
            )
            return

        # Rebalance: submit delta orders for all instruments
        for inst_str, target_weight in target_weights.items():
            inst_id = InstrumentId.from_str(inst_str)
            target_notional = current_equity * float(target_weight)
            current_notional = held_weights.get(inst_str, 0.0) * safe_equity
            delta = target_notional - current_notional
            if abs(delta) >= 5.0:  # $5 Bybit minimum order notional filter (Rule 8)
                self._submit_target_delta(inst_id, delta)

    def _submit_target_delta(self, instrument_id: InstrumentId, delta_notional: float) -> None:
        """Submits delta IOC market order through the Nautilus risk engine."""
        if self.cache is None:
            return
        instrument = self.cache.instrument(instrument_id)
        if instrument is None:
            return

        side = OrderSide.BUY if delta_notional > 0 else OrderSide.SELL
        last_px = float(self.cache.bar(BarType.from_str(f"{instrument_id.value}{DAILY_BAR_SUFFIX}")).close)
        # Apply 1.0 bps execution slippage / spread adverse selection (Rule 8 parity with VectorBT)
        slippage_mult = 1.0001 if side == OrderSide.BUY else 0.9999
        eff_px = last_px * slippage_mult
        shares = abs(delta_notional) / max(eff_px, 1e-12)
        qty = instrument.make_qty(Quantity.from_str(f"{shares:.4f}"))
        if qty <= 0:
            return

        order = self.order_factory.market(
            instrument_id=instrument_id,
            order_side=side,
            quantity=qty,
            time_in_force=TimeInForce.IOC,
        )
        self.submit_order(order)
        self.log.info(
            f"Rebalance order submitted: {side.name} {qty} {instrument_id.value} (~${abs(delta_notional):,.2f})"
        )

    def _emergency_flatten_book(self, reason: str) -> None:
        """Cancels all pending orders and market-closes all open positions."""
        self.cancel_all_orders()
        self.close_all_positions()
        self.log.error(f"EMERGENCY FLATTEN EXECUTED: {reason}")


__all__ = [
    "DEFAULT_PROPR_INSTRUMENT_IDS",
    "CppiDispersionConfigBase",
    "CppiDispersionStrategyBase",
]
