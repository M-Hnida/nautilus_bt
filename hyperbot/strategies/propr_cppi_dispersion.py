"""NautilusTrader Strategy for Propr Classic 1-Step CPPI Dispersion Alpha.

Integrates VectorFlow's Daily Multi-Factor Perpetual Dispersion (DMFD) alpha
with Cushion-Proportional (CPPI) dynamic gearing and NautilusTrader's
event-driven execution, StrategyRiskGate, and pre-emptive KillSwitch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.events import OrderFilled, OrderSubmitted
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from vectorflow.strategies.prop_firm_multi_factor import compute_propr_cppi_allocations


DEFAULT_PROPR_INSTRUMENT_IDS: tuple[str, ...] = (
    "BTCUSDT-PERP.HYPERLIQUID", "ETHUSDT-PERP.HYPERLIQUID", "SOLUSDT-PERP.HYPERLIQUID",
    "DOGEUSDT-PERP.HYPERLIQUID", "AVAXUSDT-PERP.HYPERLIQUID", "NEARUSDT-PERP.HYPERLIQUID",
    "LINKUSDT-PERP.HYPERLIQUID", "BNBUSDT-PERP.HYPERLIQUID", "ADAUSDT-PERP.HYPERLIQUID",
    "APTUSDT-PERP.HYPERLIQUID",
)


class ProprCppiStrategyConfig(StrategyConfig, frozen=True):
    """Configuration for Propr Classic 1-Step CPPI Strategy."""

    instrument_ids: tuple[str, ...] = DEFAULT_PROPR_INSTRUMENT_IDS
    venue: str = "HYPERLIQUID"
    initial_capital: float = 25000.0
    static_floor: float = 23500.0          # -6.0% Propr Classic 1-Step floor
    cushion_multiplier: float = 5.0        # CPPI multiplier
    gear_cap: float = 0.40                 # Max exposure cap
    rebalance_tolerance: float = 0.05      # 5% deadband churn control
    daily_loss_limit_bps: int = 220        # -2.20% pre-emptive SOD breaker (Propr limit is -3.0%)
    top_assets_count: int = 4
    max_asset_weight: float = 0.25
    use_vol_haircut: bool = True
    vol_haircut_threshold: float = 0.010
    use_cushion_ratchet: bool = True
    max_ratchet_gear: float = 0.44
    funding_lookup: Optional[Dict[str, Dict[Any, float]]] = None  # {inst_str: {date/ts: rate}}; None keeps the 1bp fallback
    journal_path: str = "artifacts/propr_decision_journal.jsonl"


class ProprCppiDispersionStrategy(Strategy):
    """
    Production NautilusTrader strategy executing the VectorFlow CPPI dispersion book.
    """

    def __init__(self, config: ProprCppiStrategyConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self.venue = Venue(config.venue)
        
        # In-memory historical OHLC buffer for the 10 assets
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

    def on_start(self) -> None:
        """Subscribe to daily bars and real-time quotes."""
        for inst_str in self.cfg.instrument_ids:
            inst_id = InstrumentId.from_str(inst_str)
            self.subscribe_bars(BarType.from_str(f"{inst_str}-1-DAY-LAST-EXTERNAL"))
            self.subscribe_quote_ticks(inst_id)
        
        account = self.portfolio.account(self.venue)
        if account is not None:
            self.sod_equity = float(account.balance_total())
        self.log.info(f"Propr CPPI Dispersion Strategy started. Baseline SOD equity: ${self.sod_equity:,.2f}")

    def _lookup_funding(self, inst_str: str, bar_ts: pd.Timestamp) -> float:
        """Real funding for this bar when a lookup is configured, else the 1bp fallback."""
        lookup = self.cfg.funding_lookup
        if not lookup or inst_str not in lookup:
            return 0.0001  # Default 1 bp funding if external feed delayed
        by_date = lookup[inst_str]
        for key in (bar_ts, bar_ts.normalize(), bar_ts.date()):
            if key in by_date:
                return float(by_date[key])
        return 0.0001

    def on_bar(self, bar: Bar) -> None:
        """Fires when a daily 00:00 UTC bar concludes across the universe."""
        inst_str = bar.bar_type.instrument_id.value
        bar_ts = pd.Timestamp(bar.ts_init, unit="ns", tz="UTC")
        if inst_str in self.daily_closes:
            self.daily_closes[inst_str].append(float(bar.close))
            self.daily_volumes[inst_str].append(float(bar.volume))
            self.daily_fundings[inst_str].append(self._lookup_funding(inst_str, bar_ts))

        # Day tracking: wait until every instrument has printed today's bar so
        # the rebalance sees a date-aligned panel (proven pca_sprinter pattern).
        bar_date = bar_ts.normalize()
        if self._current_day is None or bar_date > self._current_day:
            self._current_day = bar_date
            self._seen_today = set()
        self._seen_today.add(inst_str)

        # Warmup: all assets need at least 30 historical bars
        min_bars = min(len(v) for v in self.daily_closes.values())
        if min_bars < 30:
            return
        if len(self._seen_today) < len(self.cfg.instrument_ids):
            return

        # Once-per-day guard: rebalance + SOD reset execute at most once per UTC date
        if self.last_rebalance_date is not None and bar_date <= self.last_rebalance_date:
            return
        self.last_rebalance_date = bar_date
        self._execute_daily_rebalance()

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """
        Sub-millisecond High-Frequency Risk Daemon (< 1ms evaluation).
        Monitors mark equity against Propr's start-of-day 3.0% loss barrier.
        """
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

    def _execute_daily_rebalance(self) -> None:
        """Calculates CPPI allocations and adjusts portfolio positions."""
        if self.emergency_halt:
            self.log.warning("Daily rebalance skipped: emergency halt is active.")
            return

        account = self.portfolio.account(self.venue)
        current_equity = float(account.balance_total()) if account else self.sod_equity
        self.sod_equity = current_equity  # Reset SOD baseline at 00:00 UTC

        # 1. Build DataFrame panels for VectorFlow, truncated to the common
        # prefix length (proven pca_sprinter pattern). The engine replays bars
        # in per-instrument batches, so buffers are ragged while the last
        # instrument catches up; all series share one calendar, so the first
        # min_len entries are date-aligned and causal.
        min_len = min(len(v) for v in self.daily_closes.values())
        closes_df = pd.DataFrame({k: v[:min_len] for k, v in self.daily_closes.items()})
        volumes_df = pd.DataFrame({k: v[:min_len] for k, v in self.daily_volumes.items()})
        fundings_df = pd.DataFrame({k: v[:min_len] for k, v in self.daily_fundings.items()})

        # 2. Pure VectorFlow allocation generator
        target_weights = compute_propr_cppi_allocations(
            closes=closes_df,
            volumes=volumes_df,
            fundings=fundings_df,
            current_equity=current_equity,
            static_floor=self.cfg.static_floor,
            cushion_multiplier=self.cfg.cushion_multiplier,
            gear_cap=self.cfg.gear_cap,
            params={
                "top_assets_count": self.cfg.top_assets_count,
                "max_asset_weight": self.cfg.max_asset_weight,
                "use_vol_haircut": self.cfg.use_vol_haircut,
                "vol_haircut_threshold": self.cfg.vol_haircut_threshold,
                "use_cushion_ratchet": self.cfg.use_cushion_ratchet,
                "max_ratchet_gear": self.cfg.max_ratchet_gear,
            },
        )
        self.last_target_weights = {k: float(v) for k, v in target_weights.items()}
        self.last_rebalance_equity = float(current_equity)
        self.rebalance_count += 1
        self.last_rebalance_bars = int(len(closes_df))

        # 3. Calculate target notional per asset and rebalance deltas
        for inst_str, target_weight in target_weights.items():
            inst_id = InstrumentId.from_str(inst_str)
            target_notional = current_equity * target_weight
            
            # Current position value (net_position + last bar mark; mirrors
            # the proven pca_sprinter pattern for this Nautilus version)
            current_qty = float(self.portfolio.net_position(inst_id))
            ref_bar = self.cache.bar(BarType.from_str(f"{inst_str}-1-DAY-LAST-EXTERNAL"))
            ref_price = float(ref_bar.close) if ref_bar is not None else 0.0
            current_notional = current_qty * ref_price
            
            drift = abs(target_notional - current_notional) / max(current_equity, 1e-12)
            should_rebalance = (
                (current_notional == 0.0 and abs(target_weight) > 0.005)
                or (abs(target_weight) <= 0.001 and abs(current_notional) > 0.0)
                or (drift > self.cfg.rebalance_tolerance)
            )
            if should_rebalance:
                delta_notional = target_notional - current_notional
                self._submit_target_delta(inst_id, delta_notional)

    def _submit_target_delta(self, instrument_id: InstrumentId, delta_notional: float) -> None:
        """Submits delta IOC order through Nautilus risk engine."""
        if self.cache is None:
            return
        instrument = self.cache.instrument(instrument_id)
        if instrument is None:
            return

        side = OrderSide.BUY if delta_notional > 0 else OrderSide.SELL
        last_px = float(self.cache.bar(BarType.from_str(f"{instrument_id.value}-1-DAY-LAST-EXTERNAL")).close)
        shares = abs(delta_notional) / max(last_px, 1e-12)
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
        self.log.info(f"Rebalance order submitted: {side.name} {qty} {instrument_id.value} (~${abs(delta_notional):,.2f})")

    def _emergency_flatten_book(self, reason: str) -> None:
        """Cancels all pending orders and market-closes all open positions."""
        self.cancel_all_orders()
        self.close_all_positions()
        self.log.error(f"EMERGENCY FLATTEN EXECUTED: {reason}")
