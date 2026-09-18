#!/usr/bin/env python3
"""
NautilusTrader Strategy for PCA Eigenvector Dispersion + Active Bear Sleeve & Prop Sprinter
==========================================================================================
Streamlined, native NautilusTrader event-driven implementation:
1. Rolling 60-day PCA PC1 Factor Filtering + Cross-Sectional Momentum.
2. Sortino Downside Risk Parity weighting.
3. Overcrowded funding penalty (>80th percentile) and weekend liquidity scaling.
4. Active Relative-Value Bear Sleeve (Long BTC +0.20 / Short weakest 2 alts -0.10) when BTC < 50 SMA.
5. Dynamic CPPI Cushion Gearing (0.75x gear cap, $23,500 static floor).
6. Sub-millisecond high-frequency intraday circuit breaker (-0.80% / -80 bps from 00:00 UTC).
7. Target Profit Milestone Lock-in (+$2,500 / $27,500 auto-halt).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType, QuoteTick
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

from vectorflow.strategies.pca_dispersion import compute_pca_filtered_weights

# Core Architecture Constants
DEFAULT_INITIAL_CAPITAL: float = 25000.0
DEFAULT_STATIC_FLOOR: float = 23500.0
DEFAULT_TARGET_PROFIT_HALT: float = 27500.0
DEFAULT_CUSHION_MULTIPLIER: float = 4.0
DEFAULT_GEAR_CAP: float = 0.75
DEFAULT_DAILY_LOSS_LIMIT_BPS: int = 80  # -0.80% SOD circuit breaker
DEFAULT_REBALANCE_TOLERANCE: float = 0.05  # 5% Carver churn control
DEFAULT_TOP_ASSETS: int = 4
DEFAULT_MOMENTUM_LOOKBACK: int = 20
DEFAULT_PCA_LOOKBACK: int = 60
DEFAULT_MACRO_GATE_WINDOW: int = 50

DEFAULT_INSTRUMENTS: Tuple[str, ...] = (
    "BTCUSDT-PERP.BYBIT", "ETHUSDT-PERP.BYBIT", "SOLUSDT-PERP.BYBIT",
    "DOGEUSDT-PERP.BYBIT", "AVAXUSDT-PERP.BYBIT", "NEARUSDT-PERP.BYBIT",
    "LINKUSDT-PERP.BYBIT", "BNBUSDT-PERP.BYBIT", "ADAUSDT-PERP.BYBIT",
    "APTUSDT-PERP.BYBIT",
)


class PcaSprinterConfig(StrategyConfig, frozen=True):
    """Configuration for the PcaSprinterStrategy."""

    instrument_ids: Tuple[str, ...] = DEFAULT_INSTRUMENTS
    venue: str = "BYBIT"
    initial_capital: float = DEFAULT_INITIAL_CAPITAL
    static_floor: float = DEFAULT_STATIC_FLOOR
    target_profit_halt: float = DEFAULT_TARGET_PROFIT_HALT
    cushion_multiplier: float = DEFAULT_CUSHION_MULTIPLIER
    gear_cap: float = DEFAULT_GEAR_CAP
    daily_loss_limit_bps: int = DEFAULT_DAILY_LOSS_LIMIT_BPS
    rebalance_tolerance: float = DEFAULT_REBALANCE_TOLERANCE
    top_assets_count: int = DEFAULT_TOP_ASSETS
    momentum_lookback: int = DEFAULT_MOMENTUM_LOOKBACK
    pca_lookback: int = DEFAULT_PCA_LOOKBACK
    macro_gate_window: int = DEFAULT_MACRO_GATE_WINDOW
    use_funding_filter: bool = True
    use_weekend_haircut: bool = False
    use_bear_sleeve: bool = True
    funding_lookup: Optional[Dict[str, Dict[pd.Timestamp, float]]] = None
    bar_timeframe: str = "1-DAY"


class PcaSprinterStrategy(Strategy):
    """
    Production NautilusTrader strategy executing the PCA Dispersion Sprinter alpha.
    """

    def __init__(self, config: PcaSprinterConfig) -> None:
        super().__init__(config)
        self.cfg = config
        self.venue = Venue(config.venue)

        # In-memory daily OHLC and funding buffers
        self.daily_closes: Dict[str, List[float]] = {inst: [] for inst in config.instrument_ids}
        self.daily_fundings: Dict[str, List[float]] = {inst: [] for inst in config.instrument_ids}
        self.bar_timestamps: List[pd.Timestamp] = []
        self.last_prices: Dict[str, float] = {}
        self.current_day: Optional[Any] = None
        self.equity_history: List[Tuple[pd.Timestamp, float]] = []
        self._last_equity_ts_init: int = 0

        # Risk state variables
        self.sod_equity: float = config.initial_capital
        self.current_gear: float = 0.0
        self.circuit_breaker_triggered: bool = False
        self.target_reached: bool = False
        self.seen_instruments_today: set[str] = set()

    def on_start(self) -> None:
        """Subscribe to external bars and live quote ticks."""
        for inst_str in self.cfg.instrument_ids:
            inst_id = InstrumentId.from_str(inst_str)
            self.subscribe_bars(BarType.from_str(f"{inst_str}-{self.cfg.bar_timeframe}-LAST-EXTERNAL"))
            self.subscribe_quote_ticks(inst_id)

        account = self.portfolio.account(self.venue)
        if account is not None:
            self.sod_equity = float(account.balance_total())
        self.equity_history = []
        self._last_equity_ts_init = 0
        self.log.info(
            f"PcaSprinterStrategy started on {self.venue.value} ({self.cfg.bar_timeframe}). "
            f"Baseline SOD equity: ${self.sod_equity:,.2f} | Floor: ${self.cfg.static_floor:,.2f} | "
            f"Target: ${self.cfg.target_profit_halt:,.2f} | Gear Cap: {self.cfg.gear_cap:.2f}x"
        )

    def on_bar(self, bar: Bar) -> None:
        """Accumulates bar and executes daily rebalance and continuous risk monitoring."""
        if self.target_reached:
            return

        inst_str = bar.bar_type.instrument_id.value
        self.last_prices[inst_str] = float(bar.close)

        # Risk daemon: monitor mark equity on every bar arrival
        account = self.portfolio.account(self.venue)
        current_equity = float(account.balance_total()) if account else self.sod_equity

        # Record chronological equity curve at each unique timestamp
        if bar.ts_init > self._last_equity_ts_init:
            self._last_equity_ts_init = bar.ts_init
            ts = pd.Timestamp(bar.ts_init, unit="ns", tz="UTC")
            self.equity_history.append((ts, current_equity))
        else:
            ts = None

        ts_sec = bar.ts_init // 1_000_000_000
        bar_day = ts_sec // 86400

        # Day transition handling: resets SOD equity baseline and clears intraday circuit breaker at 00:00 UTC
        if self.current_day is None:
            self.current_day = bar_day

        if bar_day != self.current_day:
            self.current_day = bar_day
            self.seen_instruments_today.clear()
            self.sod_equity = current_equity
            if not self.target_reached and current_equity > self.cfg.static_floor:
                self.circuit_breaker_triggered = False

        if self.check_risk_thresholds(current_equity):
            return

        # Rebalance signal condition: daily bar OR 00:00 UTC on hourly bars
        is_rebalance_bar = (self.cfg.bar_timeframe == "1-DAY") or ((ts_sec // 3600) % 24 == 0)
        if is_rebalance_bar:
            if ts is None:
                ts = pd.Timestamp(bar.ts_init, unit="ns", tz="UTC")
            if inst_str in self.daily_closes:
                self.daily_closes[inst_str].append(float(bar.close))
                f_val = 0.0001
                if self.cfg.funding_lookup and inst_str in self.cfg.funding_lookup:
                    f_val = self.cfg.funding_lookup[inst_str].get(ts, 0.0001)
                self.daily_fundings[inst_str].append(f_val)
                self.seen_instruments_today.add(inst_str)

            if not self.bar_timestamps or ts > self.bar_timestamps[-1]:
                self.bar_timestamps.append(ts)

            # Trigger rebalance only when all instruments in universe have received today's daily bar
            if len(self.seen_instruments_today) >= len(self.cfg.instrument_ids):
                self.seen_instruments_today.clear()
                min_bars = min(len(v) for v in self.daily_closes.values())
                req_bars = max(self.cfg.pca_lookback, self.cfg.macro_gate_window) + 2

                if min_bars >= req_bars:
                    self._execute_daily_rebalance(ts)

    def flatten_book(self) -> None:
        """Cancels all open orders and market-closes all open positions across the universe."""
        if self.trader_id is None:
            # Offline or preflight test before engine attachment
            return
        for inst_str in self.cfg.instrument_ids:
            inst_id = InstrumentId.from_str(inst_str)
            self.cancel_all_orders(instrument_id=inst_id)
            self.close_all_positions(instrument_id=inst_id)

    def check_risk_thresholds(self, current_equity: float) -> bool:
        """
        Evaluates equity against audited risk barriers:
        1. Target Profit Milestone Lock-in (+10% / $27,500).
        2. Static Drawdown Floor Breach (-6% / $23,500).
        3. Pre-emptive Intraday SOD Circuit Breaker (-80 bps).
        Returns True if trading is halted or locked in.
        """
        if self.target_reached:
            return True

        # 1. Check Target Profit Milestone Lock-in (+10%)
        if current_equity >= self.cfg.target_profit_halt:
            self.target_reached = True
            self.flatten_book()
            self.log.info(
                f"TARGET PROFIT MILESTONE REACHED: Equity ${current_equity:,.2f} >= "
                f"${self.cfg.target_profit_halt:,.2f}! Positions flattened and locked in."
            )
            return True

        # 2. Check Static Drawdown Floor Breach (-6%)
        if current_equity <= self.cfg.static_floor:
            self.circuit_breaker_triggered = True
            self.flatten_book()
            self.log.error(
                f"STATIC FLOOR BREACH: Equity ${current_equity:,.2f} <= "
                f"${self.cfg.static_floor:,.2f}! Trading halted."
            )
            return True

        # 3. Check Pre-emptive Intraday SOD Circuit Breaker (-80 bps)
        sod_loss_bps = ((current_equity - self.sod_equity) / max(self.sod_equity, 1e-12)) * 10000.0
        if sod_loss_bps <= -self.cfg.daily_loss_limit_bps:
            self.circuit_breaker_triggered = True
            self.flatten_book()
            self.log.warning(
                f"PRE-EMPTIVE CIRCUIT BREAKER TRIGGERED: Intraday SOD drawdown {sod_loss_bps:.1f} bps "
                f"exceeds -{self.cfg.daily_loss_limit_bps} bps limit! Flattening book."
            )
            return True

        return False

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """
        Sub-millisecond High-Frequency Intraday Risk Daemon.
        Monitors mark equity against:
        1. Pre-emptive -0.80% (-80 bps) Start-of-Day Circuit Breaker.
        2. +$2,500 (+10.0%) Target Profit Milestone Halt.
        3. Static -6.0% Drawdown Floor ($23,500).
        """
        account = self.portfolio.account(self.venue)
        if account is None:
            return
        current_equity = float(account.balance_total())
        self.check_risk_thresholds(current_equity)

    def _execute_daily_rebalance(self, ts: pd.Timestamp) -> None:
        """Computes PCA dispersion weights with dynamic CPPI gearing and executes rebalancing."""
        account = self.portfolio.account(self.venue)
        current_equity = float(account.balance_total()) if account else self.sod_equity

        # Check risk barriers (profit milestone lock-in or floor breach)
        if self.check_risk_thresholds(current_equity):
            return

        # Reset daily SOD baseline and daily breaker flag at 00:00 UTC
        self.sod_equity = current_equity
        if not self.target_reached and current_equity > self.cfg.static_floor:
            self.circuit_breaker_triggered = False

        if self.circuit_breaker_triggered or self.target_reached:
            return

        # Dynamic CPPI Cushion Gearing
        cushion = max(0.0, current_equity - self.cfg.static_floor)
        cushion_ratio = cushion / max(self.cfg.initial_capital, 1.0)
        active_gear = min(self.cfg.gear_cap, cushion_ratio * self.cfg.cushion_multiplier)
        self.current_gear = active_gear

        if active_gear <= 0.0:
            self.log.warning(f"Cushion is exhausted (${cushion:,.2f}). Gear set to 0.0. Flattening.")
            self.flatten_book()
            return

        # Build clean panel DataFrames using trailing window (fast O(1) PCA calculation)
        symbol_map = {inst: inst.split(".")[0].replace("-PERP", "") for inst in self.cfg.instrument_ids}
        min_bars = min(len(v) for v in self.daily_closes.values())
        window = max(self.cfg.pca_lookback, self.cfg.macro_gate_window, self.cfg.momentum_lookback) + 5
        start_idx = max(0, min_bars - window)
        idx = self.bar_timestamps[start_idx:min_bars]
        
        closes_dict = {symbol_map[k]: v[start_idx:min_bars] for k, v in self.daily_closes.items()}
        fundings_dict = {symbol_map[k]: v[start_idx:min_bars] for k, v in self.daily_fundings.items()}
        
        closes_df = pd.DataFrame(closes_dict, index=idx)
        daily_rets = closes_df.pct_change().fillna(0.0)
        fundings_df = pd.DataFrame(fundings_dict, index=idx)

        # Generate portfolio weights using VectorFlow PCA Dispersion module
        weights_df = compute_pca_filtered_weights(
            closes=closes_df,
            daily_returns=daily_rets,
            fundings=fundings_df,
            top_n=self.cfg.top_assets_count,
            momentum_lookback=self.cfg.momentum_lookback,
            pca_lookback=self.cfg.pca_lookback,
            macro_gate_window=self.cfg.macro_gate_window,
            use_funding_filter=self.cfg.use_funding_filter,
            use_weekend_haircut=self.cfg.use_weekend_haircut,
            use_bear_sleeve=self.cfg.use_bear_sleeve,
            gross_cap=active_gear,
        )

        latest_weights = weights_df.iloc[-1].to_dict()

        # Execute target rebalancing deltas with Carver churn deadband
        for inst_str in self.cfg.instrument_ids:
            sym = symbol_map[inst_str]
            target_weight = latest_weights.get(sym, 0.0)
            target_notional = current_equity * target_weight

            inst_id = InstrumentId.from_str(inst_str)
            last_price = self.last_prices.get(inst_str, 0.0)
            if last_price <= 0.0:
                bar = self.cache.bar(BarType.from_str(f"{inst_id.value}-{self.cfg.bar_timeframe}-LAST-EXTERNAL"))
                last_price = float(bar.close) if bar is not None else 0.0
            if last_price <= 0.0:
                continue

            current_qty = float(self.portfolio.net_position(inst_id))
            current_notional = current_qty * last_price

            drift = abs(target_notional - current_notional) / max(current_equity, 1.0)
            should_rebalance = (
                (abs(current_notional) == 0.0 and abs(target_weight) > 0.005)
                or (abs(target_weight) <= 0.001 and abs(current_notional) > 0.0)
                or (drift > self.cfg.rebalance_tolerance)
            )

            if should_rebalance:
                delta_notional = target_notional - current_notional
                self._submit_delta_order(inst_id, delta_notional, last_price)

    def _submit_delta_order(self, instrument_id: InstrumentId, delta_notional: float, last_price: float) -> None:
        """Constructs and submits market order for target delta notional."""
        instrument = self.cache.instrument(instrument_id)
        if instrument is None or last_price <= 0.0:
            return

        shares = abs(delta_notional) / last_price
        qty = instrument.make_qty(Quantity.from_str(f"{shares:.4f}"))
        if qty <= 0:
            return

        side = OrderSide.BUY if delta_notional > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=instrument_id,
            order_side=side,
            quantity=qty,
            time_in_force=TimeInForce.IOC,
        )
        self.submit_order(order)
        self.log.info(
            f"Rebalance Order: {side.name} {qty} {instrument_id.value} "
            f"~${abs(delta_notional):,.2f} @ ${last_price:,.2f}"
        )
