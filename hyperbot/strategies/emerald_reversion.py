#!/usr/bin/env python3
"""
NautilusTrader Strategy for Emerald 2025 Market-Neutral Macro Reversion
======================================================================
Academic Source:
  "Unravelling cross-sectional patterns in cryptocurrencies: a four-factor asset pricing model"
  (Emerald Studies in Economics and Finance, 2025)

Streamlined, native NautilusTrader event-driven implementation:
1. Daily 00:00 UTC rebalance.
2. Macro Bear Regime Activation (BTC < 50 SMA).
3. 3-day Cross-Sectional Idiosyncratic Reversion (Long Top-3 oversold, Short Top-3 overbought).
4. Sized by Inverse Downside Semi-Variance (Sortino Risk Parity) with Dollar Neutrality.
5. Carver 5% churn deadband on order execution.
6. Sub-millisecond high-frequency intraday circuit breaker (-0.80% / -80 bps from 00:00 UTC).
7. Target Profit Milestone Lock-in (+$2,500 / $27,500 auto-halt).
8. Static Floor Breaker ($23,500 hard halt).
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

from vectorflow.strategies.emerald_reversion import compute_emerald_reversion_weights

# Constants
DEFAULT_INITIAL_CAPITAL: float = 25000.0
DEFAULT_STATIC_FLOOR: float = 23500.0
DEFAULT_TARGET_PROFIT_HALT: float = 27500.0
DEFAULT_GROSS_GEAR: float = 0.40
DEFAULT_DAILY_LOSS_LIMIT_BPS: int = 80  # -0.80% SOD circuit breaker
DEFAULT_REBALANCE_TOLERANCE: float = 0.04  # 4% Carver churn control
DEFAULT_LOOKBACK_DAYS: int = 3
DEFAULT_PAIRS_COUNT: int = 3
DEFAULT_MACRO_SMA: int = 50

DEFAULT_INSTRUMENTS: Tuple[str, ...] = (
    "BTCUSDT-PERP.BYBIT", "ETHUSDT-PERP.BYBIT", "SOLUSDT-PERP.BYBIT",
    "DOGEUSDT-PERP.BYBIT", "AVAXUSDT-PERP.BYBIT", "NEARUSDT-PERP.BYBIT",
    "LINKUSDT-PERP.BYBIT", "BNBUSDT-PERP.BYBIT", "ADAUSDT-PERP.BYBIT",
    "APTUSDT-PERP.BYBIT", "ARBUSDT-PERP.BYBIT", "INJUSDT-PERP.BYBIT",
    "LDOUSDT-PERP.BYBIT", "OPUSDT-PERP.BYBIT", "SUIUSDT-PERP.BYBIT",
    "TIAUSDT-PERP.BYBIT", "UNIUSDT-PERP.BYBIT",
)


class EmeraldReversionConfig(StrategyConfig, frozen=True):
    """Configuration for the EmeraldReversionStrategy."""

    instrument_ids: Tuple[str, ...] = DEFAULT_INSTRUMENTS
    venue: str = "BYBIT"
    initial_capital: float = DEFAULT_INITIAL_CAPITAL
    static_floor: float = DEFAULT_STATIC_FLOOR
    target_profit_halt: float = DEFAULT_TARGET_PROFIT_HALT
    gross_gear: float = DEFAULT_GROSS_GEAR
    daily_loss_limit_bps: int = DEFAULT_DAILY_LOSS_LIMIT_BPS
    rebalance_tolerance: float = DEFAULT_REBALANCE_TOLERANCE
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    pairs_count: int = DEFAULT_PAIRS_COUNT
    macro_sma_window: int = DEFAULT_MACRO_SMA
    btc_instrument: str = "BTCUSDT-PERP.BYBIT"


class EmeraldReversionStrategy(Strategy):
    """
    NautilusTrader production implementation of the Emerald 2025 Market-Neutral Reversion Strategy.
    """

    def __init__(self, config: EmeraldReversionConfig) -> None:
        super().__init__(config)
        self.cfg: EmeraldReversionConfig = config
        self._target_instruments: List[InstrumentId] = [
            InstrumentId.from_str(i) for i in config.instrument_ids
        ]
        self._btc_instrument: InstrumentId = InstrumentId.from_str(config.btc_instrument)
        
        # State variables
        self._history_closes: Dict[InstrumentId, List[float]] = {
            inst: [] for inst in self._target_instruments
        }
        self._history_timestamps: List[pd.Timestamp] = []
        
        self._sod_equity: float = config.initial_capital
        self._current_day_utc: Optional[int] = None
        self._is_halted: bool = False
        self._halt_reason: Optional[str] = None
        
        self._current_target_weights: Dict[InstrumentId, float] = {
            inst: 0.0 for inst in self._target_instruments
        }

    def on_start(self) -> None:
        self.log.info(
            f"EmeraldReversionStrategy started with {len(self._target_instruments)} instruments. "
            f"Static Floor: ${self.cfg.static_floor:,.2f} | Target Halt: ${self.cfg.target_profit_halt:,.2f}"
        )
        for inst_id in self._target_instruments:
            self.subscribe_bars(
                BarType.from_str(f"{inst_id.value}-1-DAY-LAST-INTERNAL")
            )
            self.subscribe_quote_ticks(inst_id)

    def on_stop(self) -> None:
        self.log.info(f"EmeraldReversionStrategy stopped. Reason: {self._halt_reason or 'Normal stop'}")

    def on_quote_tick(self, tick: QuoteTick) -> None:
        """High-frequency real-time risk guardian."""
        if self._is_halted:
            return
            
        account = self.portfolio.account(Venue(self.cfg.venue))
        if account is None:
            return
            
        current_equity = float(account.balance_total().as_double())
        
        # 1. Milestone Target Profit Lock-in
        if current_equity >= self.cfg.target_profit_halt:
            self._halt_trading(f"TARGET_PROFIT_REACHED: Equity=${current_equity:,.2f} >= ${self.cfg.target_profit_halt:,.2f}")
            return
            
        # 2. Static Floor Hard Breaker
        if current_equity <= self.cfg.static_floor:
            self._halt_trading(f"STATIC_FLOOR_BREACHED: Equity=${current_equity:,.2f} <= ${self.cfg.static_floor:,.2f}")
            return
            
        # 3. Start-of-Day Intraday Circuit Breaker
        sod_loss_bps = ((self._sod_equity - current_equity) / self._sod_equity) * 10000.0
        if sod_loss_bps >= self.cfg.daily_loss_limit_bps:
            self._flatten_intraday(f"SOD_CIRCUIT_BREAKER_TRIPPED: Intraday Loss={sod_loss_bps:.1f} bps >= {self.cfg.daily_loss_limit_bps} bps")
            return

    def on_bar(self, bar: Bar) -> None:
        """Daily 00:00 UTC rebalance."""
        inst = bar.bar_type.instrument_id
        if inst not in self._history_closes:
            return
            
        close_px = float(bar.close.as_double())
        self._history_closes[inst].append(close_px)
        
        # Track days
        bar_dt = pd.to_datetime(bar.ts_init, unit="ns", utc=True)
        if self._current_day_utc != bar_dt.day:
            self._current_day_utc = bar_dt.day
            account = self.portfolio.account(Venue(self.cfg.venue))
            if account:
                self._sod_equity = float(account.balance_total().as_double())
            self._execute_daily_rebalance(bar_dt)

    def _execute_daily_rebalance(self, current_dt: pd.Timestamp) -> None:
        if self._is_halted:
            return
            
        min_len = min(len(v) for v in self._history_closes.values())
        min_required = max(self.cfg.macro_sma_window, self.cfg.lookback_days + 1, 30)
        if min_len < min_required:
            return
            
        # Build closes dataframe
        recent_window = max(self.cfg.macro_sma_window, self.cfg.lookback_days) + 5
        closes_data = {
            inst.symbol.value: self._history_closes[inst][-recent_window:]
            for inst in self._target_instruments
        }
        closes_df = pd.DataFrame(closes_data)
        
        # Compute weights via vectorflow
        target_weights_df = compute_emerald_reversion_weights(
            closes=closes_df,
            lookback_days=self.cfg.lookback_days,
            pairs_count=self.cfg.pairs_count,
            gross_gear=self.cfg.gross_gear,
            deadband=self.cfg.rebalance_tolerance,
            macro_sma_window=self.cfg.macro_sma_window,
            btc_symbol=self._btc_instrument.symbol.value,
            enable_challenge_lockin=False, # Handled by quote tick daemon
        )
        
        latest_row = target_weights_df.iloc[-1]
        new_targets: Dict[InstrumentId, float] = {}
        for inst in self._target_instruments:
            sym = inst.symbol.value
            new_targets[inst] = float(latest_row.get(sym, 0.0))
            
        # Submit orders with Carver churn deadband
        self._rebalance_to_weights(new_targets)

    def _rebalance_to_weights(self, new_targets: Dict[InstrumentId, float]) -> None:
        account = self.portfolio.account(Venue(self.cfg.venue))
        if account is None:
            return
        total_equity = float(account.balance_total().as_double())
        
        for inst, target_w in new_targets.items():
            curr_w = self._current_target_weights.get(inst, 0.0)
            if abs(target_w - curr_w) < self.cfg.rebalance_tolerance:
                continue
                
            instrument = self.cache.instrument(inst)
            if instrument is None:
                continue
                
            last_quote = self.cache.quote_tick(inst)
            if last_quote is None:
                continue
                
            mid_price = float((last_quote.bid_price.as_double() + last_quote.ask_price.as_double()) / 2.0)
            target_value = target_w * total_equity
            target_qty = target_value / mid_price
            
            position = self.portfolio.position(inst)
            current_qty = float(position.quantity.as_double()) if position else 0.0
            if position and position.side == OrderSide.SELL:
                current_qty = -current_qty
                
            delta_qty = target_qty - current_qty
            if abs(delta_qty * mid_price) < 10.0:  # Minimum notional $10
                continue
                
            side = OrderSide.BUY if delta_qty > 0 else OrderSide.SELL
            qty_rounded = round(abs(delta_qty), instrument.size_precision)
            
            order = self.order_factory.market(
                instrument_id=inst,
                order_side=side,
                quantity=Quantity.from_str(str(qty_rounded)),
                time_in_force=TimeInForce.IOC,
            )
            self.submit_order(order)
            self._current_target_weights[inst] = target_w

    def _flatten_intraday(self, reason: str) -> None:
        self.log.warning(f"FLATTENING INTRADAY: {reason}")
        self.cancel_all_orders()
        self.close_all_positions()
        for inst in self._target_instruments:
            self._current_target_weights[inst] = 0.0

    def _halt_trading(self, reason: str) -> None:
        self.log.critical(f"PERMANENT TRADING HALT: {reason}")
        self._is_halted = True
        self._halt_reason = reason
        self._flatten_intraday(reason)
        self.stop()
