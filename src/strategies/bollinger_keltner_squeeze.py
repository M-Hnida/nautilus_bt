from collections import deque

import numpy as np
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarSpecification, BarType
from nautilus_trader.model.enums import (
    AggregationSource,
    BarAggregation,
    OrderSide,
    PriceType,
    TimeInForce,
)
from nautilus_trader.model.identifiers import InstrumentId

# from nautilus_trader.backtest.models import FeeModel
from nautilus_trader.trading.strategy import Strategy

# --- INDICATORS ---


class BollingerBands:
    """
    Optimized Bollinger Bands implementation.
    """

    def __init__(self, period: int = 20, multiplier: float = 2.0):
        self.period = period
        self.multiplier = multiplier
        self.buffer: deque[float] = deque(maxlen=period)
        self.initialized = False

        # Outputs
        self.upper: float = 0.0
        self.lower: float = 0.0
        self.middle: float = 0.0

    def update(self, close: float) -> None:
        self.buffer.append(close)

        if len(self.buffer) < self.period:
            return

        # Using numpy for vectorized calc is cleaner
        prices = np.array(self.buffer)
        self.middle = np.mean(prices)
        std_dev = np.std(
            prices
        )  # Population std dev implies ddof=0, typically used in TA

        self.upper = self.middle + (self.multiplier * std_dev)
        self.lower = self.middle - (self.multiplier * std_dev)
        self.initialized = True


class KeltnerChannel:
    """
    Keltner Channel implementation using EMA for Center and SMA-ATR for width.
    """

    def __init__(self, period: int = 20, multiplier: float = 1.5):
        self.period = period
        self.multiplier = multiplier
        self.initialized = False

        # EMA State
        self.ema: float | None = None
        self.ema_alpha = 2.0 / (period + 1)

        # ATR State
        self._prev_close: float | None = None
        self._tr_buffer: deque[float] = deque(maxlen=period)
        self.atr: float = 0.0

        # Outputs
        self.upper: float = 0.0
        self.lower: float = 0.0

    def update(self, high: float, low: float, close: float) -> None:
        # 1. Calculate True Range
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(
                high - low, abs(high - self._prev_close), abs(low - self._prev_close)
            )

        self._prev_close = close
        self._tr_buffer.append(tr)

        # 2. Update EMA (Middle Line)
        if self.ema is None:
            self.ema = close
        else:
            self.ema = (close - self.ema) * self.ema_alpha + self.ema

        # 3. Calculate Bands if enough data
        if len(self._tr_buffer) == self.period:
            # Simple Average of TR for ATR (Common in Keltner Channels)
            self.atr = sum(self._tr_buffer) / self.period

            self.upper = self.ema + (self.multiplier * self.atr)
            self.lower = self.ema - (self.multiplier * self.atr)
            self.initialized = True


# --- STRATEGY ---


class BollingerKeltnerSqueezeConfig(StrategyConfig, frozen=True):
    instrument_id: str
    bar_duration: int = 15
    bar_aggregation: str = "MINUTE"  # Simplified config type

    # Strategy Params
    bb_period: int = 20
    bb_mult: float = 2.0
    kc_period: int = 20
    kc_mult: float = 1.5

    # Risk Management
    risk_per_trade: float = 0.01  # 1% risk per trade
    atr_period: int = 14
    atr_sl_multiplier: float = 1.5  # SL = ATR * multiplier

    # FTMO Risk Limits
    max_daily_loss_pct: float = 0.05
    max_total_drawdown_pct: float = 0.10
    starting_balance: float = 100_000.0

    # Time Filters (UTC hours)
    trading_start_hour: int = 8  # 8:00 UTC = London open
    trading_end_hour: int = 16  # 16:00 UTC = NY afternoon

    # Position Management
    scale_out_profit_multiple: float = 1.5  # Scale out at 1.5x ATR profit
    scale_out_ratio: float = 0.5  # Close 50% when scaling out


class BollingerKeltnerSqueeze(Strategy):
    """
    FTMO-Compliant Bollinger Keltner Squeeze Strategy:

    1. WAIT while BB is inside KC (Squeeze).
    2. ENTER when Price breaks out AND Squeeze releases.
    3. MANAGE risk with proper position sizing and FTMO limits.
    4. EXIT with confirmation and scale-out management.
    """

    def __init__(self, config: BollingerKeltnerSqueezeConfig):
        super().__init__(config)
        self.instrument_id = InstrumentId.from_str(config.instrument_id)

        # Indicators
        self.bb = BollingerBands(period=config.bb_period, multiplier=config.bb_mult)
        self.kc = KeltnerChannel(period=config.kc_period, multiplier=config.kc_mult)
        self.atr = AverageTrueRange(period=config.atr_period)

        # State
        self.in_squeeze = False
        self.entry_price: float | None = None
        self.scaled_out = False

        # Risk Management State
        self.trading_enabled = True
        self.daily_start_equity = config.starting_balance
        self.current_day = None
        self.peak_equity = config.starting_balance

    def on_start(self):
        self.instrument = self.cache.instrument(self.instrument_id)

        # Parsing Enum from string config for safety
        agg_enum = BarAggregation[self.config.bar_aggregation]

        self.bar_type = BarType(
            self.instrument_id,
            BarSpecification(self.config.bar_duration, agg_enum, PriceType.LAST),
            AggregationSource.EXTERNAL,
        )
        self.subscribe_bars(self.bar_type)

    def on_bar(self, bar: Bar):
        # Data Extraction
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        # Update Indicators
        self.bb.update(close)
        self.kc.update(high, low, close)
        self.atr.update(bar)

        # Warm-up check
        if (
            not self.bb.initialized
            or not self.kc.initialized
            or not self.atr.initialized
        ):
            return

        # --- RISK MANAGEMENT CHECKS ---

        # 1. Check FTMO Daily Loss Limit
        if not self._check_daily_limit():
            return

        # 2. Check FTMO Total Drawdown Limit
        if not self._check_total_drawdown():
            return

        # 3. Check Time Filter
        if not self._is_tradeable_time(bar.ts_init):
            return

        # --- EXIT LOGIC (with confirmation) ---

        if not self.portfolio.is_flat(self.instrument_id):
            self._manage_position(close, high, low)
            # Don't enter new positions if we're managing existing ones
            return

        # --- ENTRY LOGIC ---

        # 1. Check Squeeze Condition (BB completely inside KC)
        current_squeeze = (self.bb.upper < self.kc.upper) and (
            self.bb.lower > self.kc.lower
        )

        # 2. Update State & Log
        if current_squeeze:
            if not self.in_squeeze:
                self.log.info(
                    f"🟢 SQUEEZE START: Volatility Compression detected on {bar.ts_init}"
                )
            self.in_squeeze = True
        else:
            # 3. Squeeze Firing Logic (Transition from True to False)
            if self.in_squeeze:
                self.log.info("🔴 SQUEEZE FIRED (Expansion detected)")

                # Check Direction for Entry
                # Only enter if we are flat
                if self.portfolio.is_flat(self.instrument_id):
                    # If price is breaking the Upper Keltner Channel -> Long
                    if close > self.kc.upper:
                        self._entry_long(close, high, low)
                    # If price is breaking the Lower Keltner Channel -> Short
                    elif close < self.kc.lower:
                        self._entry_short(close, high, low)

                self.in_squeeze = False

    def _check_daily_limit(self) -> bool:
        """
        Check if daily loss limit has been hit (FTMO: 5% max daily loss).
        """
        current_date = self.clock.utc_now().date()

        if current_date != self.current_day:
            self.current_day = current_date
            self.daily_start_equity = (
                self.portfolio.account(self.instrument_id.venue)
                .balance_total()
                .as_double()
            )

        current_equity = (
            self.portfolio.account(self.instrument_id.venue).balance_total().as_double()
        )

        daily_loss = (
            current_equity - self.daily_start_equity
        ) / self.daily_start_equity

        if daily_loss < -self.config.max_daily_loss_pct:
            self.trading_enabled = False
            self.log.warning(f"🚨 DAILY LIMIT HIT: {daily_loss:.2%} - Trading disabled")
            return False

        return True

    def _check_total_drawdown(self) -> bool:
        """
        Check if total drawdown limit has been hit (FTMO: 10% max total drawdown).
        """
        current_equity = (
            self.portfolio.account(self.instrument_id.venue).balance_total().as_double()
        )

        # Update peak equity
        if current_equity > self.peak_equity:
            self.peak_equity = current_equity

        total_drawdown = (current_equity - self.peak_equity) / self.peak_equity

        if total_drawdown < -self.config.max_total_drawdown_pct:
            self.trading_enabled = False
            self.log.warning(
                f"🚨 TOTAL DRAWDOWN LIMIT HIT: {total_drawdown:.2%} - Trading disabled"
            )
            return False

        return True

    def _is_tradeable_time(self, timestamp) -> bool:
        """
        Check if current time is within FTMO-friendly trading hours.
        Avoids news releases and low-liquidity periods.
        """
        hour = timestamp.hour

        # Trade only during London/NY overlap (8:00 - 16:00 UTC)
        # This avoids:
        # - Asian session flat (0:00-6:00 UTC)
        # - News releases (early London/NY opens)
        # - Rollover periods
        if not (self.config.trading_start_hour <= hour < self.config.trading_end_hour):
            return False

        return True

    def _calculate_position_size(self, stop_distance: float) -> float:
        """
        Calculate position size based on risk per trade and ATR-based stop loss.

        Formula: Position Size = Risk Amount / (Stop Distance * Point Value)
        """
        account_value = (
            self.portfolio.account(self.instrument_id.venue).balance_total().as_double()
        )

        risk_amount = account_value * self.config.risk_per_trade

        # Point value (value of 1 unit of price movement)
        point_value = self.instrument.price_increment.as_double()

        # Calculate quantity
        qty = risk_amount / (stop_distance * point_value)

        # Ensure minimum of 1 unit
        qty = max(1.0, qty)

        return qty

    def _calculate_stop_distance(self, is_long: bool, current_price: float) -> float:
        """
        Calculate stop loss distance based on ATR.
        """
        atr_value = self.atr.value.as_double()
        return atr_value * self.config.atr_sl_multiplier

    def _manage_position(self, close: float, high: float, low: float):
        """
        Manage existing position with improved exit logic and scale-out.
        """
        position = self.portfolio.position(self.instrument_id)
        if position is None:
            return

        is_long = position.side == OrderSide.BUY
        atr_value = self.atr.value.as_double()

        # Calculate profit/loss
        if self.entry_price is not None:
            if is_long:
                pnl = close - self.entry_price
            else:
                pnl = self.entry_price - close

            # Scale out at 1.5x ATR profit
            if not self.scaled_out and pnl > (
                self.config.scale_out_profit_multiple * atr_value
            ):
                self._scale_out_position()
                self.scaled_out = True
                self.log.info(f"📊 SCALED OUT at {close} (Profit: {pnl:.2f})")

        # Exit Logic with Confirmation
        # Don't just exit on mean reversion - wait for confirmation
        if is_long:
            # Exit Long if:
            # 1. Price falls below middle band AND
            # 2. Price closes below previous low (confirmation) OR
            # 3. Price breaks below lower band (strong reversal)
            if close < self.bb.middle:
                # Additional confirmation: check if momentum is against us
                if close < low or close < self.bb.lower:
                    self.close_all_positions(self.instrument_id)
                    self.log.info(
                        f"📉 LONG EXIT at {close} (Price < Basis with confirmation)"
                    )
                    self._reset_position_state()
        else:
            # Exit Short if:
            # 1. Price rises above middle band AND
            # 2. Price closes above previous high (confirmation) OR
            # 3. Price breaks above upper band (strong reversal)
            if close > self.bb.middle:
                # Additional confirmation: check if momentum is against us
                if close > high or close > self.bb.upper:
                    self.close_all_positions(self.instrument_id)
                    self.log.info(
                        f"📈 SHORT EXIT at {close} (Price > Basis with confirmation)"
                    )
                    self._reset_position_state()

    def _scale_out_position(self):
        """
        Scale out of position by closing a portion.
        """
        position = self.portfolio.position(self.instrument_id)
        if position is None:
            return

        # Calculate quantity to close
        qty_to_close = position.quantity * self.config.scale_out_ratio

        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL
            if position.side == OrderSide.BUY
            else OrderSide.BUY,
            quantity=qty_to_close,
            time_in_force=TimeInForce.GTC,
        )

        self.submit_order(order)

    def _reset_position_state(self):
        """
        Reset position-related state variables.
        """
        self.entry_price = None
        self.scaled_out = False

    def _entry_long(self, price: float, high: float, low: float):
        """
        Enter long position with proper risk management.
        """
        if not self.trading_enabled:
            self.log.warning("Trading disabled - cannot enter long position")
            return

        if not self.portfolio.is_flat(self.instrument_id):
            return

        # Calculate stop distance
        stop_distance = self._calculate_stop_distance(is_long=True, current_price=price)

        # Calculate position size based on risk
        qty = self._calculate_position_size(stop_distance)

        # Create order
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.BUY,
            quantity=self.instrument.make_qty(qty),
            time_in_force=TimeInForce.GTC,
        )

        self.submit_order(order)
        self.entry_price = price
        self.scaled_out = False
        self.log.info(
            f"🚀 LONG ENTRY at {price:.5f} | "
            f"Qty: {qty:.2f} | "
            f"ATR: {self.atr.value.as_double():.5f} | "
            f"Stop Distance: {stop_distance:.5f}"
        )

    def _entry_short(self, price: float, high: float, low: float):
        """
        Enter short position with proper risk management.
        """
        if not self.trading_enabled:
            self.log.warning("Trading disabled - cannot enter short position")
            return

        if not self.portfolio.is_flat(self.instrument_id):
            return

        # Calculate stop distance
        stop_distance = self._calculate_stop_distance(
            is_long=False, current_price=price
        )

        # Calculate position size based on risk
        qty = self._calculate_position_size(stop_distance)

        # Create order
        order = self.order_factory.market(
            instrument_id=self.instrument_id,
            order_side=OrderSide.SELL,
            quantity=self.instrument.make_qty(qty),
            time_in_force=TimeInForce.GTC,
        )

        self.submit_order(order)
        self.entry_price = price
        self.scaled_out = False
        self.log.info(
            f"🚀 SHORT ENTRY at {price:.5f} | "
            f"Qty: {qty:.2f} | "
            f"ATR: {self.atr.value.as_double():.5f} | "
            f"Stop Distance: {stop_distance:.5f}"
        )

    def on_stop(self) -> None:
        """
        Actions to be performed when the strategy is stopped.
        """
        # Close all open positions to exit flat
        if self.instrument_id:
            self.close_all_positions(self.instrument_id)

        super().on_stop()
