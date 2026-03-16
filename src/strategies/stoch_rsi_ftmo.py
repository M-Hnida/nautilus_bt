"""
StochRSI Strategy with FTMO-style risk management.

Signals:
- Long: %K crosses above %D from oversold zone
- Short: %K crosses below %D from overbought zone
"""

from collections import deque

from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType, BarSpecification
from nautilus_trader.model.enums import (
    BarAggregation,
    PriceType,
    AggregationSource,
    OrderSide,
)
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.currencies import USD
from nautilus_trader.trading.strategy import Strategy



# ═══════════════════════════════════════════════════════════════════════════════
# STOCHRSI INDICATOR - Incremental Implementation
# ═══════════════════════════════════════════════════════════════════════════════
class StochRSI:
    """
    Stochastic RSI indicator with incremental calculation.

    Avoids look-ahead bias by calculating values incrementally on each bar.
    Uses Wilder's smoothing for RSI and SMA for %K/%D smoothing.

    Pattern: Rolling Window with Incremental Update
    """

    def __init__(
        self,
        rsi_length: int = 14,
        stoch_length: int = 14,
        k_smooth: int = 3,
        d_smooth: int = 3,
    ):
        self.rsi_length = rsi_length
        self.stoch_length = stoch_length
        self.k_smooth = k_smooth
        self.d_smooth = d_smooth

        # RSI state (Wilder's smoothing)
        self._prev_close: float | None = None
        self._avg_gain: float = 0.0
        self._avg_loss: float = 0.0
        self._rsi_warmup: list[tuple[float, float]] = []
        self._rsi_initialized = False

        # Stochastic state
        self._rsi_buffer: deque[float] = deque(maxlen=stoch_length)

        # %K smoothing (SMA of raw stochastic RSI)
        self._raw_stoch_buffer: deque[float] = deque(maxlen=k_smooth)

        # %D smoothing (SMA of %K)
        self._k_buffer: deque[float] = deque(maxlen=d_smooth)

        # Output values
        self.k_value: float | None = None
        self.d_value: float | None = None

        # Previous values for crossover detection
        self.prev_k: float | None = None
        self.prev_d: float | None = None

    @property
    def initialized(self) -> bool:
        """Check if indicator has enough data."""
        return self.k_value is not None and self.d_value is not None

    def update(self, close: float) -> None:
        """
        Update indicator with new close price.

        Must be called once per bar with the bar's close price.
        """
        # Store previous values for crossover detection
        if self.k_value is not None:
            self.prev_k = self.k_value
            self.prev_d = self.d_value

        # Calculate RSI
        rsi = self._update_rsi(close)
        if rsi is None:
            return

        # Add RSI to stochastic buffer
        self._rsi_buffer.append(rsi)
        if len(self._rsi_buffer) < self.stoch_length:
            return

        # Calculate raw Stochastic RSI
        rsi_min = min(self._rsi_buffer)
        rsi_max = max(self._rsi_buffer)
        rsi_range = rsi_max - rsi_min

        if rsi_range > 0:
            raw_stoch = ((rsi - rsi_min) / rsi_range) * 100
        else:
            raw_stoch = 50.0  # Neutral when range is 0

        # Smooth raw stochastic to get %K
        self._raw_stoch_buffer.append(raw_stoch)
        if len(self._raw_stoch_buffer) < self.k_smooth:
            return

        k = sum(self._raw_stoch_buffer) / len(self._raw_stoch_buffer)
        self.k_value = k

        # Smooth %K to get %D
        self._k_buffer.append(k)
        if len(self._k_buffer) < self.d_smooth:
            return

        self.d_value = sum(self._k_buffer) / len(self._k_buffer)

    def _update_rsi(self, close: float) -> float | None:
        """Calculate RSI using Wilder's smoothing method."""
        if self._prev_close is None:
            self._prev_close = close
            return None

        # Calculate change
        change = close - self._prev_close
        self._prev_close = close

        gain = max(change, 0)
        loss = abs(min(change, 0))

        if not self._rsi_initialized:
            # Warmup period: collect values for initial SMA
            self._rsi_warmup.append((gain, loss))

            if len(self._rsi_warmup) >= self.rsi_length:
                # Calculate initial averages using SMA
                total_gain = sum(g for g, _ in self._rsi_warmup)
                total_loss = sum(l for _, l in self._rsi_warmup)
                self._avg_gain = total_gain / self.rsi_length
                self._avg_loss = total_loss / self.rsi_length
                self._rsi_initialized = True
                self._rsi_warmup = []  # Clear warmup buffer
            else:
                return None
        else:
            # Wilder's smoothing (exponential)
            self._avg_gain = (
                self._avg_gain * (self.rsi_length - 1) + gain
            ) / self.rsi_length
            self._avg_loss = (
                self._avg_loss * (self.rsi_length - 1) + loss
            ) / self.rsi_length

        # Calculate RSI
        if self._avg_loss == 0:
            return 100.0
        rs = self._avg_gain / self._avg_loss
        return 100 - (100 / (1 + rs))

    def reset(self) -> None:
        """Reset all indicator state."""
        self._prev_close = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._rsi_warmup = []
        self._rsi_initialized = False
        self._rsi_buffer.clear()
        self._raw_stoch_buffer.clear()
        self._k_buffer.clear()
        self.k_value = None
        self.d_value = None
        self.prev_k = None
        self.prev_d = None


class StochRsiFtmoConfig(StrategyConfig, frozen=True):
    """StochRSI Strategy configuration."""

    instrument_id: str
    starting_balance: float = 100_000.0

    # Risk
    max_daily_loss_pct: float = 0.05
    max_total_drawdown_pct: float = 0.10
    risk_per_trade: float = 0.01

    # StochRSI
    stochrsi_length: int = 14
    stochrsi_rsi_length: int = 14
    stochrsi_k: int = 3
    stochrsi_d: int = 3
    oversold_threshold: float = 20.0
    overbought_threshold: float = 80.0

    # Timeframe
    bar_duration: int = 15
    bar_aggregation: str = "MINUTE"  # Use string for easier YAML config

    # ATR
    atr_period: int = 14
    atr_sl_multiplier: float = 1.5

    # Session (UTC)
    session_start_hour: int = 8
    session_end_hour: int = 20


class StochRsiFtmoStrategy(Strategy):
    """StochRSI strategy with FTMO risk management."""

    def __init__(self, config: StochRsiFtmoConfig):
        super().__init__(config)
        self.instrument_id = InstrumentId.from_str(config.instrument_id)
        self.instrument = None
        self.atr = None

        # State
        self.trading_enabled = True
        self.daily_start_equity = config.starting_balance
        self.current_day = None

        # StochRSI indicator (incremental, no look-ahead bias)
        self.stochrsi = StochRSI(
            rsi_length=config.stochrsi_rsi_length,
            stoch_length=config.stochrsi_length,
            k_smooth=config.stochrsi_k,
            d_smooth=config.stochrsi_d,
        )

        # Bar type stored for external access (plotting)
        self.bar_type: BarType | None = None

    def on_start(self):
        self.instrument = self.cache.instrument(self.instrument_id)
        if not self.instrument:
            self.log.error(f"Could not find instrument {self.instrument_id}")
            self.stop()
            return

        # Parse aggregation from string
        agg_enum = BarAggregation[self.config.bar_aggregation]
        
        self.bar_type = BarType(
            self.instrument_id,
            BarSpecification(
                self.config.bar_duration, agg_enum, PriceType.LAST
            ),
            AggregationSource.EXTERNAL,
        )
        self.subscribe_bars(self.bar_type)

        self.atr = AverageTrueRange(self.config.atr_period)
        self.register_indicator_for_bars(self.bar_type, self.atr)

        self.log.info(f"Started: {self.instrument_id}")

    def on_bar(self, bar: Bar):
        self._check_daily_reset(bar.ts_event)

        if not self._check_risk_limits():
            return

        self._update_stochrsi(bar)

        if not self._ready():
            return

        if not self._in_session():
            return

        # Entry signals
        if self.portfolio.is_flat(self.instrument_id):
            signal = self._get_entry_signal()
            if signal:
                self._enter(signal, bar)
        else:
            self._check_exit()

    def _check_daily_reset(self, ts):
        day = ts // (24 * 60 * 60 * 1_000_000_000)
        if self.current_day is None:
            self.current_day = day
        elif day > self.current_day:
            account = self.portfolio.account(self.instrument_id.venue)
            if account and self.instrument:
                # Get balance in quote currency
                base_ccy = account.base_currency
                if base_ccy:
                    balance = account.balance_total(base_ccy)
                else:
                    balance = account.balance_total(self.instrument.quote_currency)
                if balance:
                    self.daily_start_equity = balance.as_double()
            self.trading_enabled = True
            self.current_day = day

    def _check_risk_limits(self) -> bool:
        if not self.trading_enabled:
            return False

        account = self.portfolio.account(self.instrument_id.venue)
        if not account:
            return True

        # Get balance in quote currency
        base_ccy = account.base_currency
        if base_ccy:
            balance = account.balance_total(base_ccy)
        else:
            balance = account.balance_total(self.instrument.quote_currency)
        
        if balance is None:
            return True
            
        equity = balance.as_double()

        # Daily loss check
        daily_loss = self.daily_start_equity - equity
        if daily_loss >= self.daily_start_equity * self.config.max_daily_loss_pct:
            self.log.warning("Daily loss limit hit")
            self.trading_enabled = False
            return False

        # Total drawdown check
        total_loss = self.config.starting_balance - equity
        if (
            total_loss
            >= self.config.starting_balance * self.config.max_total_drawdown_pct
        ):
            self.log.error("Max drawdown hit - stopping strategy")
            self.close_all_positions(self.instrument_id)
            self.stop()  # Exit strategy and show final stats
            return False

        return True

    def _update_stochrsi(self, bar: Bar):
        """Update StochRSI indicator with new bar close price."""
        self.stochrsi.update(bar.close.as_double())

    def _ready(self) -> bool:
        """Check if all indicators are initialized."""
        return (
            self.atr.initialized
            and self.stochrsi.initialized
            and self.stochrsi.prev_k is not None
        )

    def _in_session(self) -> bool:
        now = self.clock.utc_now()
        if now.weekday() >= 5:
            return False
        return self.config.session_start_hour <= now.hour < self.config.session_end_hour

    def _get_entry_signal(self) -> OrderSide | None:
        """Check for StochRSI crossover entry signals."""
        k = self.stochrsi.k_value
        d = self.stochrsi.d_value
        prev_k = self.stochrsi.prev_k
        prev_d = self.stochrsi.prev_d

        if k is None or d is None or prev_k is None or prev_d is None:
            return None

        cross_up = (prev_k < prev_d) and (k > d)
        cross_down = (prev_k > prev_d) and (k < d)

        if cross_up and prev_k < self.config.oversold_threshold:
            return OrderSide.BUY
        if cross_down and prev_k > self.config.overbought_threshold:
            return OrderSide.SELL
        return None

    def _enter(self, side: OrderSide, bar: Bar):
        account = self.portfolio.account(self.instrument_id.venue)
        
        # Get balance in quote currency
        base_ccy = account.base_currency if account else None
        if base_ccy:
            balance = account.balance_total(base_ccy)
        else:
            balance = account.balance_total(self.instrument.quote_currency) if account else None
        
        equity = balance.as_double() if balance else self.config.starting_balance
        price = bar.close.as_double()

        stop_dist = self.atr.value * self.config.atr_sl_multiplier
        risk = equity * self.config.risk_per_trade
        qty = max(1000, min(int(risk / stop_dist), 1_000_000))

        self.log.info(f"ENTRY {side.name}: {qty} @ {price:.5f}")
        self.submit_order(
            self.order_factory.market(
                self.instrument_id, side, self.instrument.make_qty(qty)
            )
        )

    def _check_exit(self):
        """Check for StochRSI exit conditions."""
        k = self.stochrsi.k_value
        d = self.stochrsi.d_value
        prev_k = self.stochrsi.prev_k
        prev_d = self.stochrsi.prev_d

        if k is None or d is None or prev_k is None or prev_d is None:
            return

        is_long = self.portfolio.is_net_long(self.instrument_id)

        cross_up = (prev_k < prev_d) and (k > d)
        cross_down = (prev_k > prev_d) and (k < d)

        should_exit = False
        if is_long and (k > self.config.overbought_threshold or cross_down):
            should_exit = True
        elif not is_long and (k < self.config.oversold_threshold or cross_up):
            should_exit = True

        if should_exit:
            self.log.info(f"EXIT: K={k:.1f}")
            self.close_all_positions(self.instrument_id)

    def on_stop(self):
        self.close_all_positions(self.instrument_id)


