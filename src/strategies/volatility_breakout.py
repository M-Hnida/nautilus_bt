"""
Volatility Compression Breakout Strategy

A prop-firm optimized trading strategy that detects volatility compression
followed by directional breakouts.

Core Hypothesis:
    After a period of volatility compression, directional expansion has
    positive conditional expectation on a short time horizon.

This is neither long-term trend following nor microstructure trading,
but rather REGIME CHANGE detection.

Architecture:
    Uses Repository/Strategy Pattern for clean separation of decision logic
    from execution mechanics.
"""

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import numpy as np
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType, BarSpecification
from nautilus_trader.model.enums import (
    BarAggregation,
    PriceType,
    AggregationSource,
    OrderSide,
)
from nautilus_trader.model.identifiers import InstrumentId, ClientOrderId
from nautilus_trader.model.events import (
    OrderFilled,
    OrderCanceled,
    OrderRejected,
    OrderExpired,
)
from nautilus_trader.trading.strategy import Strategy


# ═══════════════════════════════════════════════════════════════════════════════
# CORE MATH: Rolling Statistics
# ═══════════════════════════════════════════════════════════════════════════════


class RollingWindow:
    """Generic rolling window for prices and returns."""

    def __init__(self, size: int):
        self.size = size
        self._buffer: deque[float] = deque(maxlen=size)

    @property
    def full(self) -> bool:
        return len(self._buffer) == self.size

    @property
    def values(self) -> list[float]:
        return list(self._buffer)

    def push(self, value: float) -> None:
        self._buffer.append(value)

    def max(self) -> float | None:
        return max(self._buffer) if self._buffer else None

    def min(self) -> float | None:
        return min(self._buffer) if self._buffer else None

    def std(self) -> float | None:
        if not self.full:
            return None
        return float(np.std(self.values, ddof=1))


class VolatilityRegime:
    """
    Volatility regime detection using rolling log returns.

    σ_t = std(r_{t-n:t})  where r = log returns
    Compression: σ_t < Q_20%(σ) → bottom 20% volatility
    """

    def __init__(self, period: int = 20, quantile_lookback: int = 100):
        self.period = period
        self.quantile_lookback = quantile_lookback

        self._prev_price: float | None = None
        self._returns: RollingWindow = RollingWindow(period)
        self._sigma_history: deque[float] = deque(maxlen=quantile_lookback)

        self.sigma: float | None = None  # Current volatility

    @property
    def initialized(self) -> bool:
        return self.sigma is not None and len(self._sigma_history) >= 20

    def update(self, price: float) -> None:
        """Update with new price, compute log return and rolling volatility."""
        if self._prev_price is not None and self._prev_price > 0 and price > 0:
            log_return = np.log(price / self._prev_price)
            self._returns.push(log_return)

            if self._returns.full:
                self.sigma = self._returns.std()
                if self.sigma is not None:
                    self._sigma_history.append(self.sigma)

        self._prev_price = price

    def get_quantile(self, q: float) -> float | None:
        """Get q-th quantile of sigma history."""
        if len(self._sigma_history) < 20:
            return None
        return float(np.percentile(list(self._sigma_history), q * 100))

    def is_compressed(self, q: float = 0.2) -> bool:
        """Check if current volatility is in bottom q-th percentile."""
        if self.sigma is None:
            return False
        threshold = self.get_quantile(q)
        if threshold is None:
            return False
        return self.sigma < threshold


class RangeTracker:
    """
    Tracks price range over rolling window.

    H = max(P_{t-n:t})
    L = min(P_{t-n:t})
    R = H - L
    """

    def __init__(self, period: int = 20):
        self._prices: RollingWindow = RollingWindow(period)

    @property
    def initialized(self) -> bool:
        return self._prices.full

    def update(self, price: float) -> None:
        self._prices.push(price)

    @property
    def high(self) -> float | None:
        return self._prices.max()

    @property
    def low(self) -> float | None:
        return self._prices.min()

    @property
    def range(self) -> float | None:
        high = self.high
        low = self.low
        if high is None or low is None:
            return None
        return high - low


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION SIZING: Kelly + Volatility Targeting
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class TradeStats:
    """Statistics for Kelly calculation."""

    wins: int = 0
    losses: int = 0
    total_profit: float = 0.0
    total_loss: float = 0.0

    @property
    def total_trades(self) -> int:
        return self.wins + self.losses

    @property
    def win_rate(self) -> float | None:
        if self.total_trades < 10:
            return None
        return self.wins / self.total_trades

    @property
    def avg_win(self) -> float | None:
        if self.wins == 0:
            return None
        return self.total_profit / self.wins

    @property
    def avg_loss(self) -> float | None:
        if self.losses == 0:
            return None
        return self.total_loss / self.losses

    @property
    def payoff_ratio(self) -> float | None:
        """b = avg_win / avg_loss"""
        avg_w, avg_l = self.avg_win, self.avg_loss
        if avg_w is None or avg_l is None or avg_l == 0:
            return None
        return avg_w / abs(avg_l)

    @property
    def kelly_fraction(self) -> float | None:
        """
        Kelly: f* = (bp - (1-p)) / b
        where p = win_rate, b = payoff_ratio
        """
        p = self.win_rate
        b = self.payoff_ratio
        if p is None or b is None or b == 0:
            return None
        f_star = (b * p - (1 - p)) / b
        return max(0.0, f_star)  # Never negative

    def record_trade(self, pnl: float) -> None:
        if pnl > 0:
            self.wins += 1
            self.total_profit += pnl
        else:
            self.losses += 1
            self.total_loss += pnl


class PropFirmSizer:
    """
    Prop-firm compatible position sizing.

    Uses fractional Kelly with volatility targeting and hard caps.
    """

    def __init__(
        self,
        kelly_fraction: float = 0.2,  # 20% of Kelly
        sigma_target: float = 0.001,  # Target annualized vol
        max_risk_per_trade: float = 0.005,  # 0.5%
        max_risk_per_day: float = 0.01,  # 1%
        max_trades_per_day: int = 2,
    ):
        self.kelly_fraction = kelly_fraction
        self.sigma_target = sigma_target
        self.max_risk_per_trade = max_risk_per_trade
        self.max_risk_per_day = max_risk_per_day
        self.max_trades_per_day = max_trades_per_day

        # Daily tracking
        self._current_day: datetime | None = None
        self._daily_risk_used: float = 0.0
        self._daily_trades: int = 0

    def reset_daily(self, current_time: datetime) -> None:
        """Reset daily limits if new day."""
        if self._current_day is None or current_time.date() > self._current_day.date():
            self._current_day = current_time
            self._daily_risk_used = 0.0
            self._daily_trades = 0

    def can_trade(self) -> bool:
        """Check if we can take another trade today."""
        return (
            self._daily_trades < self.max_trades_per_day
            and self._daily_risk_used < self.max_risk_per_day
        )

    def compute_risk_fraction(
        self,
        trade_stats: TradeStats,
        current_sigma: float | None,
    ) -> float:
        """
        Compute risk fraction using fractional Kelly + vol targeting.

        f_t = f * (σ_target / σ_t)

        Capped by prop firm limits.
        """
        # Base risk: fractional Kelly or default
        kelly = trade_stats.kelly_fraction
        if kelly is not None:
            base_f = self.kelly_fraction * kelly
        else:
            base_f = 0.002  # Default 0.2% until we have stats

        # Volatility adjustment
        if current_sigma is not None and current_sigma > 0:
            vol_adjusted_f = base_f * (self.sigma_target / current_sigma)
        else:
            vol_adjusted_f = base_f

        # Cap by per-trade limit
        capped_f = min(vol_adjusted_f, self.max_risk_per_trade)

        # Cap by remaining daily limit
        remaining_daily = self.max_risk_per_day - self._daily_risk_used
        capped_f = min(capped_f, remaining_daily)

        return max(0.0, capped_f)

    def record_trade(self, risk_used: float) -> None:
        """Record that a trade was taken."""
        self._daily_trades += 1
        self._daily_risk_used += risk_used


# ═══════════════════════════════════════════════════════════════════════════════
# STRATEGY CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════════


class VolatilityBreakoutConfig(StrategyConfig, frozen=True):
    instrument_id: str
    starting_balance: float = 100_000.0

    # Timeframe: 5 min
    bar_duration: int = 5
    bar_aggregation: BarAggregation = BarAggregation.MINUTE

    # Window for compression and range detection
    lookback_period: int = 20

    # Volatility quantile for compression (bottom 20%)
    compression_quantile: float = 0.20

    # Breakout alpha (how far beyond range to trigger)
    breakout_alpha: float = 0.1

    # Risk management
    tp_multiplier: float = 1.4  # TP = k × R, k ∈ [1.2, 1.6]
    sl_multiplier: float = 1.0  # SL = R
    time_stop_bars: int = 6

    # Position sizing (prop-firm compatible)
    kelly_fraction: float = 0.2
    sigma_target: float = 0.001
    max_risk_per_trade: float = 0.005  # 0.5%
    max_risk_per_day: float = 0.01  # 1%
    max_trades_per_day: int = 2

    # Quantile lookback for volatility history
    volatility_lookback: int = 100


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class OpenTrade:
    """Represents an open trade with SL/TP levels."""

    side: OrderSide
    entry_price: float
    entry_bar: int
    stop_loss: float
    take_profit: float
    range_r: float  # R value for this trade
    risk_fraction: float  # Risk used for this trade


class VolatilityBreakout(Strategy):
    """
    Volatility Compression Breakout Strategy (Prop-Firm Compatible)

    Hypothesis:
        After volatility compression, directional expansion has
        positive conditional expectation on short horizon.

    Entry:
        1. Compression: σ_t < Q_20%(σ)
        2. Long: P > H + αR
        3. Short: P < L - αR

    Exit:
        - Stop Loss: R (range at entry)
        - Take Profit: k × R (k=1.4 default)
        - Time Stop: 6 bars

    Sizing:
        - Fractional Kelly (20%)
        - Volatility targeting
        - Hard caps: 0.5%/trade, 1%/day, 2 trades/day
    """

    def __init__(self, config: VolatilityBreakoutConfig):
        super().__init__(config)
        self.instrument_id = InstrumentId.from_str(config.instrument_id)

        # Regime + Range trackers
        self.volatility = VolatilityRegime(
            period=config.lookback_period,
            quantile_lookback=config.volatility_lookback,
        )
        self.range_tracker = RangeTracker(period=config.lookback_period)

        # Statistics for Kelly
        self.trade_stats = TradeStats()

        # Position sizing
        self.sizer = PropFirmSizer(
            kelly_fraction=config.kelly_fraction,
            sigma_target=config.sigma_target,
            max_risk_per_trade=config.max_risk_per_trade,
            max_risk_per_day=config.max_risk_per_day,
            max_trades_per_day=config.max_trades_per_day,
        )

        # State
        self.bars_processed = 0
        self.open_trade: OpenTrade | None = None
        self.pending_sl_id: ClientOrderId | None = None
        self.pending_tp_id: ClientOrderId | None = None

        # Track compression state
        self._was_compressed: bool = False

    def on_start(self):
        self.instrument = self.cache.instrument(self.instrument_id)
        if not self.instrument:
            self.log.error(f"Instrument {self.instrument_id} not found in cache")
            return

        bar_agg = self.config.bar_aggregation
        if isinstance(bar_agg, str):
            bar_agg = BarAggregation[bar_agg.upper()]

        self.bar_type = BarType(
            self.instrument_id,
            BarSpecification(self.config.bar_duration, bar_agg, PriceType.LAST),
            AggregationSource.EXTERNAL,
        )
        self.subscribe_bars(self.bar_type)

        self.log.info(
            f"Strategy Started: "
            f"lookback={self.config.lookback_period}, "
            f"α={self.config.breakout_alpha}, "
            f"TP={self.config.tp_multiplier}×R, "
            f"SL={self.config.sl_multiplier}×R, "
            f"timeStop={self.config.time_stop_bars}bars"
        )

    def on_stop(self) -> None:
        """Clean shutdown."""
        self.cancel_all_orders(self.instrument_id)
        self.close_all_positions(self.instrument_id)

        stats = self.trade_stats
        self.log.info(
            f"Strategy Stopped | "
            f"Trades={stats.total_trades}, "
            f"WinRate={stats.win_rate:.2%}"
            if stats.win_rate
            else "WinRate=N/A"
        )

    def on_bar(self, bar: Bar):
        self.bars_processed += 1
        price = bar.close.as_double()
        bar_time = bar.ts_event

        # Reset daily limits
        bar_datetime = datetime.fromtimestamp(bar_time / 1e9)
        self.sizer.reset_daily(bar_datetime)

        # Get current values BEFORE updating (for breakout detection)
        high_price = self.range_tracker.high
        low_price = self.range_tracker.low
        price_range = self.range_tracker.range

        # Now update indicators with current bar
        self.volatility.update(price)
        self.range_tracker.update(price)

        # Wait for initialization
        if not self.volatility.initialized or not self.range_tracker.initialized:
            return

        sigma = self.volatility.sigma

        if (
            sigma is None
            or high_price is None
            or low_price is None
            or price_range is None
            or price_range <= 0
        ):
            return

        is_compressed = self.volatility.is_compressed(self.config.compression_quantile)

        # Debug logging (every 10000 bars)
        if self.bars_processed % 10000 == 0:
            Q_sigma = self.volatility.get_quantile(self.config.compression_quantile)
            self.log.info(
                f"[DEBUG] Bar {self.bars_processed}: P={price:.2f}, H={high_price:.2f}, L={low_price:.2f}, R={price_range:.2f}, "
                f"σ={sigma:.6f}, Q20={Q_sigma:.6f}, compressed={is_compressed}, was_compressed={self._was_compressed}"
            )

        # ───────────────────────────────────────────────────────────────
        # EXIT LOGIC (check first)
        # ───────────────────────────────────────────────────────────────

        if self.open_trade is not None:
            self._check_exit(price)
            return  # Don't enter while in a trade

        # ───────────────────────────────────────────────────────────────
        # ENTRY LOGIC
        # ───────────────────────────────────────────────────────────────

        # Track compression state for entry
        if is_compressed:
            self._was_compressed = True

        # Only enter after compression AND breakout
        if not self._was_compressed:
            return

        if not self.portfolio.is_flat(self.instrument_id):
            return

        if not self.sizer.can_trade():
            return

        alpha = self.config.breakout_alpha
        long_threshold = high_price + alpha * price_range
        short_threshold = low_price - alpha * price_range

        # Debug: Log when close to breakout
        if self.bars_processed % 5000 == 0:
            self.log.info(
                f"[DEBUG] Entry check: P={price:.2f}, long_thresh={long_threshold:.2f}, short_thresh={short_threshold:.2f}"
            )

        # LONG breakout
        if price > long_threshold:
            self._enter_long(price, price_range)

        # SHORT breakout
        elif price < short_threshold:
            self._enter_short(price, price_range)

    def _check_exit(self, current_price: float) -> None:
        """Check if trade should be exited."""
        trade = self.open_trade
        if trade is None:
            return

        bars_held = self.bars_processed - trade.entry_bar
        exited = False
        pnl = 0.0
        exit_reason = ""

        if trade.side == OrderSide.BUY:
            # LONG exit checks
            if current_price >= trade.take_profit:
                pnl = current_price - trade.entry_price
                exit_reason = "TP"
                exited = True
            elif current_price <= trade.stop_loss:
                pnl = current_price - trade.entry_price
                exit_reason = "SL"
                exited = True
            elif bars_held >= self.config.time_stop_bars:
                pnl = current_price - trade.entry_price
                exit_reason = "TIME"
                exited = True
        else:
            # SHORT exit checks
            if current_price <= trade.take_profit:
                pnl = trade.entry_price - current_price
                exit_reason = "TP"
                exited = True
            elif current_price >= trade.stop_loss:
                pnl = trade.entry_price - current_price
                exit_reason = "SL"
                exited = True
            elif bars_held >= self.config.time_stop_bars:
                pnl = trade.entry_price - current_price
                exit_reason = "TIME"
                exited = True

        if exited:
            self._close_trade(pnl, exit_reason)

    def _close_trade(self, pnl: float, reason: str) -> None:
        """Close the current trade and record statistics."""
        trade = self.open_trade
        if trade is None:
            return

        # Record for Kelly
        pnl_pct = pnl / trade.entry_price if trade.entry_price > 0 else 0
        self.trade_stats.record_trade(pnl_pct)

        # Close position
        self.close_all_positions(self.instrument_id)

        side_str = "LONG" if trade.side == OrderSide.BUY else "SHORT"
        self.log.info(
            f"EXIT {side_str} ({reason}): "
            f"PnL={pnl_pct:.4%}, "
            f"Bars={self.bars_processed - trade.entry_bar}, "
            f"Stats(W={self.trade_stats.wins}, L={self.trade_stats.losses})"
        )

        self.open_trade = None
        self._was_compressed = False  # Reset for next compression cycle

    def _enter_long(self, price: float, price_range: float) -> None:
        """Enter LONG position on breakout above high_price + α * price_range."""
        # Calculate SL/TP
        sl = price - self.config.sl_multiplier * price_range
        tp = price + self.config.tp_multiplier * price_range

        R = price_range

        # Sizing
        sigma = self.volatility.sigma
        risk_fraction = self.sizer.compute_risk_fraction(self.trade_stats, sigma)

        if risk_fraction <= 0:
            self.log.info("Skip LONG: zero risk allocation")
            return

        qty = self._calculate_quantity(price, price_range, risk_fraction)
        if qty <= 0:
            return

        # Submit order
        self.submit_order(
            self.order_factory.market(
                self.instrument_id,
                OrderSide.BUY,
                self.instrument.make_qty(qty),
            )
        )

        self.open_trade = OpenTrade(
            side=OrderSide.BUY,
            entry_price=price,
            entry_bar=self.bars_processed,
            stop_loss=sl,
            take_profit=tp,
            range_r=R,
            risk_fraction=risk_fraction,
        )

        self.sizer.record_trade(risk_fraction)

        Q_sigma = self.volatility.get_quantile(self.config.compression_quantile)
        self.log.info(
            f"ENTRY LONG: "
            f"P={price:.5f}, SL={sl:.5f}, TP={tp:.5f}, R={R:.5f}, "
            f"σ={sigma:.6f}, Q20={Q_sigma:.6f}, "
            f"risk={risk_fraction:.4%}"
        )

    def _enter_short(self, price: float, price_range: float) -> None:
        """Enter SHORT position on breakout below low_price - α * price_range."""
        # Calculate SL/TP
        sl = price + self.config.sl_multiplier * price_range
        tp = price - self.config.tp_multiplier * price_range

        R = price_range

        # Sizing
        sigma = self.volatility.sigma
        risk_fraction = self.sizer.compute_risk_fraction(self.trade_stats, sigma)

        if risk_fraction <= 0:
            self.log.info("Skip SHORT: zero risk allocation")
            return

        qty = self._calculate_quantity(price, price_range, risk_fraction)
        if qty <= 0:
            return

        # Submit order
        self.submit_order(
            self.order_factory.market(
                self.instrument_id,
                OrderSide.SELL,
                self.instrument.make_qty(qty),
            )
        )

        self.open_trade = OpenTrade(
            side=OrderSide.SELL,
            entry_price=price,
            entry_bar=self.bars_processed,
            stop_loss=sl,
            take_profit=tp,
            range_r=R,
            risk_fraction=risk_fraction,
        )

        self.sizer.record_trade(risk_fraction)

        Q_sigma = self.volatility.get_quantile(self.config.compression_quantile)
        self.log.info(
            f"ENTRY SHORT: "
            f"P={price:.5f}, SL={sl:.5f}, TP={tp:.5f}, R={R:.5f}, "
            f"σ={sigma:.6f}, Q20={Q_sigma:.6f}, "
            f"risk={risk_fraction:.4%}"
        )

    def _calculate_quantity(
        self, price: float, price_range: float, risk_fraction: float
    ) -> float:
        """
        Calculate position quantity based on risk.

        risk_amount = balance × risk_fraction
        qty = risk_amount / (SL distance in price)
        """
        if self.instrument is None:
            return 0.0

        starting_balance = getattr(self.config, "starting_balance", 100_000.0)

        account = self.portfolio.account(self.instrument_id.venue)
        if account is None:
            balance = starting_balance
        else:
            # Get quote currency from instrument
            quote_ccy = self.instrument.quote_currency
            balance_obj = account.balance_total(quote_ccy)
            balance = (
                float(balance_obj.as_double()) if balance_obj else starting_balance
            )

        risk_amount = balance * risk_fraction
        sl_distance = self.config.sl_multiplier * price_range

        if sl_distance <= 0:
            return 0.0

        qty = risk_amount / sl_distance

        # Clamp to instrument limits
        min_qty_obj = self.instrument.min_quantity
        max_qty_obj = self.instrument.max_quantity
        min_qty = float(min_qty_obj.as_double()) if min_qty_obj else 1.0
        max_qty = float(max_qty_obj.as_double()) if max_qty_obj else float("inf")

        return max(min_qty, min(qty, max_qty))

    # ─────────────────────────────────────────────────────────────────────
    # Order Events
    # ─────────────────────────────────────────────────────────────────────

    def on_order_filled(self, event: OrderFilled) -> None:
        """Log fills."""
        self.log.info(f"Order filled: {event.order_side} @ {event.last_px}")

    def on_order_rejected(self, event: OrderRejected) -> None:
        """Handle rejected orders."""
        self.log.warning(f"Order rejected: {event.reason}")

    def on_order_canceled(self, event: OrderCanceled) -> None:
        """Handle canceled orders."""
        pass  # Expected for time-based exits

    def on_order_expired(self, event: OrderExpired) -> None:
        """Handle expired orders."""
        pass
