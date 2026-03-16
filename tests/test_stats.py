"""Quick test for stats utility with synthetic data."""

import numpy as np
from decimal import Decimal

from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model import Money, Venue
from nautilus_trader.model.currencies import USD
from nautilus_trader.model.enums import AccountType, OmsType, OrderSide
from nautilus_trader.model.identifiers import InstrumentId, Symbol
from nautilus_trader.model.instruments import CurrencyPair
from nautilus_trader.model.objects import Currency, Price, Quantity
from nautilus_trader.model.data import Bar, BarType, BarSpecification
from nautilus_trader.model.enums import AggregationSource, BarAggregation, PriceType
from nautilus_trader.trading.strategy import Strategy
from nautilus_trader.config import StrategyConfig

from src.utils.stats import plot_returns_histogram, print_stats




def create_synthetic_bars(instrument_id: InstrumentId, count: int = 500) -> list[Bar]:
    """Generate synthetic OHLCV bars with some trend and volatility."""
    bar_type = BarType(
        instrument_id=instrument_id,
        bar_spec=BarSpecification(1, BarAggregation.HOUR, PriceType.LAST),
        aggregation_source=AggregationSource.EXTERNAL,
    )
    
    np.random.seed(42)
    base_price = 1.1000
    prices = [base_price]
    
    # Random walk with slight upward drift
    for _ in range(count - 1):
        change = np.random.normal(0.0001, 0.002)
        prices.append(prices[-1] * (1 + change))
    
    bars = []
    start_ns = 1704067200000000000  # 2024-01-01 00:00:00 UTC
    
    for i, close in enumerate(prices):
        high = close * (1 + abs(np.random.normal(0, 0.001)))
        low = close * (1 - abs(np.random.normal(0, 0.001)))
        open_price = (high + low) / 2
        volume = np.random.randint(100, 1000)
        
        ts = start_ns + (i * 3600_000_000_000)  # 1 hour intervals
        
        bars.append(Bar(
            bar_type=bar_type,
            open=Price.from_str(f"{open_price:.5f}"),
            high=Price.from_str(f"{high:.5f}"),
            low=Price.from_str(f"{low:.5f}"),
            close=Price.from_str(f"{close:.5f}"),
            volume=Quantity.from_int(volume),
            ts_event=ts,
            ts_init=ts,
        ))
    
    return bars


class SimpleTestStrategy(Strategy):
    """Simple strategy that trades on every N bars for testing."""
    
    def __init__(self, config: StrategyConfig):
        super().__init__(config)
        self.bar_count = 0
        self.position_open = False
        self._instrument_id_str = "EUR/USD.SIM"
    
    def on_start(self):
        self.instrument = self.cache.instrument(InstrumentId.from_str(self._instrument_id_str))
        self.subscribe_bars(BarType.from_str(f"{self._instrument_id_str}-1-HOUR-LAST-EXTERNAL"))
    
    def on_bar(self, bar: Bar):
        self.bar_count += 1
        
        # Trade every 20 bars
        if self.bar_count % 20 == 0:
            if not self.position_open:
                # Open long using order factory
                order = self.order_factory.market(
                    instrument_id=self.instrument.id,
                    order_side=OrderSide.BUY,
                    quantity=Quantity.from_int(1000),
                )
                self.submit_order(order)
                self.position_open = True
            else:
                # Close position
                order = self.order_factory.market(
                    instrument_id=self.instrument.id,
                    order_side=OrderSide.SELL,
                    quantity=Quantity.from_int(1000),
                )
                self.submit_order(order)
                self.position_open = False


# Create engine
engine = BacktestEngine(BacktestEngineConfig(
    logging=LoggingConfig(log_level="WARN")
))

# Setup venue
venue = Venue("SIM")
engine.add_venue(
    venue=venue,
    oms_type=OmsType.NETTING,
    account_type=AccountType.MARGIN,
    base_currency=None,
    starting_balances=[Money(100_000, USD)],
)

# Create instrument
instrument = CurrencyPair(
    instrument_id=InstrumentId(Symbol("EUR/USD"), venue),
    raw_symbol=Symbol("EUR/USD"),
    base_currency=Currency.from_str("EUR"),
    quote_currency=USD,
    price_precision=5,
    size_precision=0,
    price_increment=Price.from_str("0.00001"),
    size_increment=Quantity.from_int(1),
    lot_size=Quantity.from_int(1000),
    max_quantity=Quantity.from_int(1_000_000),
    min_quantity=Quantity.from_int(1),
    max_price=Price.from_str("10.00000"),
    min_price=Price.from_str("0.00001"),
    margin_init=Decimal("0.05"),
    margin_maint=Decimal("0.025"),
    maker_fee=Decimal("0.0001"),
    taker_fee=Decimal("0.0002"),
    ts_event=0,
    ts_init=0,
)
engine.add_instrument(instrument)

# Generate and add synthetic bars
bars = create_synthetic_bars(instrument.id)
for bar in bars:
    engine.add_data([bar])

# Add strategy
strategy = SimpleTestStrategy(StrategyConfig())
engine.add_strategy(strategy)

# Run backtest
print("Running backtest with synthetic data...")
engine.run()



# Print stats
print_stats(engine, currency="USD")

# Plot histogram
plot_returns_histogram(engine).show()


engine.dispose()
print("✓ Test complete")
