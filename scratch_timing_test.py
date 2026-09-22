import sys
import pandas as pd
from nautilus_trader.model.data import BarType, Bar
from nautilus_trader.model.identifiers import InstrumentId, Venue, Symbol
from nautilus_trader.model.objects import Price, Quantity, Money, Currency
from nautilus_trader.backtest.engine import BacktestEngine, BacktestEngineConfig
from nautilus_trader.config import LoggingConfig
from nautilus_trader.model.enums import OmsType, AccountType, OrderSide
from nautilus_trader.trading.strategy import Strategy, StrategyConfig
from hyperbot.backtest.engine import create_crypto_perpetual

class TestLagStrategy(Strategy):
    def __init__(self, config):
        super().__init__(config)
        self.bar_count = 0

    def on_start(self):
        self.subscribe_bars(BarType.from_str('BTCUSDT-PERP.BYBIT-1-DAY-LAST-EXTERNAL'))

    def on_bar(self, bar):
        self.bar_count += 1
        t_str = str(pd.Timestamp(bar.ts_init, unit='ns'))
        print(f"on_bar {self.bar_count}: ts={t_str} close={bar.close}", flush=True)
        if self.bar_count == 1:
            order = self.order_factory.market(
                instrument_id=bar.bar_type.instrument_id,
                order_side=OrderSide.BUY,
                quantity=Quantity.from_str('1.0000'),
            )
            self.submit_order(order)
            print("Order submitted on bar 1", flush=True)

    def on_order_filled(self, event):
        t_str = str(pd.Timestamp(event.ts_event, unit='ns'))
        print(f"Order filled: ts={t_str} px={event.last_px} qty={event.last_qty}", flush=True)

engine = BacktestEngine(BacktestEngineConfig(logging=LoggingConfig(log_level='ERROR')))
venue = Venue('BYBIT')
usdt = Currency.from_str('USDT')
engine.add_venue(venue=venue, oms_type=OmsType.NETTING, account_type=AccountType.MARGIN, base_currency=usdt, starting_balances=[Money(10000, usdt)])
inst = create_crypto_perpetual('BTCUSDT', 'BYBIT')
engine.add_instrument(inst)

b_type = BarType.from_str('BTCUSDT-PERP.BYBIT-1-DAY-LAST-EXTERNAL')
dates = [pd.Timestamp('2023-01-01', tz='UTC'), pd.Timestamp('2023-01-02', tz='UTC'), pd.Timestamp('2023-01-03', tz='UTC')]
prices = [100.0, 110.0, 120.0]
bars = []
for d, p in zip(dates, prices):
    ts = int(d.timestamp() * 1e9)
    bars.append(Bar(bar_type=b_type, open=Price.from_str(f"{p:.4f}"), high=Price.from_str(f"{p:.4f}"), low=Price.from_str(f"{p:.4f}"), close=Price.from_str(f"{p:.4f}"), volume=Quantity.from_str('10.0000'), ts_event=ts, ts_init=ts))

engine.add_data(bars)
strat = TestLagStrategy(StrategyConfig())
engine.add_strategy(strat)
engine.run()

print("Done!", flush=True)
