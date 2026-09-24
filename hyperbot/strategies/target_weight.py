"""Generic NautilusTrader strategy for any `vectorflow.sim` RunSpec.

The strategy owns no trading logic. At every execution-bar close (once all instruments'
bars for that timestamp have arrived) it:
  1. takes a decision if the timestamp closes a signal bar -- recomputed ONLINE from its own
     bar buffer through the shared signal function, or looked up from a PRECOMPUTED frame;
  2. hands the account state as Nautilus reports it to the shared `ExecutionPolicy`;
  3. submits the returned orders as IOC market orders (filled at this bar's close).

Funding is not handled here: `hyperbot.backtest.target_weight_harness.FundingSettlementModule`
books it to the venue account before the bar is matched, so balance and equity already
include it when the policy runs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId, Venue
from nautilus_trader.model.objects import Currency, Quantity
from nautilus_trader.trading.strategy import Strategy

from vectorflow.sim.market import InstrumentSpec
from vectorflow.sim.policy import AccountView, ExecutionPolicy
from vectorflow.sim.signals import compute_signal
from vectorflow.sim.spec import RunSpec


class TargetWeightStrategy(Strategy):
    def __init__(
        self,
        spec: RunSpec,
        instruments: Dict[str, InstrumentSpec],
        instrument_ids: Dict[str, InstrumentId],
        bar_types: Dict[str, BarType],
        funding_feed: Dict[str, pd.Series],
        precomputed: Optional[pd.DataFrame] = None,
    ) -> None:
        super().__init__(StrategyConfig(strategy_id=f"TW-{spec.name[:24]}", order_id_tag="001"))
        self.spec = spec
        self.symbols = list(instrument_ids)
        self.instrument_ids = instrument_ids
        self.bar_types = bar_types
        self.venue = Venue(spec.execution.venue)
        self.usdt = Currency.from_str("USDT")
        self.size_precision = {s: instruments[s].size_precision for s in self.symbols}
        self.policy = ExecutionPolicy(spec, self.symbols, instruments)
        self.precomputed = precomputed
        # External funding feed (the live node reads it from the exchange); signal input only.
        self.funding_feed = funding_feed
        self.signal_tf_ns = pd.Timedelta(spec.execution.signal_timeframe).value
        self.exec_tf = pd.Timedelta(spec.execution.exec_timeframe)

        self._buffers: Dict[str, Dict[str, List[float]]] = {
            s: {k: [] for k in ("open", "high", "low", "close", "volume")} for s in self.symbols
        }
        self._close_times: List[int] = []
        self._pending_ts: Optional[int] = None
        self._arrived: set = set()
        self._bar_index = -1
        self._order_reason: Dict[str, str] = {}
        self.fills: List[Dict[str, Any]] = []

    def on_start(self) -> None:
        for bar_type in self.bar_types.values():
            self.subscribe_bars(bar_type)

    def on_bar(self, bar: Bar) -> None:
        symbol = bar.bar_type.instrument_id.symbol.value.replace("-PERP", "")
        ts = bar.ts_event
        if self._pending_ts is not None and ts != self._pending_ts:
            raise RuntimeError(f"Bar for {symbol} at {ts} arrived before timestamp {self._pending_ts} completed")
        self._pending_ts = ts
        buf = self._buffers[symbol]
        buf["open"].append(bar.open.as_double())
        buf["high"].append(bar.high.as_double())
        buf["low"].append(bar.low.as_double())
        buf["close"].append(bar.close.as_double())
        buf["volume"].append(bar.volume.as_double())
        self._arrived.add(symbol)
        if len(self._arrived) == len(self.symbols):
            self._arrived = set()
            self._pending_ts = None
            self._close_times.append(ts)
            self._bar_index += 1
            self._on_timestamp(pd.Timestamp(ts, tz="UTC"))

    def _decision(self, ts: pd.Timestamp) -> Optional[np.ndarray]:
        if ts.value % self.signal_tf_ns != 0:
            return None
        if self.precomputed is not None:
            if ts not in self.precomputed.index:
                return None
            return self.precomputed.loc[ts, self.symbols].to_numpy(dtype=np.float64)
        weights = compute_signal(
            self.spec.strategy, self._frames(), self.spec.params, self.spec.execution.signal_timeframe
        )
        if len(weights) == 0 or weights.index[-1] != ts:
            return None
        return weights.iloc[-1][self.symbols].to_numpy(dtype=np.float64)

    def _frames(self) -> Dict[str, pd.DataFrame]:
        open_time = pd.DatetimeIndex(self._close_times, tz="UTC") - self.exec_tf
        frames = {}
        for s in self.symbols:
            frame = pd.DataFrame(self._buffers[s], index=open_time)
            frame["funding"] = self.funding_feed[s].reindex(open_time).fillna(0.0).to_numpy()
            frames[s] = frame
        return frames

    def _account_view(self) -> AccountView:
        account = self.portfolio.account(self.venue)
        balance = account.balance_total(self.usdt).as_double()
        qty = np.zeros(len(self.symbols))
        avg = np.zeros(len(self.symbols))
        for j, s in enumerate(self.symbols):
            positions = self.cache.positions_open(instrument_id=self.instrument_ids[s])
            if positions:
                qty[j] = positions[0].signed_qty
                avg[j] = positions[0].avg_px_open
        return AccountView(balance, qty, avg)

    def _on_timestamp(self, ts: pd.Timestamp) -> None:
        close = np.array([self._buffers[s]["close"][-1] for s in self.symbols])
        low = np.array([self._buffers[s]["low"][-1] for s in self.symbols])
        high = np.array([self._buffers[s]["high"][-1] for s in self.symbols])
        orders = self.policy.on_bar(self._bar_index, ts, close, low, high, self._account_view(), self._decision(ts))
        for order in orders:
            symbol = self.symbols[order.index]
            market_order = self.order_factory.market(
                instrument_id=self.instrument_ids[symbol],
                order_side=OrderSide.BUY if order.qty > 0 else OrderSide.SELL,
                quantity=Quantity(abs(order.qty), self.size_precision[symbol]),
                time_in_force=TimeInForce.IOC,
            )
            self._order_reason[market_order.client_order_id.value] = order.reason
            self.submit_order(market_order)

    def on_order_filled(self, event: OrderFilled) -> None:
        sign = 1.0 if event.order_side == OrderSide.BUY else -1.0
        self.fills.append(
            {
                "ts": pd.Timestamp(event.ts_event, tz="UTC"),
                "symbol": event.instrument_id.symbol.value.replace("-PERP", ""),
                "qty": sign * event.last_qty.as_double(),
                "price": event.last_px.as_double(),
                "commission": event.commission.as_double(),
                "reason": self._order_reason.get(event.client_order_id.value, "unknown"),
            }
        )


__all__ = ["TargetWeightStrategy"]
