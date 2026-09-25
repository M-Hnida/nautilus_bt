"""NautilusTrader backtest for any `vectorflow.sim` RunSpec.

Built from the SAME canonical market panel as the research simulator
(`vectorflow.sim.market.load_market`): identical quantized bars stamped at their CLOSE,
identical lot constraints, identical funding schedule. Costs (fee + slippage) are the
instrument taker fee, so a fill at price p costs |q| * p * cost_rate in both engines.
Perpetual funding is booked to the venue cash ledger by `FundingSettlementModule` in
`pre_process`, i.e. before the bar is matched and before any strategy sees it -- the same
"funding, then decide, then fill" order the research simulator uses.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.backtest.modules import SimulationModule, SimulationModuleConfig
from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.model.identifiers import InstrumentId, Symbol, Venue
from nautilus_trader.model.instruments import CryptoPerpetual
from nautilus_trader.model.objects import Currency, Money, Price, Quantity

from hyperbot.strategies.target_weight import TargetWeightStrategy
from vectorflow.sim.market import InstrumentSpec, MarketData, load_market
from vectorflow.sim.signals import compute_signal
from vectorflow.sim.simulator import EngineResult, build_result, funding_payments
from vectorflow.sim.spec import RunSpec

USDT = Currency.from_str("USDT")


def bar_spec(timeframe: pd.Timedelta) -> str:
    seconds = int(timeframe.total_seconds())
    for unit, size in (("DAY", 86_400), ("HOUR", 3_600), ("MINUTE", 60)):
        if seconds % size == 0:
            return f"{seconds // size}-{unit}"
    raise ValueError(f"Unsupported bar timeframe {timeframe}")


class FundingSettlementModule(SimulationModule):
    """Books perpetual funding to the account at each settlement, before matching."""

    def __init__(self, market: MarketData, instrument_ids: Dict[str, InstrumentId]) -> None:
        super().__init__(SimulationModuleConfig())
        self.symbols = market.symbols
        self.instrument_ids = instrument_ids
        settle_rows = np.flatnonzero(np.any(market.funding_settle != 0.0, axis=1))
        self.schedule = {
            int(market.close_time[t].value): (market.funding_settle[t], market.engine_prices(t)[0])
            for t in settle_rows
        }
        self.applied: set = set()
        self.ts: List[pd.Timestamp] = []
        self.amounts: List[float] = []

    def pre_process(self, data) -> None:
        ts = data.ts_init
        if ts in self.applied or ts not in self.schedule:
            return
        self.applied.add(ts)
        rates, marks = self.schedule[ts]
        qty = np.zeros(len(self.symbols))
        for j, s in enumerate(self.symbols):
            positions = self.exchange.cache.positions_open(instrument_id=self.instrument_ids[s])
            if positions:
                qty[j] = positions[0].signed_qty
        if not np.any(qty != 0.0):
            return
        payments = funding_payments(qty, marks, rates)
        for amount in payments:
            if amount != 0.0:
                self.exchange.adjust_account(Money(float(amount), USDT))
        self.ts.append(pd.Timestamp(ts, tz="UTC"))
        self.amounts.append(float(payments.sum()))

    def process(self, ts_now: int) -> None:
        return None

    def log_diagnostics(self, logger) -> None:
        return None

    def reset(self) -> None:
        self.applied = set()
        self.ts, self.amounts = [], []


def make_instrument(spec: InstrumentSpec, venue: str, cost_rate: float, max_leverage: float) -> CryptoPerpetual:
    base = spec.symbol.replace("USDT", "")
    fee = Decimal(str(cost_rate))
    return CryptoPerpetual(
        instrument_id=InstrumentId.from_str(f"{spec.symbol}-PERP.{venue}"),
        raw_symbol=Symbol(spec.symbol),
        base_currency=Currency.from_str(base),
        quote_currency=USDT,
        settlement_currency=USDT,
        is_inverse=False,
        price_precision=spec.price_precision,
        size_precision=spec.size_precision,
        price_increment=Price(10.0 ** -spec.price_precision, spec.price_precision),
        size_increment=Quantity(spec.qty_step, spec.size_precision),
        ts_event=0,
        ts_init=0,
        margin_init=Decimal(str(1.0 / max_leverage)),
        margin_maint=Decimal(str(0.5 / max_leverage)),
        maker_fee=fee,
        taker_fee=fee,
    )


def run_nautilus(
    spec: RunSpec,
    market: Optional[MarketData] = None,
    weights: Optional[pd.DataFrame] = None,
    signal_mode: str = "precomputed",
) -> EngineResult:
    """signal_mode: "precomputed" (signal computed once, looked up per decision) or
    "online" (recomputed from the strategy's own bar buffer at every decision)."""
    if signal_mode not in ("precomputed", "online"):
        raise ValueError(f"signal_mode must be 'precomputed' or 'online', got {signal_mode!r}")
    market = market if market is not None else load_market(spec)
    execution = spec.execution
    venue = Venue(execution.venue)

    engine = BacktestEngine(BacktestEngineConfig(logging=LoggingConfig(bypass_logging=True)))
    instrument_ids = {s: InstrumentId.from_str(f"{s}-PERP.{execution.venue}") for s in market.symbols}
    funding_module = FundingSettlementModule(market, instrument_ids)
    engine.add_venue(
        venue=venue,
        oms_type=OmsType.NETTING,
        account_type=AccountType.MARGIN,
        starting_balances=[Money(spec.initial_cash, USDT)],
        base_currency=USDT,
        default_leverage=Decimal(str(execution.max_leverage)),
        modules=[funding_module],
    )

    spec_str = bar_spec(market.exec_timeframe)
    bar_types: Dict[str, BarType] = {}
    for j, s in enumerate(market.symbols):
        inst = market.instruments[s]
        engine.add_instrument(make_instrument(inst, execution.venue, execution.cost_rate, execution.max_leverage))
        bar_type = BarType.from_str(f"{s}-PERP.{execution.venue}-{spec_str}-LAST-EXTERNAL")
        bar_types[s] = bar_type
        p, vp = inst.price_precision, inst.size_precision
        ts_ns = market.close_time.asi8
        engine.add_data(
            [
                Bar(
                    bar_type,
                    Price(market.open[t, j], p),
                    Price(market.high[t, j], p),
                    Price(market.low[t, j], p),
                    Price(market.close[t, j], p),
                    Quantity(market.volume[t, j], vp),
                    int(ts_ns[t]),
                    int(ts_ns[t]),
                )
                for t in range(market.n_bars)
                # Every listed bar, hole-filling flat bars included, so both engines see the same
                # inputs; the policy's `quoted` mask is what forbids trading on a hole.
                if market.tradable[t, j]
            ]
        )

    precomputed = None
    if signal_mode == "precomputed":
        precomputed = weights if weights is not None else compute_signal(
            spec.strategy, market.frames(), spec.params, execution.signal_timeframe
        )
    signal_feeds = {}
    for j, s in enumerate(market.symbols):
        listed = market.tradable[:, j]
        feeds = {"funding": pd.Series(np.where(listed, market.funding_raw[:, j], np.nan), index=market.open_time)}
        if market.funding_settle_src is not None:
            feeds["funding_settle"] = pd.Series(np.where(listed, market.funding_settle_src[:, j], np.nan),
                                                index=market.open_time)
        if market.quote_volume is not None:
            feeds["quote_volume"] = pd.Series(market.quote_volume[:, j], index=market.open_time)
        signal_feeds[s] = feeds
    strategy = TargetWeightStrategy(
        spec, market.instruments, instrument_ids, bar_types, signal_feeds,
        market.close_time, market.tradable, market.quoted, market.force_exit, precomputed,
    )
    engine.add_strategy(strategy)
    engine.run()

    result = build_result(
        "nautilus", spec, strategy.policy, strategy.fills, funding_module.ts, funding_module.amounts
    )
    result.summary["signal_mode"] = signal_mode
    result.summary["orders_denied_or_rejected"] = _count_unfilled(engine)
    engine.dispose()
    return result


def _count_unfilled(engine: BacktestEngine) -> int:
    report = engine.trader.generate_orders_report()
    if report is None or len(report) == 0:
        return 0
    return int((~report["status"].isin(["FILLED"])).sum())


__all__ = ["FundingSettlementModule", "bar_spec", "make_instrument", "run_nautilus"]
