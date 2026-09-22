#!/usr/bin/env python3
"""
Daily Net-Liquidation Equity Recorder for NautilusTrader Backtests
==================================================================
`engine.trader.generate_account_report(venue)["total"]` returns the CASH BALANCE
and is only emitted when the account changes. For a strategy that rebalances
every few days and then holds, that produces a sparse, irregularly sampled curve
which misses unrealised mark-to-market P&L entirely. Feeding such a curve into
Sharpe / drawdown / bootstrap analysis silently inflates Sharpe (multi-day gaps
annualised as if they were daily) and understates drawdown.

This actor instead samples true net liquidation equity
(`Portfolio.equity(venue)`, i.e. balances plus unrealised P&L) once per daily
bar, so the resulting curve is evenly spaced and comparable with the VectorBT
path.

Usage:
    recorder = DailyEquityRecorder(DailyEquityRecorderConfig(venue="BYBIT"))
    engine.add_actor(recorder)
    engine.run()
    equity = recorder.series()
    if not recorder.is_daily_complete(expected_days):
        ...
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from nautilus_trader.common.actor import Actor
from nautilus_trader.config import ActorConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.identifiers import Venue


class DailyEquityRecorderConfig(ActorConfig, frozen=True):
    """Configuration for the daily equity sampling actor."""

    venue: str = "BYBIT"
    #: Account base currency. `equity()` is per-currency, so this selects the
    #: figure to record when the account holds more than one currency.
    base_currency: str = "USDT"
    #: BarType strings to subscribe to. An Actor receives no bars without an
    #: explicit subscription, so this must be populated or the recorder is inert.
    bar_types: tuple[str, ...] = ()
    #: Optional lookup {instrument_id: {date: funding_rate}} for perpetual funding settlement.
    funding_lookup: Optional[Dict[str, Dict[Any, float]]] = None


class DailyEquityRecorder(Actor):
    """Samples net liquidation equity once per daily bar and keeps the last value."""

    def __init__(self, config: DailyEquityRecorderConfig) -> None:
        super().__init__(config)
        self._venue = config.venue
        self._base_currency = config.base_currency
        self._funding_lookup = config.funding_lookup or {}
        self._records: Dict[pd.Timestamp, float] = {}
        self._raw_equity_records: Dict[pd.Timestamp, float] = {}
        self._funding_pnl_records: Dict[pd.Timestamp, float] = {}
        self._cumulative_funding: float = 0.0
        self._bars_seen = 0
        self._missing_equity = 0
        self._first_error: Optional[str] = None
        self._currencies_seen: set[str] = set()

    def on_start(self) -> None:
        for raw in self.config.bar_types:
            self.subscribe_bars(BarType.from_str(raw))

    def on_bar(self, bar: Bar) -> None:
        self._bars_seen += 1
        inst_str = bar.bar_type.instrument_id.value
        ts = pd.Timestamp(bar.ts_event, unit="ns", tz="UTC").normalize()

        # Settle perpetual funding on position held into this bar
        if self._funding_lookup and inst_str in self._funding_lookup:
            pos_qty = float(self.portfolio.net_position(bar.bar_type.instrument_id))
            if abs(pos_qty) > 1e-8:
                lookup_map = self._funding_lookup[inst_str]
                rate = None
                for k in (ts, ts.normalize(), ts.date()):
                    if k in lookup_map:
                        rate = float(lookup_map[k])
                        break
                if rate is not None:
                    # Long pays positive funding, short receives
                    payment = -pos_qty * float(bar.close) * rate
                    self._cumulative_funding += payment

        raw_equity = self._read_equity()
        if raw_equity is None:
            self._missing_equity += 1
            return

        self._raw_equity_records[ts] = raw_equity
        self._funding_pnl_records[ts] = self._cumulative_funding
        self._records[ts] = raw_equity + self._cumulative_funding

    def _read_equity(self) -> Optional[float]:
        """Net liquidation equity in the account base currency.

        IMPORTANT (nautilus_trader >= 1.2x): the object an Actor sees via
        `self.portfolio` is a `PortfolioFacade`, and
        `PortfolioFacade.equity(venue=...)` is declared `cpdef dict equity(...)`
        -> it returns ``dict[Currency, Money]`` (per-currency net liquidation),
        NOT a single Money. The concrete `Portfolio.equity` returns Money, which
        is why ``float(portfolio.equity(...))`` works outside an Actor but
        raises inside one. Handling both shapes keeps this portable.

        Equity itself is the correct metric: for margin accounts nautilus
        computes ``balance.total + sum(unrealized_pnl(open positions))``, i.e.
        true net liquidation including mark-to-market.
        """
        # `equity()` expects a Venue object; a bare venue string raises.
        # Try the explicit venue first, then the unqualified all-venues sweep.
        for kwargs in ({"venue": Venue(self._venue)}, {}):
            try:
                value: Any = self.portfolio.equity(**kwargs)
            except Exception as exc:  # noqa: BLE001 - recorded for diagnostics
                if self._first_error is None:
                    self._first_error = f"{type(exc).__name__}: {exc}"
                continue
            if value is None:
                continue

            # Facade shape: {Currency: Money} per-currency net liquidation.
            if isinstance(value, dict):
                if not value:
                    continue
                self._currencies_seen.update(str(c) for c in value)
                chosen = value.get(self._base_currency)
                if chosen is None:
                    # Fall back to the sole entry; summing across currencies is
                    # meaningless without FX conversion, so refuse if ambiguous.
                    if len(value) > 1:
                        if self._first_error is None:
                            self._first_error = (
                                f"multi-currency equity {sorted(str(c) for c in value)} "
                                f"and no {self._base_currency} leg to select"
                            )
                        return None
                    chosen = next(iter(value.values()))
                return self._as_float(chosen)

            out = self._as_float(value)
            if out is not None:
                return out
            if self._first_error is None:
                self._first_error = f"unconvertible equity type {type(value)}"
        return None

    @staticmethod
    def _as_float(value: Any) -> Optional[float]:
        """Coerce a nautilus Money/Rust-backed object (or number) to float."""
        try:
            return float(value)
        except (TypeError, ValueError):
            pass
        for attr in ("as_double", "as_f64_c"):
            fn = getattr(value, attr, None)
            if callable(fn):
                try:
                    return float(fn())
                except Exception:  # noqa: BLE001
                    continue
        raw = getattr(value, "raw", None)
        if raw is not None:
            try:
                return float(raw)
            except (TypeError, ValueError):
                pass
        return None

    def series(self) -> pd.Series:
        """Sorted, de-duplicated daily net liquidation equity curve."""
        if not self._records:
            return pd.Series(dtype=float)
        s = pd.Series(self._records)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.astype(float)

    def raw_equity_series(self) -> pd.Series:
        """Sorted, de-duplicated daily raw equity curve (before funding)."""
        if not self._raw_equity_records:
            return pd.Series(dtype=float)
        s = pd.Series(self._raw_equity_records)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.astype(float)

    def funding_series(self) -> pd.Series:
        """Sorted, de-duplicated cumulative funding PnL series."""
        if not self._funding_pnl_records:
            return pd.Series(dtype=float)
        s = pd.Series(self._funding_pnl_records)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.astype(float)

    @property
    def cumulative_funding(self) -> float:
        return self._cumulative_funding

    @property
    def bars_seen(self) -> int:
        return self._bars_seen

    @property
    def missing_equity_samples(self) -> int:
        return self._missing_equity

    @property
    def first_error(self) -> Optional[str]:
        return self._first_error

    @property
    def currencies_seen(self) -> List[str]:
        """Currencies the account reported across all samples (diagnostics)."""
        return sorted(self._currencies_seen)

    def is_daily_complete(self, expected_days: int, tolerance: int = 2) -> bool:
        """True when the curve has roughly one point per calendar day with no gaps."""
        s = self.series()
        if len(s) < max(1, expected_days - tolerance):
            return False
        gaps = s.index.to_series().diff().dropna().dt.days
        return bool((gaps <= 1).all())
