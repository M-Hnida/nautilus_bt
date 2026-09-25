"""
Research engines over the canonical market panel.

* `run_simulation` -- the EXACT research engine. One compiled (Numba) loop over execution
  bars: funding, the shared `policy_step` kernel, and a NETTING ledger with the same
  accounting rules as a Nautilus margin account (average open price, realised PnL on
  reductions, commission and funding booked to the balance). This is the engine whose numbers are
  reconciled against NautilusTrader.
* `run_vectorbt_screen` -- the FAST screen. Same signal and execution timing through
  `vbt.Portfolio.from_orders`, but no equity-path logic: fixed gear only (CPPI uses the
  initial gear), no lot rounding, no min notional, no deadband, no breaker, no barriers.
  Use it to rank ideas; never quote it as a result.

Per-bar order at close timestamp ts (identical in the Nautilus harness):
  funding settles on the pre-trade position -> policy decides -> orders fill at close[ts].

Compiled functions here are NOT disk-cached (`@njit`, not `cache=True`): Numba invalidates a
cached function only when its own file changes, so a caller in one module would keep serving
stale machine code after a callee in another module changed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.core.cppi import compute_cppi_gear
from numba import njit

from vectorflow.sim.market import MarketData, load_market
from vectorflow.sim.policy import (
    return_stats,
    I_HALTED,
    I_STATUS,
    I_TERMINATED,
    ORDER_REASON,
    S_GEAR,
    S_SOD,
    STATUS,
    ExecutionPolicy,
    daily_equity,
    day_keys,
    policy_step,
)
from vectorflow.sim.signals import compute_signal
from vectorflow.sim.spec import RunSpec
from vectorflow.validation.funding_ledger import funding_adjusted_closes

MONEY_PRECISION: int = 8  # USDT precision in Nautilus
MONEY_SCALE: float = 10.0 ** MONEY_PRECISION


@dataclass
class EngineResult:
    engine: str
    records: pd.DataFrame
    fills: pd.DataFrame
    funding: pd.Series
    summary: Dict[str, Any]
    events: List[Dict[str, Any]] = field(default_factory=list)


def decision_matrix(weights: pd.DataFrame, market: MarketData) -> np.ndarray:
    """Unit weights on the execution grid: row t holds the decision taken at close_time[t]
    (NaN rows = no decision). Decisions must land on execution-bar closes."""
    weights = weights.reindex(columns=market.symbols)
    inside = (weights.index >= market.close_time[0]) & (weights.index <= market.close_time[-1])
    weights = weights.loc[inside]
    pos = market.close_time.get_indexer(weights.index)
    if np.any(pos < 0):
        bad = weights.index[pos < 0][:3].tolist()
        raise ValueError(f"Signal decisions are not on the execution grid, e.g. {bad}")
    out = np.full((market.n_bars, len(market.symbols)), np.nan)
    out[pos] = weights.to_numpy(dtype=np.float64)
    return out


@njit
def funding_payments(qty: np.ndarray, marks: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Per-position funding cash flow (longs pay a positive rate), rounded like Money."""
    out = np.empty(qty.shape[0])
    for j in range(qty.shape[0]):
        out[j] = np.rint(-qty[j] * marks[j] * rates[j] * MONEY_SCALE) / MONEY_SCALE
    return out


@njit
def ledger_fill(
    j: int, delta: float, price: float, cost_rate: float,
    qty: np.ndarray, avg_px: np.ndarray, size_scale: float, balance: float,
):
    """NETTING fill: one net position per symbol, Nautilus margin-account semantics.

    Returns (new_balance, commission). Mutates qty / avg_px in place.
    """
    fee = np.rint(abs(delta) * price * cost_rate * MONEY_SCALE) / MONEY_SCALE
    balance -= fee
    q0 = qty[j]
    q1 = np.rint((q0 + delta) * size_scale) / size_scale
    if q0 == 0.0 or np.sign(q0) == np.sign(delta):
        avg_px[j] = (abs(q0) * avg_px[j] + abs(delta) * price) / abs(q1)
    else:
        closed = min(abs(delta), abs(q0))
        balance += closed * (price - avg_px[j]) * np.sign(q0)
        if abs(delta) > abs(q0):
            avg_px[j] = price
        elif q1 == 0.0:
            avg_px[j] = 0.0
    qty[j] = q1
    return balance, fee


@njit
def _simulate(
    ts_ns, day_key, close, low, high, funding_settle, decisions, has_decision, tradable, quoted, force_exit,
    initial_cash, cost_rate, stop_when_terminated,
    config, fstate, istate, pending, qty_step, size_scale, min_qty, min_notional,
):
    n_bars, n = close.shape
    qty = np.zeros(n)
    avg_px = np.zeros(n)
    balance = initial_cash
    out_delta = np.zeros(n)
    rec = np.empty((n_bars, 7))          # equity, worst, balance, gross, gear, sod, halted
    rec_status = np.empty(n_bars, dtype=np.int8)
    rec_events = np.zeros(n_bars, dtype=np.int8)
    fund = np.zeros(n_bars)
    fund_flag = np.zeros(n_bars, dtype=np.bool_)
    cap = n_bars * n
    fill_bar = np.empty(cap, dtype=np.int64)
    fill_sym = np.empty(cap, dtype=np.int64)
    fill_qty = np.empty(cap)
    fill_px = np.empty(cap)
    fill_fee = np.empty(cap)
    fill_reason = np.empty(cap, dtype=np.int8)
    n_fills = 0
    t_end = n_bars
    for t in range(n_bars):
        if stop_when_terminated and istate[I_TERMINATED] == 1:
            t_end = t
            break
        any_rate = False
        any_pos = False
        for j in range(n):
            any_rate = any_rate or funding_settle[t, j] != 0.0
            any_pos = any_pos or qty[j] != 0.0
        if any_rate and any_pos:
            pay = funding_payments(qty, close[t], funding_settle[t])
            total = 0.0
            for j in range(n):
                total += pay[j]
            balance += total
            fund[t] = total
            fund_flag[t] = True

        reason, events, equity, worst, gross = policy_step(
            t, ts_ns[t], day_key[t], close[t], low[t], high[t], balance, qty, avg_px,
            decisions[t], has_decision[t], config, fstate, istate, pending, qty_step, size_scale, min_qty, min_notional,
            tradable[t], quoted[t], force_exit[t], out_delta,
        )
        rec[t, 0] = equity
        rec[t, 1] = worst
        rec[t, 2] = balance
        rec[t, 3] = gross
        rec[t, 4] = fstate[S_GEAR]
        rec[t, 5] = fstate[S_SOD]
        rec[t, 6] = istate[I_HALTED]
        rec_status[t] = istate[I_STATUS]
        rec_events[t] = events
        if reason != 0:
            for j in range(n):
                if out_delta[j] != 0.0:
                    price = close[t, j]
                    balance, fee = ledger_fill(j, out_delta[j], price, cost_rate, qty, avg_px, size_scale[j], balance)
                    fill_bar[n_fills] = t
                    fill_sym[n_fills] = j
                    fill_qty[n_fills] = out_delta[j]
                    fill_px[n_fills] = price
                    fill_fee[n_fills] = fee
                    fill_reason[n_fills] = reason
                    n_fills += 1
    return (t_end, rec, rec_status, rec_events, fund, fund_flag,
            fill_bar[:n_fills], fill_sym[:n_fills], fill_qty[:n_fills], fill_px[:n_fills],
            fill_fee[:n_fills], fill_reason[:n_fills])


def run_simulation(
    spec: RunSpec,
    market: Optional[MarketData] = None,
    weights: Optional[pd.DataFrame] = None,
    stop_when_terminated: bool = False,
) -> EngineResult:
    market = market if market is not None else load_market(spec)
    if weights is None:
        weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    decisions = decision_matrix(weights, market)
    has_decision = ~np.all(np.isnan(decisions), axis=1)

    policy = ExecutionPolicy(spec, market.symbols, market.instruments)
    tradable = market.tradable
    # Untradable symbols hold no position; zero prices keep the compiled arithmetic finite.
    close = np.where(tradable, market.close, 0.0)
    low = np.where(tradable, market.low, 0.0)
    high = np.where(tradable, market.high, 0.0)
    (t_end, rec, rec_status, rec_events, fund, fund_flag,
     fill_bar, fill_sym, fill_qty, fill_px, fill_fee, fill_reason) = _simulate(
        market.close_time.asi8, day_keys(market.close_time, spec), close, low, high,
        market.funding_settle, decisions, has_decision, tradable, market.quoted, market.force_exit,
        float(spec.initial_cash), spec.execution.cost_rate,
        stop_when_terminated, policy.config, policy.fstate, policy.istate, policy.pending,
        policy.qty_step, policy.size_scale, policy.min_qty, policy.min_notional,
    )

    index = market.close_time[:t_end]
    frame = pd.DataFrame(
        {
            "equity": rec[:t_end, 0], "worst_intrabar_equity": rec[:t_end, 1], "balance": rec[:t_end, 2],
            "gross_exposure": rec[:t_end, 3], "gear": rec[:t_end, 4], "sod_reference": rec[:t_end, 5],
            "halted": rec[:t_end, 6].astype(bool),
            "status": pd.Series(rec_status[:t_end]).map(STATUS).to_numpy(),
        },
        index=index,
    )
    frame.index.name = "ts"
    policy.set_bulk_results(frame, rec_events[:t_end])
    fills = [
        {"ts": market.close_time[b], "symbol": market.symbols[j], "qty": float(q), "price": float(px),
         "commission": float(fee), "reason": ORDER_REASON[int(r)]}
        for b, j, q, px, fee, r in zip(fill_bar, fill_sym, fill_qty, fill_px, fill_fee, fill_reason)
    ]
    flagged = np.flatnonzero(fund_flag[:t_end])
    return build_result(
        "research", spec, policy, fills, list(market.close_time[flagged]), [float(x) for x in fund[flagged]]
    )


def build_result(
    engine: str,
    spec: RunSpec,
    policy: ExecutionPolicy,
    fills: List[Dict[str, Any]],
    funding_ts: List[pd.Timestamp],
    funding_amounts: List[float],
) -> EngineResult:
    fills_df = pd.DataFrame(fills, columns=["ts", "symbol", "qty", "price", "commission", "reason"])
    funding = pd.Series(funding_amounts, index=pd.DatetimeIndex(funding_ts, tz="UTC"), dtype=float, name="funding")
    summary = policy.summary()
    summary.update(
        {
            "engine": engine,
            "n_fills": int(len(fills_df)),
            "traded_notional": float((fills_df["qty"].abs() * fills_df["price"]).sum()) if len(fills_df) else 0.0,
            "total_commission": float(fills_df["commission"].sum()) if len(fills_df) else 0.0,
            "total_funding": float(funding.sum()),
            "execution_delay_bars": spec.execution.execution_delay_bars,
            "execution_label": "UNREALISTIC (SAME-BAR LOOKAHEAD BIAS)" if spec.execution.is_same_bar else "causal",
        }
    )
    return EngineResult(engine, policy.records_frame(), fills_df, funding, summary, policy.events)


def run_vectorbt_screen(
    spec: RunSpec,
    market: Optional[MarketData] = None,
    weights: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Fast idealised screen on the same signal and timing. See module docstring for gaps."""
    market = market if market is not None else load_market(spec)
    if weights is None:
        weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    decisions = decision_matrix(weights, market)
    delay = spec.execution.execution_delay_bars
    executed = np.full_like(decisions, np.nan)
    if delay:
        executed[delay:] = decisions[:-delay]
    else:
        executed[:] = decisions
    if spec.trade_start is not None:
        executed[market.close_time < spec.trade_start] = np.nan
    executed[~market.tradable & ~np.isnan(executed)] = 0.0

    if spec.sizing.mode == "fixed":
        gear = spec.sizing.gross_scale
    else:
        gear = compute_cppi_gear(
            spec.initial_cash, spec.cppi_floor, spec.sizing.cushion_multiplier, spec.sizing.gear_cap,
            params=dict(spec.sizing.cppi_params),
        )
    size = pd.DataFrame(executed * gear, index=market.close_time, columns=market.symbols)
    closes = pd.DataFrame(market.close, index=market.close_time, columns=market.symbols).ffill().bfill()
    if spec.execution.use_funding:
        closes = funding_adjusted_closes(
            closes, pd.DataFrame(market.funding_settle, index=market.close_time, columns=market.symbols)
        )
    portfolio = vbt.Portfolio.from_orders(
        close=closes,
        size=size,
        size_type="targetpercent",
        fees=spec.execution.cost_rate,
        init_cash=spec.initial_cash,
        cash_sharing=True,
        group_by=True,
        freq=market.exec_timeframe,
    )
    equity = portfolio.value()
    if spec.trade_start is not None:
        equity = equity[equity.index >= spec.trade_start]
    daily = daily_equity(equity, spec.prop.daily_reset_hour if spec.prop else 0)
    stats = return_stats(daily, equity, market.exec_timeframe)
    return {
        "engine": "vectorbt_screen",
        "portfolio": portfolio,
        "equity": equity,
        "summary": {
            "final_equity": float(equity.iloc[-1]),
            "total_return": float(equity.iloc[-1] / spec.initial_cash - 1.0),
            **stats,
            "n_orders": int(portfolio.orders.count()),
            "gear": float(gear),
            "not_modelled": ["equity-path sizing (CPPI uses initial gear)", "lot rounding", "min notional",
                             "deadband", "breaker", "prop barriers"],
        },
    }


__all__ = [
    "EngineResult",
    "build_result",
    "decision_matrix",
    "funding_payments",
    "ledger_fill",
    "run_simulation",
    "run_vectorbt_screen",
]
