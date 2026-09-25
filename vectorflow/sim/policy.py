"""
Engine-agnostic execution policy: the ONLY place that turns signals into orders.

`policy_step` is a Numba kernel called once per execution-bar close, after every
instrument's bar for that timestamp is known and after funding has settled, with the
account state as the calling engine sees it. The research simulator calls it inside its
compiled loop; the Nautilus strategy calls it through `ExecutionPolicy.on_bar`. Sizing,
deadband, lot rounding, the daily-loss breaker, barrier verdicts and the profit target all
live in this one compiled function, so the two engines cannot disagree on any of them.
No fastmath, and every sum is an explicit left-to-right loop, so results do not depend on
library summation order.

Bar sequence inside `policy_step` (bar interval (ts - exec_tf, ts]):
  1. mark equity at the close, and the pessimistic intrabar equity (each open position at
     its adverse extreme simultaneously);
  2. prop barrier audit of the bar interval against the CURRENT day's reference
     (a breach terminates the account and flattens);
  3. pre-emptive breaker at the close (flatten, halt until the next daily reset);
  4. daily reset if the bar starts a new day (new SOD reference, breaker re-armed);
  5. profit target (optionally flatten and stop);
  6. queue a new decision for `bar + delay`; execute a due decision;
  7. close any position in a symbol on its last bar before delisting (`force_exit`).
Unlisted symbols get a zero target and are never marked. Listed symbols without a real print
on this bar (`quoted` false, e.g. an archive hole) are marked at their last price but receive no
order of any kind -- rebalance, breaker, barrier, target or delisting exit wait for a real bar.

Compiled functions here are NOT disk-cached (`@njit`, not `cache=True`): Numba invalidates a
cached function only when its own file changes, so a caller in one module would keep serving
stale machine code after a callee in another module changed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import vectorbt as vbt  # noqa: F401  (registers the .vbt pandas accessor used by return_stats)
from numba import njit

from vectorflow.core.cppi import (
    DEFAULT_EXPECTED_WIN_RETURN_PCT,
    DEFAULT_TARGET_EQUITY,
    DEFAULT_TERMINAL_GEAR_FLOOR,
    DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT,
    cppi_gear_kernel,
)
from vectorflow.sim.market import InstrumentSpec
from vectorflow.sim.spec import RunSpec

_NS_PER_HOUR = 3_600_000_000_000
_NS_PER_DAY = 24 * _NS_PER_HOUR
NO_TRADE_START = np.iinfo(np.int64).min

# Float config vector (`config`)
(C_INITIAL, C_DELAY, C_HAS_PROP, C_MAX_LOSS, C_TRAILING, C_DAILY_LOSS, C_BASIS, C_BREAKER, C_TARGET,
 C_HALT_ON_TARGET, C_MARK_CLOSE, C_CPPI, C_GROSS_SCALE, C_M, C_CAP, C_FLOOR, C_MAX_LEV, C_DB_MODE,
 C_DB_THR, C_RATCHET, C_MAX_RATCHET, C_TAPER, C_TARGET_EQ, C_TAPER_THR, C_EXP_WIN, C_GEAR_FLOOR) = range(26)
N_CONFIG = 26
# Float state vector (`fstate`)
S_SOD, S_HWM, S_GEAR, S_WORST_DAY_CLOSE, S_WORST_DAY_INTRABAR, S_MIN_EQ_CLOSE, S_MIN_EQ_INTRABAR = range(7)
N_FSTATE = 7
# Int state vector (`istate`)
(I_TRADE_START_NS, I_STARTED, I_DAY, I_HALTED, I_STATUS, I_TERMINATED, I_FAIL_REASON, I_PENDING_DUE,
 I_HAS_PENDING, I_BREAKERS, I_REBALANCES, I_FAIL_TS, I_PASS_TS) = range(13)
N_ISTATE = 13

STATUS = {0: "active", 1: "passed", 2: "failed"}
FAIL_REASON = {0: None, 1: "max_loss", 2: "daily_loss"}
ORDER_REASON = {1: "rebalance", 2: "breaker", 3: "barrier", 4: "target", 5: "delisting"}
EV_START, EV_BREAKER, EV_FAILED, EV_PASSED = 1, 2, 4, 8


@dataclass(frozen=True)
class Order:
    index: int          # column in the market panel
    qty: float          # signed quantity delta (already on the lot grid)
    reason: str         # "rebalance" | "breaker" | "barrier" | "target" | "delisting"


@dataclass(frozen=True)
class AccountView:
    """What the policy needs from an engine's account at a bar close."""

    balance: float          # realised cash balance (fees, realised PnL and funding booked)
    qty: np.ndarray         # signed position per symbol
    avg_px: np.ndarray      # average open price per symbol (0 when flat)


@njit
def _sod_basis(config: np.ndarray, equity: float, balance: float) -> float:
    basis = config[C_BASIS]
    if basis == 1.0:
        return balance
    if basis == 2.0:
        return max(equity, balance)
    return equity


@njit
def _flatten(qty: np.ndarray, quoted: np.ndarray, out_delta: np.ndarray) -> None:
    for j in range(qty.shape[0]):
        out_delta[j] = -qty[j] if (qty[j] != 0.0 and quoted[j]) else 0.0


@njit
def _gear(config: np.ndarray, equity: float) -> float:
    if config[C_CPPI] == 0.0:
        return config[C_GROSS_SCALE]
    return cppi_gear_kernel(
        equity, config[C_FLOOR], config[C_M], config[C_CAP], config[C_RATCHET] != 0.0, config[C_MAX_RATCHET], 1.0,
        config[C_TAPER] != 0.0, config[C_TARGET_EQ], config[C_TAPER_THR], config[C_EXP_WIN], config[C_GEAR_FLOOR],
    )


@njit
def _rebalance(
    config: np.ndarray, fstate: np.ndarray, weights: np.ndarray, equity: float, close: np.ndarray, qty: np.ndarray,
    qty_step: np.ndarray, size_scale: np.ndarray, min_qty: np.ndarray, min_notional: np.ndarray,
    tradable: np.ndarray, quoted: np.ndarray, out_delta: np.ndarray,
) -> int:
    n = close.shape[0]
    gear = _gear(config, equity)
    fstate[S_GEAR] = gear
    w = np.empty(n)
    gross = 0.0
    for j in range(n):
        w[j] = 0.0 if (np.isnan(weights[j]) or not tradable[j]) else weights[j] * gear
        gross += abs(w[j])
    if gross > config[C_MAX_LEV]:
        for j in range(n):
            w[j] *= config[C_MAX_LEV] / gross

    safe_equity = max(equity, 1e-12)
    target = np.empty(n)
    drift_sum = 0.0
    any_edge = False
    active = np.zeros(n, dtype=np.bool_)
    for j in range(n):
        raw = w[j] * equity / close[j] if tradable[j] else 0.0
        steps = np.floor(abs(raw) / qty_step[j] + 1e-9)
        target[j] = np.rint(np.sign(raw) * steps * qty_step[j] * size_scale[j]) / size_scale[j]
        drift = abs(target[j] * close[j] / safe_equity - qty[j] * close[j] / safe_equity) if tradable[j] else 0.0
        drift_sum += drift
        edge = (target[j] != 0.0 and qty[j] == 0.0) or (target[j] == 0.0 and qty[j] != 0.0)
        any_edge = any_edge or edge
        mode = config[C_DB_MODE]
        active[j] = True if mode != 2.0 else (drift >= config[C_DB_THR] or edge)

    if config[C_DB_MODE] == 1.0 and drift_sum <= config[C_DB_THR] and not any_edge:
        return 0

    count = 0
    for j in range(n):
        if not active[j] or not tradable[j] or not quoted[j]:
            continue
        delta = np.rint((target[j] - qty[j]) * size_scale[j]) / size_scale[j]
        if delta == 0.0:
            continue
        if target[j] != 0.0 and (abs(delta) < min_qty[j] or abs(delta) * close[j] < min_notional[j]):
            continue
        out_delta[j] = delta
        count += 1
    return count


@njit
def _execute_pending(
    config: np.ndarray, fstate: np.ndarray, istate: np.ndarray, pending: np.ndarray, equity: float,
    close: np.ndarray, qty: np.ndarray, qty_step: np.ndarray, size_scale: np.ndarray, min_qty: np.ndarray,
    min_notional: np.ndarray, tradable: np.ndarray, quoted: np.ndarray, out_delta: np.ndarray,
) -> bool:
    count = _rebalance(config, fstate, pending, equity, close, qty, qty_step, size_scale, min_qty, min_notional,
                       tradable, quoted, out_delta)
    istate[I_HAS_PENDING] = 0
    if count > 0:
        istate[I_REBALANCES] += 1
    return count > 0


@njit
def policy_step(
    bar: int, ts_ns: int, day_key: int,
    close: np.ndarray, low: np.ndarray, high: np.ndarray,
    balance: float, qty: np.ndarray, avg_px: np.ndarray,
    decision: np.ndarray, has_decision: bool,
    config: np.ndarray, fstate: np.ndarray, istate: np.ndarray, pending: np.ndarray,
    qty_step: np.ndarray, size_scale: np.ndarray, min_qty: np.ndarray, min_notional: np.ndarray,
    tradable: np.ndarray, quoted: np.ndarray, force_exit: np.ndarray, out_delta: np.ndarray,
):
    """One bar of the policy. Mutates fstate, istate, pending; writes orders to out_delta.

    Returns (order_reason, event_bits, equity, worst_intrabar_equity, gross_exposure).
    """
    n = close.shape[0]
    equity = balance
    worst = balance
    for j in range(n):
        out_delta[j] = 0.0
        equity += qty[j] * (close[j] - avg_px[j])
        adverse = low[j] if qty[j] > 0.0 else high[j]
        worst += qty[j] * (adverse - avg_px[j])
    reason = 0
    events = 0
    flattened = False
    has_prop = config[C_HAS_PROP] != 0.0

    if istate[I_STARTED] == 0 and ts_ns >= istate[I_TRADE_START_NS]:
        istate[I_STARTED] = 1
        istate[I_DAY] = day_key
        fstate[S_SOD] = _sod_basis(config, equity, balance)
        fstate[S_HWM] = equity
        events |= EV_START

    if istate[I_STARTED] == 1 and istate[I_TERMINATED] == 0:
        fstate[S_WORST_DAY_CLOSE] = min(fstate[S_WORST_DAY_CLOSE], equity / fstate[S_SOD] - 1.0)
        fstate[S_WORST_DAY_INTRABAR] = min(fstate[S_WORST_DAY_INTRABAR], worst / fstate[S_SOD] - 1.0)
        fstate[S_MIN_EQ_CLOSE] = min(fstate[S_MIN_EQ_CLOSE], equity)
        fstate[S_MIN_EQ_INTRABAR] = min(fstate[S_MIN_EQ_INTRABAR], worst)

        if has_prop:
            probe = equity if config[C_MARK_CLOSE] != 0.0 else worst
            anchor = fstate[S_HWM] if config[C_TRAILING] != 0.0 else config[C_INITIAL]
            fail = 0
            if probe <= anchor * (1.0 - config[C_MAX_LOSS]):
                fail = 1
            elif probe <= fstate[S_SOD] * (1.0 - config[C_DAILY_LOSS]):
                fail = 2
            if fail != 0:
                istate[I_STATUS] = 2
                istate[I_TERMINATED] = 1
                istate[I_FAIL_REASON] = fail
                istate[I_FAIL_TS] = ts_ns
                events |= EV_FAILED
                _flatten(qty, quoted, out_delta)
                reason = 3
                flattened = True

        if (
            istate[I_TERMINATED] == 0 and istate[I_HALTED] == 0 and has_prop and not np.isnan(config[C_BREAKER])
            and equity <= fstate[S_SOD] * (1.0 - config[C_BREAKER])
        ):
            istate[I_HALTED] = 1
            istate[I_BREAKERS] += 1
            istate[I_HAS_PENDING] = 0
            events |= EV_BREAKER
            _flatten(qty, quoted, out_delta)
            reason = 2
            flattened = True

        if day_key != istate[I_DAY]:
            istate[I_DAY] = day_key
            fstate[S_SOD] = _sod_basis(config, equity, balance)
            istate[I_HALTED] = 0

        if (
            istate[I_TERMINATED] == 0 and has_prop and not np.isnan(config[C_TARGET]) and istate[I_STATUS] == 0
            and equity >= config[C_INITIAL] * (1.0 + config[C_TARGET])
        ):
            istate[I_STATUS] = 1
            istate[I_PASS_TS] = ts_ns
            events |= EV_PASSED
            if config[C_HALT_ON_TARGET] != 0.0:
                istate[I_TERMINATED] = 1
                _flatten(qty, quoted, out_delta)
                reason = 4
                flattened = True

        fstate[S_HWM] = max(fstate[S_HWM], equity)

    can_trade = istate[I_STARTED] == 1 and istate[I_TERMINATED] == 0 and istate[I_HALTED] == 0 and not flattened
    executed = False
    # A decision queued earlier that falls due exactly now executes BEFORE this bar's decision is
    # queued (otherwise a signal as fast as the execution delay would overwrite every decision
    # unexecuted). An older, overdue decision is superseded by the new one, never executed stale.
    if (can_trade and istate[I_HAS_PENDING] == 1 and bar >= istate[I_PENDING_DUE]
            and (bar == istate[I_PENDING_DUE] or not has_decision)):
        executed = True
        if _execute_pending(config, fstate, istate, pending, equity, close, qty, qty_step, size_scale,
                            min_qty, min_notional, tradable, quoted, out_delta):
            reason = 1
    if has_decision:
        for j in range(n):
            pending[j] = decision[j]
        istate[I_HAS_PENDING] = 1
        istate[I_PENDING_DUE] = bar + int(config[C_DELAY])
    # Zero-delay decisions execute on their own bar.
    if can_trade and not executed and istate[I_HAS_PENDING] == 1 and bar >= istate[I_PENDING_DUE]:
        if _execute_pending(config, fstate, istate, pending, equity, close, qty, qty_step, size_scale,
                            min_qty, min_notional, tradable, quoted, out_delta):
            reason = 1

    for j in range(n):
        if force_exit[j] and quoted[j] and qty[j] != 0.0:
            out_delta[j] = -qty[j]
            if reason == 0:
                reason = 5

    gross = 0.0
    for j in range(n):
        gross += abs(qty[j] * close[j])
    return reason, events, equity, worst, gross / max(equity, 1e-12)


def day_keys(close_time: pd.DatetimeIndex, spec: RunSpec) -> np.ndarray:
    """Trading-day number of each bar close under the spec's daily reset (tz + hour)."""
    prop = spec.prop
    hour = prop.daily_reset_hour if prop is not None else 0
    tz = prop.daily_reset_tz if prop is not None else "UTC"
    if tz.upper() == "UTC":
        return (close_time.asi8 - hour * _NS_PER_HOUR) // _NS_PER_DAY
    local = close_time.tz_convert(tz) - pd.Timedelta(hours=hour)
    return local.normalize().tz_localize(None).asi8 // _NS_PER_DAY


def _nan_if_none(value: Optional[float]) -> float:
    return float("nan") if value is None else float(value)


class ExecutionPolicy:
    """Holds the kernel's config/state arrays and exposes a per-bar Python entry point."""

    def __init__(self, spec: RunSpec, symbols: Sequence[str], instruments: Dict[str, InstrumentSpec]) -> None:
        self.spec = spec
        self.symbols = list(symbols)
        self.n = len(self.symbols)
        inst = [instruments[s] for s in self.symbols]
        self.qty_step = np.array([i.qty_step for i in inst], dtype=np.float64)
        self.size_precision = np.array([i.size_precision for i in inst], dtype=np.int64)
        self.size_scale = 10.0 ** self.size_precision.astype(np.float64)
        self.min_qty = np.array([i.min_qty for i in inst], dtype=np.float64)
        self.min_notional = np.array([i.min_notional for i in inst], dtype=np.float64)
        self.initial = float(spec.initial_cash)

        prop, sizing, cppi = spec.prop, spec.sizing, spec.sizing.cppi_params
        config = np.zeros(N_CONFIG)
        config[C_INITIAL] = self.initial
        config[C_DELAY] = spec.execution.execution_delay_bars
        config[C_HAS_PROP] = prop is not None
        if prop is not None:
            config[C_MAX_LOSS] = prop.max_loss_pct
            config[C_TRAILING] = prop.max_loss_type == "trailing"
            config[C_DAILY_LOSS] = prop.daily_loss_pct
            config[C_BASIS] = {"equity": 0.0, "balance": 1.0, "max": 2.0}[prop.daily_loss_basis]
            config[C_BREAKER] = _nan_if_none(prop.breaker_pct)
            config[C_TARGET] = _nan_if_none(prop.profit_target_pct)
            config[C_HALT_ON_TARGET] = prop.halt_on_target
            config[C_MARK_CLOSE] = prop.barrier_marking == "close"
        else:
            config[C_BREAKER] = config[C_TARGET] = float("nan")
        config[C_CPPI] = sizing.mode == "cppi"
        config[C_GROSS_SCALE] = sizing.gross_scale
        config[C_M] = sizing.cushion_multiplier
        config[C_CAP] = sizing.gear_cap
        config[C_FLOOR] = spec.cppi_floor
        config[C_MAX_LEV] = spec.execution.max_leverage
        config[C_DB_MODE] = {"none": 0.0, "l1": 1.0, "per_asset": 2.0}[spec.deadband.mode]
        config[C_DB_THR] = spec.deadband.threshold
        config[C_RATCHET] = bool(cppi.get("use_cushion_ratchet", False))
        config[C_MAX_RATCHET] = float(cppi.get("max_ratchet_gear", 0.44))
        config[C_TAPER] = bool(cppi.get("use_terminal_taper", False))
        config[C_TARGET_EQ] = float(cppi.get("target_equity", DEFAULT_TARGET_EQUITY))
        config[C_TAPER_THR] = float(cppi.get("terminal_taper_threshold_pct", DEFAULT_TERMINAL_TAPER_THRESHOLD_PCT))
        config[C_EXP_WIN] = float(cppi.get("expected_win_return_pct", DEFAULT_EXPECTED_WIN_RETURN_PCT))
        config[C_GEAR_FLOOR] = float(cppi.get("terminal_gear_floor", DEFAULT_TERMINAL_GEAR_FLOOR))
        self.config = config

        fstate = np.zeros(N_FSTATE)
        fstate[S_SOD] = fstate[S_HWM] = fstate[S_MIN_EQ_CLOSE] = fstate[S_MIN_EQ_INTRABAR] = self.initial
        fstate[S_GEAR] = float("nan")
        self.fstate = fstate
        istate = np.zeros(N_ISTATE, dtype=np.int64)
        istate[I_TRADE_START_NS] = spec.trade_start.value if spec.trade_start is not None else NO_TRADE_START
        istate[I_PENDING_DUE] = -1
        self.istate = istate
        self.pending = np.full(self.n, np.nan)
        self._out = np.zeros(self.n)
        self._records: List[Dict[str, Any]] = []
        self._events: List[Dict[str, Any]] = []
        self._frame: Optional[pd.DataFrame] = None

    # ── per-bar entry point (Nautilus, live) ────────────────────────────────
    def on_bar(
        self,
        bar_index: int,
        ts: pd.Timestamp,
        close: np.ndarray,
        low: np.ndarray,
        high: np.ndarray,
        account: AccountView,
        decision: Optional[np.ndarray] = None,
        tradable: Optional[np.ndarray] = None,
        force_exit: Optional[np.ndarray] = None,
        quoted: Optional[np.ndarray] = None,
    ) -> List[Order]:
        tradable = np.ones(self.n, dtype=np.bool_) if tradable is None else np.asarray(tradable, dtype=np.bool_)
        quoted = tradable if quoted is None else np.asarray(quoted, dtype=np.bool_)
        force_exit = np.zeros(self.n, dtype=np.bool_) if force_exit is None else np.asarray(force_exit, dtype=np.bool_)
        has_decision = decision is not None and not bool(np.all(np.isnan(decision)))
        dec = np.asarray(decision, dtype=np.float64) if has_decision else self.pending
        key = int(day_keys(pd.DatetimeIndex([ts]), self.spec)[0])
        reason, events, equity, worst, gross = policy_step(
            bar_index, ts.value, key, close, low, high, float(account.balance),
            np.asarray(account.qty, dtype=np.float64), np.asarray(account.avg_px, dtype=np.float64),
            dec, has_decision, self.config, self.fstate, self.istate, self.pending,
            self.qty_step, self.size_scale, self.min_qty, self.min_notional, tradable, quoted, force_exit, self._out,
        )
        self._records.append(self._record(ts, equity, worst, account.balance, gross))
        self._log_events(ts, events, equity)
        if reason == 0:
            return []
        label = ORDER_REASON[reason]
        return [Order(j, float(self._out[j]), label) for j in range(self.n) if self._out[j] != 0.0]

    def _record(self, ts: pd.Timestamp, equity: float, worst: float, balance: float, gross: float) -> Dict[str, Any]:
        return {
            "ts": ts, "equity": equity, "worst_intrabar_equity": worst, "balance": balance,
            "gross_exposure": gross, "gear": self.fstate[S_GEAR], "sod_reference": self.fstate[S_SOD],
            "halted": bool(self.istate[I_HALTED]), "status": STATUS[int(self.istate[I_STATUS])],
        }

    def _log_events(self, ts: pd.Timestamp, events: int, equity: float) -> None:
        if events & EV_START:
            self._events.append({"ts": ts, "event": "start", "equity": equity})
        if events & EV_FAILED:
            self._events.append({"ts": ts, "event": "failed", "reason": FAIL_REASON[int(self.istate[I_FAIL_REASON])],
                                 "equity": equity, "sod": self.fstate[S_SOD]})
        if events & EV_BREAKER:
            self._events.append({"ts": ts, "event": "breaker", "equity": equity, "sod": self.fstate[S_SOD]})
        if events & EV_PASSED:
            self._events.append({"ts": ts, "event": "passed", "equity": equity})

    # ── bulk results (research engine) ──────────────────────────────────────
    def set_bulk_results(self, frame: pd.DataFrame, event_bits: np.ndarray) -> None:
        """Adopt records produced inside the compiled research loop."""
        self._frame = frame
        for ts, bits, equity in zip(frame.index[event_bits != 0], event_bits[event_bits != 0],
                                    frame["equity"].to_numpy()[event_bits != 0]):
            self._log_events(ts, int(bits), float(equity))

    # ── reporting ───────────────────────────────────────────────────────────
    @property
    def terminated(self) -> bool:
        return bool(self.istate[I_TERMINATED])

    @property
    def events(self) -> List[Dict[str, Any]]:
        return self._events

    def records_frame(self) -> pd.DataFrame:
        if self._frame is not None:
            return self._frame
        return pd.DataFrame(self._records).set_index("ts")

    def summary(self) -> Dict[str, Any]:
        rec = self.records_frame()
        traded = rec[rec.index >= (self.spec.trade_start or rec.index[0])]
        daily = daily_equity(traded["equity"], self.spec.prop.daily_reset_hour if self.spec.prop else 0)
        fstate, istate = self.fstate, self.istate
        out: Dict[str, Any] = {
            "initial_cash": self.initial,
            "final_equity": float(traded["equity"].iloc[-1]),
            "total_return": float(traded["equity"].iloc[-1] / self.initial - 1.0),
            **return_stats(daily, traded["equity"], pd.Timedelta(self.spec.execution.exec_timeframe)),
            "worst_day_close": float(fstate[S_WORST_DAY_CLOSE]),
            "worst_day_intrabar": float(fstate[S_WORST_DAY_INTRABAR]),
            "min_equity_close": float(fstate[S_MIN_EQ_CLOSE]),
            "min_equity_intrabar": float(fstate[S_MIN_EQ_INTRABAR]),
            "mean_gross_exposure": float(traded["gross_exposure"].mean()),
            "rebalances": int(istate[I_REBALANCES]),
            "breaker_triggers": int(istate[I_BREAKERS]),
            "n_days": int(len(daily)),
        }
        if self.spec.prop is not None:
            start = self.spec.trade_start or rec.index[0]
            fail_ts = pd.Timestamp(int(istate[I_FAIL_TS]), tz="UTC") if istate[I_STATUS] == 2 else None
            pass_ts = pd.Timestamp(int(istate[I_PASS_TS]), tz="UTC") if istate[I_PASS_TS] != 0 else None
            out["prop"] = {
                "rules": self.spec.prop.name,
                "status": STATUS[int(istate[I_STATUS])],
                "fail_reason": FAIL_REASON[int(istate[I_FAIL_REASON])],
                "fail_ts": None if fail_ts is None else fail_ts.isoformat(),
                "pass_ts": None if pass_ts is None else pass_ts.isoformat(),
                "days_to_pass": None if pass_ts is None else (pass_ts - start) / pd.Timedelta(days=1),
                "barrier_marking": self.spec.prop.barrier_marking,
            }
        return out


def return_stats(daily: pd.Series, bar_equity: pd.Series, bar: pd.Timedelta) -> Dict[str, float]:
    """Return-based metrics from vectorbt's returns accessor (365-day year; crypto trades daily)."""
    rets = daily.pct_change().dropna()
    if len(rets) < 2:
        return {k: float("nan") for k in ("annual_return", "annual_vol", "sharpe", "sortino", "calmar",
                                          "max_drawdown_daily", "max_drawdown_bar")}
    acc = rets.vbt.returns(freq="1D", year_freq="365 days")
    bar_rets = bar_equity.pct_change().dropna().vbt.returns(freq=bar, year_freq="365 days")
    return {
        "annual_return": float(acc.annualized()),
        "annual_vol": float(acc.annualized_volatility()),
        "sharpe": float(acc.sharpe_ratio()),
        "sortino": float(acc.sortino_ratio()),
        "calmar": float(acc.calmar_ratio()),
        "max_drawdown_daily": float(-acc.max_drawdown()),
        "max_drawdown_bar": float(-bar_rets.max_drawdown()),
    }


def daily_equity(equity: pd.Series, reset_hour: int = 0) -> pd.Series:
    """Equity sampled at each daily boundary (bar closes at `reset_hour`:00 UTC)."""
    at_boundary = equity[(equity.index.hour == reset_hour) & (equity.index.minute == 0)]
    if len(at_boundary) == 0:
        return equity.resample("1D").last().dropna()
    return at_boundary


__all__ = ["AccountView", "ExecutionPolicy", "Order", "daily_equity", "day_keys", "policy_step", "return_stats"]
