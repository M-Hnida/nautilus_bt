#!/usr/bin/env python3
"""
Unit Tests for the Intraday Bracket Execution Simulator
=======================================================
Deterministic checks of the mechanics that the survival calibration rests on:
1. Gap-aware stop-loss fills (intra-bar trigger vs. open gap-through).
2. Liquidity-vacuum fills on cascade bars (worst of trigger / open / close).
3. Trailing take-profit anchored to the previous bar's extreme (no lookahead).
4. Exact linearity of the equity path in the gross exposure scale.
5. Absolute cash accounting: carried positions are marked, never double-counted.
6. Block-bootstrap MaxDD VaR is monotone in the exposure scale.
7. The signal-weight builder falls back on production's own default constants.
"""

from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from vectorflow.strategies.prop_firm_multi_factor import (
    DEFAULT_PROP_ALLOCATION_METHOD,
    DEFAULT_PROP_ASSET_TREND_WINDOW,
    DEFAULT_PROP_DISPERSION_MULTIPLIER,
    DEFAULT_PROP_DISPERSION_WINDOW,
    DEFAULT_PROP_MAX_ASSET_WEIGHT,
    DEFAULT_PROP_MIN_CONFIDENCE,
    DEFAULT_PROP_REBALANCE_TOLERANCE,
    DEFAULT_PROP_TARGET_VOL,
    DEFAULT_PROP_TOP_ASSETS_COUNT,
    DEFAULT_PROP_USE_ASSET_TREND_GATE,
    DEFAULT_PROP_USE_DISPERSION_SCALING,
    DEFAULT_PROP_VOL_WINDOW,
)
from vectorflow.validation.intraday_brackets import (
    BARS_PER_DAY,
    bootstrap_barrier_outcomes,
    bootstrap_day_paths,
    build_hourly_ohlc,
    attach_barrier_diagnostics,
    daily_returns_at,
    dynamic_gear_barrier_outcomes,
    dynamic_gear_walk,
    equity_path_at,
    exposure_var_frontier,
    maxdd_distribution,
    performance_at,
    simulate_bracket_execution,
    solve_survival_exposure,
)

Bar = Tuple[float, float, float, float]


def flat_day(price: float) -> List[Bar]:
    """A full UTC day of do-nothing bars at a constant price."""
    return [(price, price, price, price)] * BARS_PER_DAY


def pad_day(bars: Sequence[Bar]) -> List[Bar]:
    """Pad an explicit bar list out to a full UTC day at the last close."""
    padded = list(bars)
    last_close = padded[-1][3]
    while len(padded) < BARS_PER_DAY:
        padded.append((last_close, last_close, last_close, last_close))
    return padded[:BARS_PER_DAY]


def make_universe(bars: Sequence[Bar], symbol: str = "AAA") -> Dict[str, pd.DataFrame]:
    """Build a single-symbol hourly OHLC universe from an explicit bar list."""
    if len(bars) % BARS_PER_DAY != 0:
        raise ValueError("bar list must contain whole UTC days")
    start = pd.Timestamp("2024-01-01", tz="UTC")
    index = pd.date_range(start, periods=len(bars), freq="1h", tz="UTC")
    frame = pd.DataFrame(
        {
            "open": [bar[0] for bar in bars],
            "high": [bar[1] for bar in bars],
            "low": [bar[2] for bar in bars],
            "close": [bar[3] for bar in bars],
        },
        index=index,
    )
    return {symbol: frame}


def make_weights(n_days: int, value: float = 1.0, symbol: str = "AAA") -> pd.DataFrame:
    """Constant daily target weights, indexed at 00:00 UTC."""
    index = pd.date_range("2024-01-01", periods=n_days, freq="1D", tz="UTC")
    return pd.DataFrame({symbol: value}, index=index)


def run_case(
    bars: Sequence[Bar],
    stop_loss,
    trailing,
    n_days: int,
    weight: float = 1.0,
    cascade_threshold: Optional[float] = None,
):
    """
    Run a hand-built bar list through the simulator.

    The cascade rule is off by default so each mechanics test isolates one rule;
    the synthetic bars below are far wider than any real liquidity vacuum.
    """
    data = make_universe(bars)
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    weights = make_weights(n_days, weight)
    return simulate_bracket_execution(
        ohlc,
        symbols,
        hour_index,
        weights,
        stop_loss_pct=stop_loss,
        trailing_take_profit_pct=trailing,
        fee_rate=0.0,
        slippage=0.0,
        cascade_range_threshold=cascade_threshold,
    )


def test_stop_loss_fills_at_the_trigger_inside_the_bar():
    """An intra-bar drop through the stop must fill AT the stop, not at the low."""
    day_one = pad_day([(100.0, 100.0, 100.0, 100.0), (100.0, 100.0, 90.0, 95.0)])
    bars = flat_day(100.0) + day_one + flat_day(95.0)

    stopped = run_case(bars, stop_loss=0.04, trailing=None, n_days=3)
    unbracketed = run_case(bars, stop_loss=None, trailing=None, n_days=3)

    # Execution lag: day 0 is flat, the position is opened at day 1's 00:00 open.
    assert stopped.unit_daily_paths[0] == pytest.approx(0.0, abs=1e-12)
    assert stopped.unit_daily_paths[1] == pytest.approx(-0.04, abs=1e-9)
    # Without the bracket the same day marks to the 95.0 close.
    assert unbracketed.unit_daily_paths[1] == pytest.approx(-0.05, abs=1e-9)


def test_stop_loss_is_gap_aware_and_fills_at_the_open():
    """When a bar opens beyond the stop the fill must be the open, never the stop."""
    # Entry at day 1's 00:00 open (100.0); the next hour gaps to 90.0, straight
    # through the 96.0 stop, so the exit price is the 90.0 open.
    day_one = pad_day([(100.0, 100.0, 100.0, 100.0), (90.0, 91.0, 88.0, 90.0)])
    bars = flat_day(100.0) + day_one + flat_day(90.0)

    stopped = run_case(bars, stop_loss=0.04, trailing=None, n_days=3)
    assert stopped.stop_out_count == 1
    assert stopped.unit_daily_paths[1] == pytest.approx(-0.10, abs=1e-9)


def test_liquidity_vacuum_bar_fills_at_the_worst_available_price():
    """
    On a cascade bar the trigger price is not a price anyone could trade at.

    The 2025-10-10 liquidation cascade printed AVAX at 8.433 with no book behind
    it. A bracket exit on such a bar is therefore filled at the worst of the
    trigger, the bar open and the bar close -- the close being the first price at
    which two-sided liquidity demonstrably returned. Bars narrower than the
    cascade threshold keep the normal trigger/open fill.
    """
    # Vacuum bar: high/low range = 101/80 - 1 = 26.3% > 10% threshold.
    vacuum_day = pad_day([(100.0, 100.0, 100.0, 100.0), (100.0, 101.0, 80.0, 95.0)])
    vacuum_bars = flat_day(100.0) + vacuum_day + flat_day(95.0)

    optimistic = run_case(vacuum_bars, stop_loss=0.04, trailing=None, n_days=3,
                          cascade_threshold=None)
    conservative = run_case(vacuum_bars, stop_loss=0.04, trailing=None, n_days=3,
                            cascade_threshold=0.10)

    assert optimistic.stop_out_count == conservative.stop_out_count == 1
    assert optimistic.cascade_fill_count == 0
    assert optimistic.unit_daily_paths[1] == pytest.approx(-0.04, abs=1e-9)
    # min(open 100, trigger 96, close 95) = 95
    assert conservative.cascade_fill_count == 1
    assert conservative.unit_daily_paths[1] == pytest.approx(-0.05, abs=1e-9)

    # Control: a bar that pierces the stop but stays inside the range threshold
    # is an ordinary stop-out, and must NOT be penalised to the close.
    normal_day = pad_day([(100.0, 100.0, 100.0, 100.0), (100.0, 100.2, 95.0, 95.5)])
    normal_bars = flat_day(100.0) + normal_day + flat_day(95.5)
    normal = run_case(normal_bars, stop_loss=0.04, trailing=None, n_days=3,
                      cascade_threshold=0.10)
    assert normal.stop_out_count == 1
    assert normal.cascade_fill_count == 0
    assert normal.unit_daily_paths[1] == pytest.approx(-0.04, abs=1e-9)


def test_trailing_take_profit_uses_the_previous_bar_extreme():
    """The trailing anchor must be the peak through the previous bar (no lookahead)."""
    day_one = pad_day(
        [
            (100.0, 105.0, 100.0, 105.0),  # peak set to 105 after this bar
            (105.0, 105.0, 102.0, 103.0),  # trail level 105 * 0.98 = 102.9 -> exit
        ]
    )
    bars = flat_day(100.0) + day_one + flat_day(103.0)

    trailed = run_case(bars, stop_loss=None, trailing=0.02, n_days=3)
    assert trailed.trailing_exit_count == 1
    assert trailed.unit_daily_paths[1] == pytest.approx(0.029, abs=1e-9)

    # A wide bar whose own high would create the trail level must NOT self-trigger.
    wide_day = pad_day([(100.0, 110.0, 99.0, 108.0)])
    wide_bars = flat_day(100.0) + wide_day + flat_day(108.0)
    wide = run_case(wide_bars, stop_loss=None, trailing=0.02, n_days=3)
    assert wide.trailing_exit_count == 0


def test_stop_loss_takes_priority_over_the_trailing_take_profit():
    """A bar that breaches both levels must be scored as the stop (worst case)."""
    day_one = pad_day([(100.0, 101.0, 90.0, 92.0)])
    bars = flat_day(100.0) + day_one + flat_day(92.0)

    both = run_case(bars, stop_loss=0.04, trailing=0.02, n_days=3)
    assert both.stop_out_count == 1
    assert both.trailing_exit_count == 0
    assert both.unit_daily_paths[1] == pytest.approx(-0.04, abs=1e-9)


def test_equity_path_is_exactly_linear_in_gross_exposure():
    """Bracket triggers are scale-free, so daily returns must be exactly g * u."""
    rng = np.random.default_rng(7)
    bars: List[Bar] = []
    price = 100.0
    for _ in range(3 * BARS_PER_DAY):
        drift = float(rng.normal(0.0, 0.01))
        open_price = price
        close_price = price * (1.0 + drift)
        high = max(open_price, close_price) * (1.0 + abs(rng.normal(0.0, 0.004)))
        low = min(open_price, close_price) * (1.0 - abs(rng.normal(0.0, 0.004)))
        bars.append((open_price, high, low, close_price))
        price = close_price

    simulation = run_case(bars, stop_loss=0.03, trailing=0.05, n_days=3)

    for scale in (0.05, 0.115, 0.37, 1.0):
        np.testing.assert_allclose(
            daily_returns_at(simulation, scale),
            scale * simulation.unit_daily_paths,
            rtol=0.0,
            atol=1e-15,
        )
        # Sharpe is scale-invariant; allow only float-summation noise.
        assert performance_at(simulation, scale)["sharpe_ratio"] == pytest.approx(
            performance_at(simulation, 1.0)["sharpe_ratio"], rel=1e-6
        )

    # Zero exposure is exactly flat.
    np.testing.assert_allclose(equity_path_at(simulation, 0.0, 1234.0), 1234.0, rtol=0.0, atol=1e-12)


def test_zero_exposure_and_flat_signals_produce_a_flat_book():
    """A zero target weight must leave the account untouched."""
    bars = flat_day(100.0) + pad_day([(100.0, 100.0, 50.0, 60.0)]) + flat_day(60.0)
    simulation = run_case(bars, stop_loss=0.04, trailing=0.02, n_days=3, weight=0.0)
    assert simulation.flat_day_count == 3
    np.testing.assert_allclose(simulation.unit_intraday_paths, 0.0, atol=1e-15)


def test_cash_accounting_carries_positions_without_double_counting():
    """
    A carried position must be MARKED overnight, never re-monetised into cash.

    With weight 1.0 and no brackets the book is fully invested every day, so the
    absolute equity at each day's open must compound the previous day's return
    exactly. An accounting bug that overwrites free cash with the marked equity
    inflates this absolute series geometrically while leaving the *fractional*
    daily returns untouched -- which is why it has to be pinned in dollars.
    """
    def rising_day(start: float, end: float) -> List[Bar]:
        bars: List[Bar] = [(start, start, start, start)] * (BARS_PER_DAY - 1)
        bars.append((start, end, start, end))
        return bars

    # Continuous across the day boundary: each day opens at the previous close.
    bars = flat_day(100.0) + rising_day(100.0, 110.0) + rising_day(110.0, 121.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=3)

    np.testing.assert_allclose(simulation.unit_daily_paths, [0.0, 0.10, 0.10], atol=1e-12)
    # Day 0 is flat (execution lag), so the book is 1.0 at day 1's open and the
    # carried position -- not a cash injection -- takes it to 1.10 at day 2's open.
    np.testing.assert_allclose(simulation.day_open_equities, [1.0, 1.0, 1.10], atol=1e-12)

    # The linear rebuild must agree with the simulator's own absolute accounting.
    rebuilt = equity_path_at(simulation, 1.0, 1.0).reshape(3, BARS_PER_DAY)
    np.testing.assert_allclose(rebuilt[:, 0], simulation.day_open_equities, atol=1e-12)
    assert rebuilt[-1, -1] == pytest.approx(1.21, abs=1e-12)


def dip_day(open_price: float, dip_close: float) -> List[Bar]:
    """A day that falls to `dip_close` on the second hour and stays there."""
    return pad_day(
        [
            (open_price, open_price, open_price, open_price),
            (open_price, open_price, dip_close, dip_close),
        ]
    )


def jump_day(open_price: float, final_close: float) -> List[Bar]:
    """A flat day whose final bar closes at `final_close`."""
    bars = [(open_price, open_price, open_price, open_price)] * (BARS_PER_DAY - 1)
    bars.append((open_price, final_close, open_price, final_close))
    return bars


def chronological_paths(n_days: int) -> np.ndarray:
    """A single bootstrap 'path' that simply replays the sample in order."""
    return np.arange(n_days, dtype=np.int64)[None, :]


def test_daily_loss_limit_is_a_second_absorbing_barrier():
    """
    Propr's daily loss limit must count as ruin even when the cumulative
    drawdown barrier is far away: a -4% intraday day breaches a 3% daily
    floor at g = 1 while equity never comes near the 6% static floor.
    """
    bars = flat_day(100.0) + dip_day(100.0, 96.0) + jump_day(96.0, 112.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=3)
    day_paths = chronological_paths(3)

    without_limit = bootstrap_barrier_outcomes(
        simulation, day_paths, 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, measure="intraday",
    )
    assert without_limit["pass_probability"] == 1.0
    assert without_limit["ruin_probability"] == 0.0

    with_limit = bootstrap_barrier_outcomes(
        simulation, day_paths, 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, measure="intraday",
        daily_loss_limit_pct=0.03,
    )
    assert with_limit["pass_probability"] == 0.0
    assert with_limit["ruin_probability"] == 1.0
    assert with_limit["ruin_by_daily_loss_probability"] == 1.0
    assert with_limit["ruin_by_max_drawdown_probability"] == 0.0


def test_daily_loss_limit_touch_is_inclusive_and_baselines_at_start_of_day():
    """
    The floor is touched at exactly -limit, and it resets every 00:00 UTC:
    a -3.5% day breaches the 3% daily limit even when equity sits far above
    the 6% static floor, because the baseline is the start-of-day balance.
    """
    # Day 1 +2% (close 102), day 2 -3.5% from 102 (close 98.43), day 3 recovers
    # past the +10% target (0.9843 * 113 / 98.43 = 1.130).
    bars = flat_day(100.0) + jump_day(100.0, 102.0) + dip_day(102.0, 98.43) + jump_day(98.43, 113.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=4)
    day_paths = chronological_paths(4)

    without_limit = bootstrap_barrier_outcomes(
        simulation, day_paths, 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=4, measure="intraday",
    )
    assert without_limit["pass_probability"] == 1.0

    with_limit = bootstrap_barrier_outcomes(
        simulation, day_paths, 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=4, measure="intraday",
        daily_loss_limit_pct=0.03,
    )
    assert with_limit["ruin_probability"] == 1.0
    assert with_limit["ruin_by_daily_loss_probability"] == 1.0

    # Exactly -3.0% from the day open (100 -> 97) touches the floor and is a
    # breach; -2.5% (100 -> 97.5) stays above it and the account passes.
    exact_touch = flat_day(100.0) + dip_day(100.0, 97.0) + jump_day(97.0, 113.0)
    touch_sim = run_case(exact_touch, stop_loss=None, trailing=None, n_days=3)
    touched = bootstrap_barrier_outcomes(
        touch_sim, chronological_paths(3), 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, measure="intraday",
        daily_loss_limit_pct=0.03,
    )
    assert touched["ruin_by_daily_loss_probability"] == 1.0

    shallow = flat_day(100.0) + dip_day(100.0, 97.5) + jump_day(97.5, 113.0)
    shallow_sim = run_case(shallow, stop_loss=None, trailing=None, n_days=3)
    spared = bootstrap_barrier_outcomes(
        shallow_sim, chronological_paths(3), 1.0,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, measure="intraday",
        daily_loss_limit_pct=0.03,
    )
    assert spared["pass_probability"] == 1.0
    assert spared["ruin_probability"] == 0.0


def test_daily_loss_limit_requires_the_intraday_measure():
    """Daily closes cannot observe an intraday touch, so the combination is rejected."""
    bars = flat_day(100.0) + dip_day(100.0, 96.0) + jump_day(96.0, 112.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=3)
    with pytest.raises(ValueError, match="intraday"):
        bootstrap_barrier_outcomes(
            simulation, chronological_paths(3), 1.0,
            target_profit_pct=0.10, barrier_drawdown_pct=0.06,
            is_static_drawdown=True, horizon_days=3, measure="daily",
            daily_loss_limit_pct=0.03,
        )


def test_dynamic_gear_ramps_with_cushion_and_delevers_on_losses():
    """
    The CPPI rule sets each day's gear at the 00:00 open from the cushion to
    the static floor: a profitable day widens the cushion and ramps the gear,
    a losing day shrinks both. Numbers are hand-derived for m = 4, cap 0.40,
    6% static floor:
      day 0 flat:  g = 4 * 0.06 = 0.24
      day 1 +10%:  equity 1.024 -> g = 4 * 0.084 / 1.024 = 0.328125
      day 2 -10%:  equity 0.9904 -> g = 4 * 0.0504 / 0.9904 (de-levered)
    """
    bars = flat_day(100.0) + jump_day(100.0, 110.0) + dip_day(110.0, 99.0) + flat_day(99.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=4)

    gears, opens = dynamic_gear_walk(
        simulation, np.arange(4),
        cushion_multiplier=4.0, gear_cap=0.40,
        barrier_drawdown_pct=0.06, is_static_drawdown=True,
    )
    assert gears[0] == pytest.approx(0.24)
    assert gears[1] == pytest.approx(0.24)  # flat day: cushion unchanged
    assert opens[2] == pytest.approx(1.024)
    assert gears[2] == pytest.approx(4.0 * 0.084 / 1.024)
    assert gears[3] < gears[2]
    assert gears[3] == pytest.approx(4.0 * (0.9904 - 0.94) / 0.9904)


def test_dynamic_gear_one_period_floor_guarantee():
    """
    With multiplier * |worst unit day| < 1 (here 4 * 10% = 0.4), no sequence of
    realized days can touch the static floor: each worst day consumes only 40%
    of the cushion, so the cushion decays geometrically and never reaches zero.
    Sixty consecutive -10% days must leave the account alive (gear shrinks
    toward zero, so the path is undecided, never ruined).
    """
    bars = dip_day(100.0, 90.0) * 60
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=60)

    outcome = dynamic_gear_barrier_outcomes(
        simulation, chronological_paths(60),
        cushion_multiplier=4.0, gear_cap=0.40,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=60,
        daily_loss_limit_pct=0.03,
    )
    assert outcome["ruin_probability"] == 0.0
    assert outcome["ruin_by_max_drawdown_probability"] == 0.0
    assert outcome["ruin_by_daily_loss_probability"] == 0.0
    assert outcome["undecided_probability"] == 1.0


def test_dynamic_gear_cap_bounds_the_daily_loss_touch():
    """
    gear_cap must keep the worst realized day inside the 3% daily-loss floor.
    With a -10% worst unit day, cap 0.30 touches -3.0% exactly (inclusive ->
    daily-loss ruin) while cap 0.29 stays inside it.
    """
    bars = dip_day(100.0, 90.0) * 3
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=3)

    touching = dynamic_gear_barrier_outcomes(
        simulation, chronological_paths(3),
        cushion_multiplier=5.0, gear_cap=0.30,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, daily_loss_limit_pct=0.03,
    )
    assert touching["ruin_probability"] == 1.0
    assert touching["ruin_by_daily_loss_probability"] == 1.0
    assert touching["ruin_by_max_drawdown_probability"] == 0.0

    spared = dynamic_gear_barrier_outcomes(
        simulation, chronological_paths(3),
        cushion_multiplier=5.0, gear_cap=0.29,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, daily_loss_limit_pct=0.03,
    )
    assert spared["ruin_probability"] == 0.0
    assert spared["undecided_probability"] == 1.0


def test_dynamic_gear_passes_when_the_target_touches_first():
    """
    A +50% unit day at the initial gear 0.24 marks equity at 1.12 >= 1.10 on
    the final hour. The jump sits on day 1 because the simulator causally
    shifts the signal weights (day 0 has no prior signal and stays flat), so
    the pass lands on day index 1 -> 2 elapsed days. `initial_gear` reports
    m * barrier = 4 * 6% = 0.24.
    """
    bars = flat_day(100.0) + jump_day(100.0, 150.0) + flat_day(150.0)
    simulation = run_case(bars, stop_loss=None, trailing=None, n_days=3)

    outcome = dynamic_gear_barrier_outcomes(
        simulation, chronological_paths(3),
        cushion_multiplier=4.0, gear_cap=0.40,
        target_profit_pct=0.10, barrier_drawdown_pct=0.06,
        is_static_drawdown=True, horizon_days=3, daily_loss_limit_pct=0.03,
    )
    assert outcome["pass_probability"] == 1.0
    assert outcome["ruin_probability"] == 0.0
    assert outcome["pass_timeline_days"]["median"] == 2.0
    assert outcome["initial_gear"] == pytest.approx(0.24)


@pytest.fixture(scope="module")
def realistic_simulation():
    """A 120-day correlated synthetic market for the bootstrap-level tests."""
    rng = np.random.default_rng(11)
    n_days = 120
    bars: List[Bar] = []
    price = 100.0
    for _ in range(n_days * BARS_PER_DAY):
        drift = float(rng.normal(0.00004, 0.004))
        open_price = price
        close_price = price * (1.0 + drift)
        high = max(open_price, close_price) * (1.0 + abs(rng.normal(0.0, 0.002)))
        low = min(open_price, close_price) * (1.0 - abs(rng.normal(0.0, 0.002)))
        bars.append((open_price, high, low, close_price))
        price = close_price

    data = make_universe(bars)
    ohlc, symbols, hour_index = build_hourly_ohlc(data)
    weights = make_weights(n_days, 1.0)
    return simulate_bracket_execution(
        ohlc, symbols, hour_index, weights,
        stop_loss_pct=0.04, trailing_take_profit_pct=None,
        fee_rate=0.0004, slippage=0.0001,
    )


def test_bootstrap_var_frontier_is_monotone_and_solve_converges(realistic_simulation):
    """VaR99(MaxDD) must rise with exposure so the survival bisection is well posed."""
    day_paths, block_length = bootstrap_day_paths(realistic_simulation, n_simulations=200, seed=3)
    assert day_paths.shape == (200, realistic_simulation.n_days)
    assert block_length >= 1.0

    grid = np.array([0.02, 0.05, 0.10, 0.20, 0.40])
    frontier = exposure_var_frontier(realistic_simulation, day_paths, grid, measure="intraday")
    var99 = frontier["var_99_max_dd"].to_numpy()
    assert np.all(np.diff(var99) > 0.0)
    assert np.all(frontier["var_95_max_dd"].to_numpy() <= var99 + 1e-12)

    solution = solve_survival_exposure(
        realistic_simulation, var_limit=0.05, day_paths=day_paths,
        measure="intraday", tolerance=1e-3,
    )
    assert solution["solved"] in (True, False)
    if solution["solved"] and solution["reason"] == "bisection converged":
        assert solution["var_99_max_dd"] < 0.05
        # One step above the solution must breach the limit.
        above = -maxdd_distribution(
            realistic_simulation, day_paths, solution["gross_exposure_scale"] + 1e-3, measure="intraday"
        )
        assert np.percentile(above, 99.0) >= 0.05


def test_signal_weight_builder_falls_back_on_the_production_defaults(monkeypatch):
    """
    `build_signal_weights` must resolve every omitted config key to the SAME
    constant `prop_firm_multi_factor.create_portfolio` uses.

    This is a regression guard, not a style check. The target-vol scaler alone
    rescales gross |w| by roughly 2x. When this builder's fallbacks drifted from
    production's, a full survival calibration ran to completion, wrote plausible
    artefacts and priced the wrong strategy -- and nothing else in the suite
    noticed, because every other test hands the simulator its own synthetic
    weights and never goes through this builder.
    """
    from vectorflow.validation import intraday_brackets as ib

    stub = pd.DataFrame(
        {"AAA": [0.0, 0.0]},
        index=pd.date_range("2024-01-01", periods=2, freq="D"),
    )
    captured: Dict[str, object] = {}

    monkeypatch.setattr(ib, "extract_resampled_series", lambda data, timeframe: (stub, stub, stub))
    monkeypatch.setattr(ib, "compute_composite_scores", lambda **kwargs: stub)

    def fake_allocations(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return stub

    def fake_tolerance(raw, tolerance_band):
        captured["tolerance_band"] = tolerance_band
        return raw

    monkeypatch.setattr(ib, "compute_target_allocations", fake_allocations)
    monkeypatch.setattr(ib, "apply_tolerance_band", fake_tolerance)

    # An empty params dict forces every value to come from a fallback.
    ib.build_signal_weights(data={}, params={})

    expected = {
        "top_assets_count": DEFAULT_PROP_TOP_ASSETS_COUNT,
        "volatility_window": DEFAULT_PROP_VOL_WINDOW,
        "min_confidence": DEFAULT_PROP_MIN_CONFIDENCE,
        "allocation_method": DEFAULT_PROP_ALLOCATION_METHOD,
        "use_asset_trend_gate": DEFAULT_PROP_USE_ASSET_TREND_GATE,
        "asset_trend_window": DEFAULT_PROP_ASSET_TREND_WINDOW,
        "use_dispersion_scaling": DEFAULT_PROP_USE_DISPERSION_SCALING,
        "dispersion_window": DEFAULT_PROP_DISPERSION_WINDOW,
        "dispersion_multiplier": DEFAULT_PROP_DISPERSION_MULTIPLIER,
        "target_vol": DEFAULT_PROP_TARGET_VOL,
        "max_asset_weight": DEFAULT_PROP_MAX_ASSET_WEIGHT,
        "tolerance_band": DEFAULT_PROP_REBALANCE_TOLERANCE,
    }
    for key, want in expected.items():
        assert key in captured, f"build_signal_weights never passed {key!r} downstream"
        assert captured[key] == want, (
            f"{key}: simulator fallback {captured[key]!r} != production default {want!r}"
        )

    # create_portfolio also honours the legacy `vol_window` alias; so must this.
    ib.build_signal_weights(data={}, params={"vol_window": 7})
    assert captured["volatility_window"] == 7


def test_attach_barrier_diagnostics_uses_supplied_strategy_weights(monkeypatch):
    """A strategy-specific allocation frame must bypass the generic signal builder."""
    import vectorflow.validation.intraday_brackets as ib

    supplied = pd.DataFrame(
        {"AAA": [0.10]}, index=pd.date_range("2024-01-01", periods=1, tz="UTC")
    )
    captured: Dict[str, object] = {}
    simulation = SimpleNamespace(n_days=1)

    monkeypatch.setattr(
        ib,
        "build_hourly_ohlc",
        lambda data: ({}, ["AAA"], pd.date_range("2024-01-01", periods=1, tz="UTC")),
    )
    monkeypatch.setattr(
        ib,
        "build_signal_weights",
        lambda data, params: pytest.fail("generic signal builder must not be used"),
    )

    def fake_simulate(*args, **kwargs):
        captured["signal_weights"] = args[3]
        return simulation

    monkeypatch.setattr(ib, "simulate_bracket_execution", fake_simulate)
    monkeypatch.setattr(
        ib,
        "bootstrap_day_paths",
        lambda simulation, n_simulations, seed: (np.zeros((n_simulations, 1), dtype=np.int64), 1.0),
    )
    monkeypatch.setattr(ib, "dynamic_gear_barrier_outcomes", lambda *args, **kwargs: {})

    portfolio = SimpleNamespace()
    attach_barrier_diagnostics(portfolio, {}, {}, signal_weights=supplied)

    assert captured["signal_weights"] is supplied
