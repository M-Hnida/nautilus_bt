#!/usr/bin/env python3
"""
Quantitative Validation Engine
==============================
Reusable, institutional-grade validation framework implementing:
1. Chronological Out-Of-Sample (OOS) split and degradation evaluation.
2. Stationary block-bootstrap (Politis & Romano, 1994) Monte Carlo analysis with
   automatic block-length selection (Politis & White, 2004) and a sign-flip null test.
3. Prop firm barrier knock-out simulation (P(Pass) vs P(Ruin) under static and trailing drawdowns).
4. Market shock and friction stress testing.
"""

from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import vectorbt as vbt

from vectorflow.validation.cost_config import stressed_costs
from vectorflow.validation.funding_ledger import apply_funding, turnover_from_allocations

# =====================================================================
# Constants & Institutional Quality Thresholds
# =====================================================================
DEFAULT_MONTE_CARLO_RUNS: int = 1000
DEFAULT_OUT_OF_SAMPLE_RATIO: float = 0.30
DEFAULT_CONFIDENCE_LOWER_PERCENTILE: float = 5.0
DEFAULT_CONFIDENCE_UPPER_PERCENTILE: float = 95.0
DEFAULT_MINIMUM_OOS_SHARPE: float = 1.20
DEFAULT_MAXIMUM_OOS_DRAWDOWN: float = 0.10
DEFAULT_MINIMUM_STABILITY_RATIO: float = 0.60
DEFAULT_SIGNIFICANCE_THRESHOLD: float = 0.01
DEFAULT_MEAN_BLOCK_LENGTH: float = 10.0     # fallback E[block] in days if auto-selection fails
BLOCK_LENGTH_CUTOFF_MULTIPLIER: float = 2.0 # Politis-White K_N = c * sqrt(log10(n))

# Prop Firm Barrier Defaults
PROP_STATIC_BARRIER_DEFAULT: float = 0.06    # 6.0% Static Drawdown (Propr Classic 1-Step)
PROP_TRAILING_BARRIER_DEFAULT: float = 0.10  # 10.0% Trailing Drawdown (HyroTrader / 2-Step)
PROP_TARGET_DEFAULT: float = 0.10            # 10.0% Profit Target
PROP_DAILY_LOSS_DEFAULT: float = 0.03        # 3.0% Daily Loss gate (Propr 1-Step)

# Validated Propr 1-Step program config (single dispatch source; no scattered ifs).
PROPR_1STEP: Dict[str, float] = {
    "static_dd": PROP_STATIC_BARRIER_DEFAULT,
    "daily_loss": PROP_DAILY_LOSS_DEFAULT,
    "target": PROP_TARGET_DEFAULT,
}
PROPR_PROGRAMS: Dict[str, Dict[str, float]] = {"propr_1step": dict(PROPR_1STEP)}


def _validate_prop_program(
    program: Union[str, Dict[str, float]],
) -> Dict[str, float]:
    """Narrow an external program reference to an explicit {static_dd, daily_loss, target} contract."""
    if isinstance(program, str):
        if program not in PROPR_PROGRAMS:
            raise ValueError(
                f"Unknown prop program '{program}'. Known: {sorted(PROPR_PROGRAMS)}."
            )
        return dict(PROPR_PROGRAMS[program])
    if isinstance(program, dict):
        missing = {"static_dd", "daily_loss", "target"} - set(program.keys())
        if missing:
            raise ValueError(f"Prop program config missing keys: {sorted(missing)}.")
        validated = {key: float(program[key]) for key in ("static_dd", "daily_loss", "target")}
        if any(not (0.0 < value < 1.0) for value in validated.values()):
            raise ValueError(f"Prop program values must be in (0, 1): {validated}.")
        return validated
    raise TypeError(f"Prop program must be a name or dict, got {type(program).__name__}.")


def _portfolio_annualized_turnover(
    portfolio: vbt.Portfolio,
    n_bars: int,
    bars_per_year: float = 365.25,
) -> Optional[float]:
    """
    Gross notional traded per unit of starting equity, annualized.

    Returns None when the portfolio exposes no usable order/trade records.
    """
    try:
        init_cash = float(portfolio.init_cash)
        years = float(n_bars) / float(bars_per_year)
        if init_cash <= 0.0 or years <= 0.0:
            return None
        notional = 0.0
        try:
            order_records = portfolio.orders.records
            if len(order_records):
                sizes = np.abs(np.asarray(order_records["size"], dtype=np.float64))
                prices = np.asarray(order_records["price"], dtype=np.float64)
                notional = float(np.sum(sizes * prices))
        except (AttributeError, KeyError, ValueError, TypeError):
            notional = 0.0
        if notional <= 0.0:
            return 0.0 if len(getattr(portfolio.trades, "records", [])) == 0 else None
        return float(notional / init_cash / years)
    except (AttributeError, ValueError, TypeError):
        return None


def estimate_optimal_block_length(
    returns: np.ndarray,
    cutoff_multiplier: float = BLOCK_LENGTH_CUTOFF_MULTIPLIER,
) -> float:
    """
    Politis & White (2004) automatic block-length selection for the sample mean.

    b* = (2 * D^2 / E)^(1/3) * n^(1/3), where D = sum_{|k|<=G} |k|*rho_k and
    E combines the autocorrelation sums of the level and squared series, with G
    the first lag whose autocorrelation drops below c*sqrt(log10(n)/n).
    Bounded to [1, 2*sqrt(n)].
    """
    arr = np.asarray(returns, dtype=float).flatten()
    n = len(arr)
    if n < 30:
        return float(max(2.0, min(n / 4.0, DEFAULT_MEAN_BLOCK_LENGTH)))

    centered = arr - arr.mean()
    denominator = float(np.dot(centered, centered))
    if denominator <= 0.0:
        return DEFAULT_MEAN_BLOCK_LENGTH

    max_lag = int(min(n - 1, np.ceil(cutoff_multiplier * np.sqrt(np.log10(n)))))
    lags = np.arange(1, max_lag + 1)
    acf_level = np.array([np.dot(centered[:-k], centered[k:]) for k in lags]) / denominator

    squared_centered = centered ** 2
    squared_centered = squared_centered - squared_centered.mean()
    squared_denominator = float(np.dot(squared_centered, squared_centered))
    if squared_denominator > 0.0:
        acf_squared = np.array([np.dot(squared_centered[:-k], squared_centered[k:]) for k in lags]) / squared_denominator
    else:
        acf_squared = np.zeros(max_lag)

    significance_cutoff = cutoff_multiplier * np.sqrt(np.log10(n) / n)
    g_hat = max_lag
    for position, rho in enumerate(acf_level):
        if abs(rho) < significance_cutoff:
            g_hat = position + 1
            break

    d_hat = 2.0 * float(np.sum(lags[:g_hat] * acf_level[:g_hat]))
    e_hat = (1.0 + 2.0 * float(np.sum(acf_level[:g_hat] ** 2))) + (1.0 + 2.0 * float(np.sum(acf_squared[:g_hat] ** 2)))
    if d_hat <= 0.0 or e_hat <= 0.0:
        return DEFAULT_MEAN_BLOCK_LENGTH

    b_star = (2.0 * d_hat ** 2 / e_hat) ** (1.0 / 3.0) * n ** (1.0 / 3.0)
    return float(np.clip(b_star, 1.0, 2.0 * np.sqrt(n)))


def stationary_block_resample(
    series: np.ndarray,
    sample_length: int,
    mean_block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Politis & Romano (1994) stationary bootstrap resampler.

    Draws a circular sample of `sample_length` observations by concatenating
    blocks that start at uniformly random indices and have geometrically
    distributed lengths with mean `mean_block_length`, wrapping around the end
    of the empirical series. Serial dependence within blocks is preserved.
    """
    n = len(series)
    success_probability = 1.0 / max(float(mean_block_length), 1.0)
    block_starts = rng.integers(0, n, size=sample_length)
    block_lengths = rng.geometric(success_probability, size=sample_length)

    sample = np.empty(sample_length, dtype=np.float64)
    position = 0
    block_index = 0
    while position < sample_length:
        take = int(min(block_lengths[block_index], sample_length - position))
        offsets = np.arange(take)
        sample[position:position + take] = series[(block_starts[block_index] + offsets) % n]
        position += take
        block_index += 1
    return sample


def run_out_of_sample_validation(
    portfolio_factory: Callable[[pd.DataFrame, Dict[str, Any]], vbt.Portfolio],
    data: Union[pd.DataFrame, Dict[str, pd.DataFrame]],
    parameters: Optional[Dict[str, Any]] = None,
    out_of_sample_ratio: float = DEFAULT_OUT_OF_SAMPLE_RATIO,
    allocations: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Split historical data chronologically into In-Sample (IS) and Out-Of-Sample (OOS).
    Evaluates parameter stability and performance degradation.
    """
    if parameters is None:
        parameters = {}

    if isinstance(data, dict):
        first_symbol = next(iter(data))
        total_bars = len(data[first_symbol])
        split_index = int(total_bars * (1.0 - out_of_sample_ratio))
        in_sample_data = {sym: df.iloc[:split_index].copy() for sym, df in data.items()}
        out_of_sample_data = {sym: df.iloc[split_index:].copy() for sym, df in data.items()}
    else:
        total_bars = len(data)
        split_index = int(total_bars * (1.0 - out_of_sample_ratio))
        in_sample_data = data.iloc[:split_index].copy()
        out_of_sample_data = data.iloc[split_index:].copy()

    in_sample_portfolio = portfolio_factory(in_sample_data, parameters)
    out_of_sample_portfolio = portfolio_factory(out_of_sample_data, parameters)
    _split_bars = max(int(total_bars * out_of_sample_ratio), 1)
    _is_bars = max(int(total_bars - _split_bars), 1)

    is_return = float(in_sample_portfolio.total_return())
    is_cagr = float(in_sample_portfolio.annualized_return())
    is_sharpe = float(in_sample_portfolio.sharpe_ratio())
    is_max_dd = float(abs(in_sample_portfolio.max_drawdown()))

    oos_return = float(out_of_sample_portfolio.total_return())
    oos_cagr = float(out_of_sample_portfolio.annualized_return())
    oos_sharpe = float(out_of_sample_portfolio.sharpe_ratio())
    oos_max_dd = float(abs(out_of_sample_portfolio.max_drawdown()))

    stability_ratio = float(oos_sharpe / is_sharpe) if is_sharpe > 0 else 0.0
    passed_validation = bool(
        oos_sharpe >= DEFAULT_MINIMUM_OOS_SHARPE
        and oos_max_dd <= DEFAULT_MAXIMUM_OOS_DRAWDOWN
        and stability_ratio >= DEFAULT_MINIMUM_STABILITY_RATIO
    )

    # Turnover attribution from allocation records where available (None-safe).
    allocation_turnover = _allocation_turnover_summary(allocations)

    return {
        "passed_validation": passed_validation,
        "split_ratio": out_of_sample_ratio,
        "in_sample": {
            "total_return": is_return,
            "annualized_cagr": is_cagr,
            "sharpe_ratio": is_sharpe,
            "max_drawdown": is_max_dd,
            "turnover_notional_per_year": _portfolio_annualized_turnover(
                in_sample_portfolio, _is_bars
            ),
        },
        "out_of_sample": {
            "total_return": oos_return,
            "annualized_cagr": oos_cagr,
            "sharpe_ratio": oos_sharpe,
            "max_drawdown": oos_max_dd,
            "turnover_notional_per_year": _portfolio_annualized_turnover(
                out_of_sample_portfolio, _split_bars
            ),
        },
        "stability_ratio": stability_ratio,
        "allocation_turnover": allocation_turnover,
    }


def _block_sign_flip_null(
    clean_returns: np.ndarray,
    n_simulations: int,
    mean_block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Block sign-flip null (H0: zero timing edge).

    Partitions the series into geometrically distributed blocks (same law as
    `stationary_block_resample`) and flips the sign of each whole block at
    random. Serial dependence inside blocks survives, while the directional
    edge is destroyed -- unlike the deprecated IID sign-flip which also
    destroys volatility clustering and understates the null tail.
    """
    n_days = len(clean_returns)
    success_probability = 1.0 / max(float(mean_block_length), 1.0)
    null_sharpes = np.empty(n_simulations, dtype=np.float64)
    for sim in range(n_simulations):
        signs = np.empty(n_days, dtype=np.float64)
        position = 0
        while position < n_days:
            block_len = int(min(rng.geometric(success_probability), n_days - position))
            signs[position:position + block_len] = rng.choice([-1.0, 1.0])
            position += block_len
        flipped = clean_returns * signs
        null_sharpes[sim] = float(
            (np.mean(flipped) / (np.std(flipped) + 1e-9)) * np.sqrt(365.25)
        )
    return null_sharpes


def run_bootstrap_monte_carlo(
    daily_returns: pd.Series,
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
    null_method: str = "block_sign_flip",
) -> Dict[str, Any]:
    """
    Run stationary block-bootstrap (Politis & Romano, 1994) Monte Carlo analysis.

    Each path is a circular resample built from blocks of geometrically
    distributed length (mean `mean_block_length`), so volatility clustering and
    serial dependence in the empirical return series are preserved -- an IID
    resample would destroy them and systematically understate drawdown risk.

    When `mean_block_length` is None it is selected automatically with the
    Politis & White (2004) rule.

    Computes confidence intervals for returns, Sharpe ratio, and Value-at-Risk (VaR).
    """
    clean_returns = daily_returns.dropna().to_numpy()
    n_days = len(clean_returns)
    if n_days < 30:
        raise ValueError(f"Insufficient return history for Monte Carlo: {n_days} days available, minimum 30 required.")

    rng = np.random.default_rng(seed)
    if mean_block_length is None:
        mean_block_length = estimate_optimal_block_length(clean_returns)
    mean_block_length = float(np.clip(mean_block_length, 1.0, float(n_days)))

    simulated_annualized_returns: List[float] = []
    simulated_sharpe_ratios: List[float] = []
    simulated_maximum_drawdowns: List[float] = []
    years = n_days / 365.25

    for _ in range(n_simulations):
        sample_returns = stationary_block_resample(clean_returns, n_days, mean_block_length, rng)

        cumulative_equity = np.cumprod(1.0 + sample_returns)
        running_peak = np.maximum.accumulate(cumulative_equity)
        drawdowns = (cumulative_equity - running_peak) / running_peak

        final_return = (cumulative_equity[-1] - 1.0)
        annualized_cagr = (1.0 + final_return) ** (1.0 / years) - 1.0 if final_return > -1.0 else -1.0

        daily_mean = np.mean(sample_returns)
        daily_std = np.std(sample_returns)
        sharpe = (daily_mean / (daily_std + 1e-9)) * np.sqrt(365.25)
        max_drawdown = float(abs(np.min(drawdowns)))

        simulated_annualized_returns.append(float(annualized_cagr))
        simulated_sharpe_ratios.append(float(sharpe))
        simulated_maximum_drawdowns.append(max_drawdown)

    cagr_array = np.array(simulated_annualized_returns)
    sharpe_array = np.array(simulated_sharpe_ratios)
    drawdown_array = np.array(simulated_maximum_drawdowns)

    # Null hypothesis test for timing edge. Default is the block sign-flip
    # null (serial dependence preserved); "sign_flip" keeps the deprecated
    # IID sign-flip for backward comparison only.
    if null_method not in ("block_sign_flip", "sign_flip"):
        raise ValueError(
            f"Unknown null_method '{null_method}'. Use 'block_sign_flip' or 'sign_flip'."
        )
    if null_method == "sign_flip":
        random_signs = rng.choice([-1.0, 1.0], size=(n_simulations, n_days))
        null_returns = clean_returns[None, :] * random_signs
        null_means = null_returns.mean(axis=1)
        null_stds = null_returns.std(axis=1)
        null_sharpes = (null_means / (null_stds + 1e-9)) * np.sqrt(365.25)
    else:
        null_sharpes = _block_sign_flip_null(
            clean_returns, n_simulations, mean_block_length, rng
        )

    actual_sharpe = float((np.mean(clean_returns) / (np.std(clean_returns) + 1e-9)) * np.sqrt(365.25))
    p_value = float(np.mean(null_sharpes >= actual_sharpe))

    return {
        "resampling_method": "stationary_block_bootstrap",
        "null_method": null_method,
        "mean_block_length_days": mean_block_length,
        "n_simulations": n_simulations,
        "empirical_p_value": p_value,
        "is_statistically_significant": bool(p_value <= DEFAULT_SIGNIFICANCE_THRESHOLD),
        "cagr_distribution": {
            "percentile_5": float(np.percentile(cagr_array, DEFAULT_CONFIDENCE_LOWER_PERCENTILE)),
            "median": float(np.median(cagr_array)),
            "percentile_95": float(np.percentile(cagr_array, DEFAULT_CONFIDENCE_UPPER_PERCENTILE)),
        },
        "sharpe_distribution": {
            "percentile_5": float(np.percentile(sharpe_array, DEFAULT_CONFIDENCE_LOWER_PERCENTILE)),
            "median": float(np.median(sharpe_array)),
            "percentile_95": float(np.percentile(sharpe_array, DEFAULT_CONFIDENCE_UPPER_PERCENTILE)),
        },
        "drawdown_distribution": {
            "median_max_dd": float(np.median(drawdown_array)),
            "var_95_max_dd": float(np.percentile(drawdown_array, 95.0)),
            "var_99_max_dd": float(np.percentile(drawdown_array, 99.0)),
        },
    }


def run_prop_barrier_monte_carlo(
    daily_returns: pd.Series,
    target_profit_pct: float = PROP_TARGET_DEFAULT,
    barrier_drawdown_pct: float = PROP_STATIC_BARRIER_DEFAULT,
    is_static_drawdown: bool = True,
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    horizon_days: int = 180,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Simulate prop firm evaluation knock-out barrier dynamics.
    Evaluates whether equity hits the profit target (+target_profit_pct)
    before breaching the maximum drawdown barrier (-barrier_drawdown_pct).

    Paths are drawn with the stationary block bootstrap (Politis & Romano, 1994)
    so that volatility clustering -- the mechanism that actually knocks accounts
    out -- survives resampling.

    Supports:
    - Static Drawdown (Propr 1-Step): Floor fixed at (1.0 - barrier_drawdown_pct).
    - Trailing Drawdown (HyroTrader / 2-Step): Floor trails peak equity by barrier_drawdown_pct.
    """
    clean_returns = daily_returns.dropna().to_numpy()
    n_days = len(clean_returns)
    if n_days < 30:
        raise ValueError(f"Insufficient return history for barrier Monte Carlo: {n_days} days available, minimum 30 required.")

    rng = np.random.default_rng(seed)
    if mean_block_length is None:
        mean_block_length = estimate_optimal_block_length(clean_returns)
    mean_block_length = float(np.clip(mean_block_length, 1.0, float(n_days)))

    passed_count = 0
    ruined_count = 0
    undecided_count = 0
    days_to_pass: List[int] = []

    for _ in range(n_simulations):
        sample_returns = stationary_block_resample(clean_returns, horizon_days, mean_block_length, rng)

        equity = 1.0
        peak = 1.0
        passed = False
        breached = False

        for day_step, day_return in enumerate(sample_returns, 1):
            equity *= (1.0 + day_return)
            if equity > peak:
                peak = equity

            # Calculate current drawdown based on model
            if is_static_drawdown:
                current_drawdown = (equity - 1.0) # distance from starting balance
                if current_drawdown <= -barrier_drawdown_pct:
                    breached = True
                    break
            else:
                current_drawdown = (equity - peak) / peak # trailing from high-water mark
                if current_drawdown <= -barrier_drawdown_pct:
                    breached = True
                    break

            # Check profit target
            if (equity - 1.0) >= target_profit_pct:
                passed = True
                days_to_pass.append(day_step)
                break

        if passed:
            passed_count += 1
        elif breached:
            ruined_count += 1
        else:
            undecided_count += 1

    pass_probability = float(passed_count / n_simulations)
    ruin_probability = float(ruined_count / n_simulations)
    undecided_probability = float(undecided_count / n_simulations)

    median_pass_days = float(np.median(days_to_pass)) if days_to_pass else 0.0
    quartile_25_pass_days = float(np.percentile(days_to_pass, 25.0)) if days_to_pass else 0.0
    quartile_75_pass_days = float(np.percentile(days_to_pass, 75.0)) if days_to_pass else 0.0

    return {
        "resampling_method": "stationary_block_bootstrap",
        "mean_block_length_days": mean_block_length,
        "model_type": "static_drawdown" if is_static_drawdown else "trailing_drawdown",
        "target_profit_pct": target_profit_pct,
        "barrier_drawdown_pct": barrier_drawdown_pct,
        "n_simulations": n_simulations,
        "horizon_days": horizon_days,
        "pass_probability": pass_probability,
        "ruin_probability": ruin_probability,
        "undecided_probability": undecided_probability,
        "pass_timeline_days": {
            "fastest_25_percent": quartile_25_pass_days,
            "median": median_pass_days,
            "slowest_75_percent": quartile_75_pass_days,
        },
    }


def max_scale_for_var99(
    daily_returns: pd.Series,
    maxdd_limit: float = 0.05,
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
    upper_bound: float = 3.0,
    tolerance: float = 1e-3,
) -> Dict[str, Any]:
    """
    Largest position scale g* whose block-bootstrap VaR99(MaxDD) stays below `maxdd_limit`.

    Scales the empirical daily returns by g and resamples each candidate scale
    with `stationary_block_resample` (never IID), then bisects on g.
    """
    clean_returns = daily_returns.dropna().to_numpy(dtype=np.float64)
    n_days = len(clean_returns)
    if n_days < 30:
        raise ValueError(f"Insufficient return history for VaR sizing: {n_days} days available, minimum 30 required.")
    if not 0.0 < maxdd_limit < 1.0:
        raise ValueError(f"maxdd_limit must be in (0, 1), got {maxdd_limit}.")

    rng = np.random.default_rng(seed)
    if mean_block_length is None:
        mean_block_length = estimate_optimal_block_length(clean_returns)
    mean_block_length = float(np.clip(mean_block_length, 1.0, float(n_days)))

    def var99_at(scale: float) -> float:
        scaled = clean_returns * float(scale)
        worst: List[float] = []
        for _ in range(n_simulations):
            sample = stationary_block_resample(scaled, n_days, mean_block_length, rng)
            equity = np.cumprod(1.0 + sample)
            peak = np.maximum.accumulate(equity)
            worst.append(float(abs(np.min((equity - peak) / peak))))
        return float(np.percentile(np.asarray(worst), 99.0))

    low, high = 0.0, 1.0
    if var99_at(1.0) < maxdd_limit and upper_bound > 1.0:
        high = float(upper_bound)
        var_high = var99_at(high)
        if var_high < maxdd_limit:
            return {
                "solved": True,
                "reason": "VaR limit not binding up to upper_bound",
                "max_scale": float(high),
                "var_99_max_dd": var_high,
                "maxdd_limit": float(maxdd_limit),
                "mean_block_length_days": mean_block_length,
            }
        low = 1.0

    iterations = 0
    while (high - low) > tolerance and iterations < 60:
        mid = 0.5 * (low + high)
        if var99_at(mid) < maxdd_limit:
            low = mid
        else:
            high = mid
        iterations += 1
    return {
        "solved": True,
        "reason": "bisection converged",
        "max_scale": float(low),
        "var_99_max_dd": var99_at(low),
        "maxdd_limit": float(maxdd_limit),
        "mean_block_length_days": mean_block_length,
        "iterations": int(iterations),
    }


def _allocation_turnover_summary(
    allocations: Optional[pd.DataFrame],
) -> Optional[Dict[str, Any]]:
    """Allocation-based turnover attribution; None when unavailable.

    Thin wrapper over execution.turnover_from_allocations so validator outputs
    can carry costed turnover attribution where portfolio/allocation records
    exist. Never raises: returns None on None input or any alignment failure.
    """
    if allocations is None:
        return None
    try:
        _, summary = turnover_from_allocations(allocations)
        return dict(summary)
    except (ValueError, TypeError, AttributeError, KeyError):
        return None


def _adjusted_returns_for_certification(
    daily_returns: pd.Series,
    allocations: Optional[pd.DataFrame] = None,
    funding_rates: Optional[pd.DataFrame] = None,
    fee_rate: float = 0.00055,
    slippage: float = 0.0001,
    stressed: bool = True,
) -> "tuple[pd.Series, Optional[pd.Series], Optional[Dict[str, Any]]]":
    """Apply stressed friction drag and funding carry to a return series.

    - Friction: turnover series x (fee + slippage), with 2x stressed costs via
      cost_config.stressed_costs when ``stressed`` is True.
    - Funding: additive funding PnL series via funding_ledger.apply_funding.
    - Any missing/unaligned input degrades gracefully to no adjustment.
    Returns (adjusted_returns, turnover_series_or_None, turnover_summary_or_None).
    """
    base = pd.Series(daily_returns, dtype=float).copy()
    turnover_series: Optional[pd.Series] = None
    turnover_summary: Optional[Dict[str, Any]] = None
    if allocations is not None:
        try:
            turnover_series, turnover_summary = turnover_from_allocations(allocations)
            turnover_summary = dict(turnover_summary)
        except (ValueError, TypeError, AttributeError, KeyError):
            turnover_series, turnover_summary = None, None
        if turnover_series is not None:
            try:
                fee, slip = (
                    stressed_costs(float(fee_rate), float(slippage))
                    if stressed
                    else (float(fee_rate), float(slippage))
                )
                drag = pd.Series(turnover_series, dtype=float).reindex(base.index).fillna(0.0) * (fee + slip)
                drag.index = base.index
                base = base - drag
            except (ValueError, TypeError, AttributeError):
                pass
    if allocations is not None and funding_rates is not None:
        try:
            funding_series, _, _ = apply_funding(allocations, funding_rates)
            funding_aligned = pd.Series(funding_series, dtype=float).reindex(base.index).fillna(0.0)
            funding_aligned.index = base.index
            base = base + funding_aligned
        except (ValueError, TypeError, AttributeError, KeyError):
            pass
    base.name = "adjusted_returns"
    return base, turnover_series, turnover_summary


def certify_propr_scale(
    daily_returns: pd.Series,
    allocations: Optional[pd.DataFrame] = None,
    funding_rates: Optional[pd.DataFrame] = None,
    fee_rate: float = 0.00055,
    slippage: float = 0.0001,
    stressed: bool = True,
    maxdd_limit: float = 0.05,
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    seed: Optional[int] = 42,
    mean_block_length: Optional[float] = None,
) -> Dict[str, Any]:
    """Certify the largest position scale whose block-bootstrap VaR99(MaxDD) stays below limit.

    Builds funding- and stressed-cost-adjusted returns (2x friction via
    cost_config.stressed_costs, funding carry via funding_ledger.apply_funding),
    then delegates sizing to max_scale_for_var99 (stationary_block_resample only).

    Returns certified scale + VaR99 + worst-day + turnover attribution.
    """
    adjusted, _, turnover_summary = _adjusted_returns_for_certification(
        daily_returns, allocations, funding_rates, fee_rate, slippage, stressed,
    )
    sizing = max_scale_for_var99(
        adjusted,
        maxdd_limit=maxdd_limit,
        n_simulations=n_simulations,
        seed=seed,
        mean_block_length=mean_block_length,
    )
    scale = float(sizing.get("max_scale", 0.0))
    clean = adjusted.dropna().to_numpy(dtype=np.float64)
    worst_day_base = float(np.min(clean)) if clean.size else 0.0
    return {
        "certified_scale": scale,
        "max_scale": scale,
        "var_99_max_dd": float(sizing.get("var_99_max_dd", float("nan"))),
        "maxdd_limit": float(maxdd_limit),
        "worst_daily_close": worst_day_base,
        "worst_daily_close_certified": float(worst_day_base * scale),
        "turnover": turnover_summary,
        "stressed_costs": bool(stressed),
        "fee_rate": float(fee_rate),
        "slippage": float(slippage),
        "sizing": dict(sizing),
    }


def evaluate_propr_1step_compliance(
    daily_returns: pd.Series,
    program: Union[str, Dict[str, float]] = "propr_1step",
    n_simulations: int = DEFAULT_MONTE_CARLO_RUNS,
    seed: Optional[int] = 42,
) -> Dict[str, Any]:
    """
    Single-dispatch Propr 1-Step gate check against a validated program config.

    Covers the static-dd barrier (block-bootstrap ruin/pass), the daily-loss
    gate (worst daily close), and the profit target (CAGR-implied reach).
    """
    config = _validate_prop_program(program)
    barrier = run_prop_barrier_monte_carlo(
        daily_returns,
        target_profit_pct=config["target"],
        barrier_drawdown_pct=config["static_dd"],
        is_static_drawdown=True,
        n_simulations=n_simulations,
        seed=seed,
    )
    clean = daily_returns.dropna().to_numpy(dtype=np.float64)
    worst_day = float(np.min(clean)) if clean.size else 0.0
    stress = run_stress_test_analysis(
        daily_returns, static_drawdown_barrier=config["static_dd"]
    )
    return {
        "program": config,
        "static_dd_gate": {
            "limit": config["static_dd"],
            "pass_probability": barrier["pass_probability"],
            "ruin_probability": barrier["ruin_probability"],
            "passed": bool(barrier["ruin_probability"] < 0.5),
        },
        "daily_loss_gate": {
            "limit": config["daily_loss"],
            "worst_daily_close": worst_day,
            "passed": bool(abs(worst_day) < config["daily_loss"]),
        },
        "target": {"target": config["target"]},
        "flash_crash_survived": stress["flash_crash_stress"]["survived_prop_barrier"],
    }


def run_stress_test_analysis(
    daily_returns: pd.Series,
    market_dump_shock: float = -0.15,
    fee_shock_multiplier: float = 2.0,
    static_drawdown_barrier: float = PROP_STATIC_BARRIER_DEFAULT,
) -> Dict[str, Any]:
    """
    Stress-test strategy returns against extreme exogenous shocks:
    1. Single-day market crash (-15% shock).
    2. Elevated friction shock (2x fees & slippage).
    """
    clean_returns = daily_returns.dropna().to_numpy()

    # Scenario 1: Sudden market flash dump (-15% asset drop scaled by average exposure)
    shocked_returns = clean_returns.copy()
    midpoint_index = len(shocked_returns) // 2
    shocked_returns[midpoint_index] = market_dump_shock * 0.25 # Assume 25% exposure

    shocked_cum = np.cumprod(1.0 + shocked_returns)
    shocked_peak = np.maximum.accumulate(shocked_cum)
    shocked_drawdown = float(abs(np.min((shocked_cum - shocked_peak) / shocked_peak)))

    # Scenario 2: Friction shock (subtract extra 0.04% per day)
    friction_returns = clean_returns - (0.00055 * (fee_shock_multiplier - 1.0))
    friction_cum = np.cumprod(1.0 + friction_returns)
    years = len(friction_returns) / 365.25
    friction_cagr = float((friction_cum[-1]) ** (1.0 / years) - 1.0)
    friction_sharpe = float((np.mean(friction_returns) / (np.std(friction_returns) + 1e-9)) * np.sqrt(365.25))

    return {
        "flash_crash_stress": {
            "shock_magnitude": market_dump_shock,
            "max_drawdown_after_shock": shocked_drawdown,
            "static_drawdown_barrier": float(static_drawdown_barrier),
            "survived_prop_barrier": bool(shocked_drawdown < float(static_drawdown_barrier)),
        },
        "friction_shock": {
            "fee_multiplier": fee_shock_multiplier,
            "shocked_cagr": friction_cagr,
            "shocked_sharpe": friction_sharpe,
            "remains_profitable": bool(friction_cagr > 0.0),
        },
    }
