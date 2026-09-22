#!/usr/bin/env python3
"""
Signal Diagnostics & Economic Falsification Engine
==================================================
Institutional validation primitives evaluating:
1. Signal Monotonicity & Calibration: E[r | s] decile curves and saturation shapes.
2. Information Coefficient (IC) statistics: Rank IC, IC Information Ratio (IR), t-stat.
3. Placebo Tests: Falsification via Gaussian noise, time permutation, and asset shuffling.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats

# Validation Constants
DEFAULT_QUANTILE_BINS: int = 10
DEFAULT_FORWARD_HORIZONS: Tuple[int, ...] = (1, 3, 5, 10)
DEFAULT_PLACEBO_SIMULATIONS: int = 500
DEFAULT_RANDOM_SEED: int = 42
SIGNIFICANCE_ALPHA: float = 0.05


def _align_signal_and_returns(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    forward_bars: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Aligns continuous signals computed at bar t with forward returns from t to t+k.
    Enforces causal alignment: signal[t] predicts forward return (close[t+k] - close[t]) / close[t].
    """
    if not isinstance(signals, pd.DataFrame) or not isinstance(returns, pd.DataFrame):
        raise TypeError("Both signals and returns must be pandas DataFrames.")

    aligned_signals = signals.reindex(index=returns.index, columns=returns.columns)
    
    # Forward return from t to t + forward_bars
    forward_ret = returns.shift(-forward_bars)

    # Drop NaNs and mask out infinite values
    valid_mask = aligned_signals.notna() & forward_ret.notna() & np.isfinite(aligned_signals) & np.isfinite(forward_ret)
    
    sig_vals = aligned_signals.values[valid_mask.values].flatten()
    ret_vals = forward_ret.values[valid_mask.values].flatten()

    if len(sig_vals) < 30:
        raise ValueError(f"Insufficient aligned observations for signal diagnostics: {len(sig_vals)} < 30.")

    return sig_vals, ret_vals


def evaluate_signal_monotonicity(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    n_bins: int = DEFAULT_QUANTILE_BINS,
    forward_bars: int = 1,
) -> Dict[str, Any]:
    """
    Evaluate signal monotonicity and calibration curve E[r | s].

    Partitions continuous signal values into n_bins quantiles and evaluates whether
    expected forward returns monotonically increase with signal strength.
    """
    sig_arr, ret_arr = _align_signal_and_returns(signals, returns, forward_bars=forward_bars)

    # Compute Spearman Information Coefficient (IC)
    spearman_ic, p_value = stats.spearmanr(sig_arr, ret_arr)
    t_stat = float(spearman_ic * np.sqrt((len(sig_arr) - 2) / max(1.0 - spearman_ic ** 2, 1e-12)))

    # Bin signals into quantiles
    try:
        quantiles = pd.qcut(sig_arr, q=n_bins, labels=False, duplicates="drop")
    except ValueError:
        # Fallback to rank-based linear binning if duplicate quantiles exist
        ranks = pd.Series(sig_arr).rank(method="first")
        quantiles = pd.qcut(ranks, q=n_bins, labels=False)

    bin_df = pd.DataFrame({"signal": sig_arr, "return": ret_arr, "bin": quantiles})
    grouped = bin_df.groupby("bin")

    bin_metrics: List[Dict[str, float]] = []
    mean_returns: List[float] = []

    for bin_idx, group in grouped:
        mean_ret = float(group["return"].mean())
        mean_returns.append(mean_ret)
        bin_metrics.append({
            "bin": int(bin_idx),
            "count": int(len(group)),
            "min_signal": float(group["signal"].min()),
            "median_signal": float(group["signal"].median()),
            "max_signal": float(group["signal"].max()),
            "mean_forward_return": mean_ret,
            "win_rate": float((group["return"] > 0).mean()),
        })

    # Monotonicity test: count how many consecutive bin steps increase
    step_diffs = np.diff(mean_returns)
    strictly_monotonic_steps = int(np.sum(step_diffs > 0))
    total_steps = max(len(step_diffs), 1)
    monotonicity_score = float(strictly_monotonic_steps / total_steps)

    # Saturation detection: check if upper decile returns taper off (concave flattening)
    is_saturated = False
    if len(mean_returns) >= 4:
        top_half_slope = mean_returns[-1] - mean_returns[len(mean_returns) // 2]
        bottom_half_slope = mean_returns[len(mean_returns) // 2] - mean_returns[0]
        if top_half_slope < 0.5 * bottom_half_slope and top_half_slope >= 0:
            is_saturated = True

    is_valid_monotonic = bool(monotonicity_score >= 0.70 and spearman_ic > 0.0 and p_value <= SIGNIFICANCE_ALPHA)

    return {
        "forward_bars": forward_bars,
        "n_bins": len(bin_metrics),
        "spearman_ic": float(spearman_ic),
        "t_statistic": t_stat,
        "p_value": float(p_value),
        "monotonicity_score": monotonicity_score,
        "is_monotonic": is_valid_monotonic,
        "is_saturated": is_saturated,
        "bin_curve": bin_metrics,
    }


def run_placebo_test(
    signals: pd.DataFrame,
    returns: pd.DataFrame,
    method: str = "white_noise",
    n_simulations: int = DEFAULT_PLACEBO_SIMULATIONS,
    forward_bars: int = 1,
    seed: int = DEFAULT_RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Placebo Falsification Test.
    Replaces the predictive signal with a spurious surrogate:
    - 'white_noise': IID Gaussian noise with matching mean and std.
    - 'time_permute': Chronological permutation destroying time ordering.
    - 'asset_shuffle': Cross-sectional column permutation destroying asset specificity.

    A genuine alpha factor must stop working when replaced by placebo (p-value < 0.05).
    """
    sig_arr, ret_arr = _align_signal_and_returns(signals, returns, forward_bars=forward_bars)
    actual_ic, _ = stats.spearmanr(sig_arr, ret_arr)

    rng = np.random.default_rng(seed)
    placebo_ics: List[float] = []

    for _ in range(n_simulations):
        if method == "white_noise":
            placebo_signal = rng.normal(np.mean(sig_arr), np.std(sig_arr) + 1e-9, size=len(sig_arr))
        elif method == "time_permute":
            placebo_signal = rng.permutation(sig_arr)
        elif method == "asset_shuffle":
            # Permute columns in original frame then extract
            shuffled_cols = rng.permutation(signals.columns)
            shuffled_df = signals[shuffled_cols]
            shuffled_df.columns = signals.columns
            placebo_signal, _ = _align_signal_and_returns(shuffled_df, returns, forward_bars=forward_bars)
        else:
            raise ValueError(f"Unknown placebo method '{method}'. Use 'white_noise', 'time_permute', or 'asset_shuffle'.")

        sim_ic, _ = stats.spearmanr(placebo_signal, ret_arr)
        placebo_ics.append(float(sim_ic))

    placebo_arr = np.array(placebo_ics)
    empirical_p_value = float(np.mean(placebo_arr >= actual_ic))
    passed_falsification = bool(empirical_p_value < SIGNIFICANCE_ALPHA)

    return {
        "method": method,
        "actual_ic": float(actual_ic),
        "placebo_ic_median": float(np.median(placebo_arr)),
        "placebo_ic_95th": float(np.percentile(placebo_arr, 95.0)),
        "empirical_p_value": empirical_p_value,
        "passed_placebo_falsification": passed_falsification,
        "n_simulations": n_simulations,
    }
