#!/usr/bin/env python3
"""
Multiple Testing & Overfitting Statistical Corrections
======================================================
Implements rigorous corrections for selection bias and data mining:
1. Deflated Sharpe Ratio (DSR) (Bailey & López de Prado 2014):
   Adjusts Sharpe ratio for non-normality (skewness, kurtosis) and number of trials N.
2. Probability of Backtest Overfitting (PBO) (Bailey et al. 2016):
   Measures probability that in-sample selected strategy underperforms OOS median.
"""

from __future__ import annotations

from typing import Any, Dict, List, Union
import numpy as np
import pandas as pd
from scipy import stats

EULER_MASCHERONI: float = 0.57721566490153286

# PBO above this level -> the IS champion underperforms the OOS median in the majority
# of splits. Single source of truth for the flag returned by the PBO estimator.
DEFAULT_PBO_THRESHOLD: float = 0.50


def compute_expected_max_sharpe(
    n_trials: int,
    var_sharpe: float = 1.0,
) -> float:
    """
    Computes expected maximum Sharpe ratio under the null hypothesis of zero true edge
    among N independent trials (Bailey & López de Prado, 2014).
    """
    if n_trials <= 1:
        return 0.0

    z_one = float(stats.norm.ppf(1.0 - 1.0 / n_trials))
    z_two = float(stats.norm.ppf(1.0 - 1.0 / (n_trials * np.e)))

    expected_z = (1.0 - EULER_MASCHERONI) * z_one + EULER_MASCHERONI * z_two
    return float(np.sqrt(var_sharpe) * expected_z)


def compute_deflated_sharpe_ratio(
    daily_returns: Union[pd.Series, np.ndarray],
    n_trials: int = 1,
    benchmark_sharpe: float = 0.0,
    annualization_factor: float = 365.25,
) -> Dict[str, Any]:
    """
    Computes the Deflated Sharpe Ratio (DSR) for a strategy return series.

    Accounts for:
    1. Sample length T.
    2. Non-normality of returns (skewness and kurtosis).
    3. Selection bias / multiple testing penalty across N trials.

    Returns:
        DSR probability in [0, 1]. A DSR >= 0.95 indicates genuine statistical edge (p <= 0.05).
    """
    if isinstance(daily_returns, pd.Series):
        r = daily_returns.dropna().to_numpy(dtype=np.float64)
    else:
        r = np.asarray(daily_returns, dtype=np.float64)
        r = r[np.isfinite(r)]

    n_samples = len(r)
    if n_samples < 30:
        raise ValueError(f"Insufficient history for Deflated Sharpe: {n_samples} samples < 30.")

    mean_r = float(np.mean(r))
    std_r = float(np.std(r, ddof=1)) + 1e-9

    daily_sharpe = mean_r / std_r
    annualized_sharpe = daily_sharpe * np.sqrt(annualization_factor)

    # Higher moments
    skewness = float(stats.skew(r))
    # Pearson kurtosis (normal = 3.0)
    kurtosis = float(stats.kurtosis(r, fisher=False))

    # Variance of Sharpe ratio estimate under non-normality
    # Var(SR) = (1 - skew * SR + (kurt - 1)/4 * SR^2) / (T - 1)
    variance_term = (1.0 - skewness * daily_sharpe + ((kurtosis - 1.0) / 4.0) * (daily_sharpe ** 2))
    se_daily_sharpe = np.sqrt(max(variance_term, 1e-12) / max(n_samples - 1, 1))
    se_annualized_sharpe = se_daily_sharpe * np.sqrt(annualization_factor)

    # Expected maximum Sharpe under N trials
    expected_max_sr = compute_expected_max_sharpe(n_trials=n_trials, var_sharpe=se_annualized_sharpe ** 2)
    hurdle_sharpe = max(benchmark_sharpe, expected_max_sr)

    # Test statistic z
    z_stat = (annualized_sharpe - hurdle_sharpe) / max(se_annualized_sharpe, 1e-9)
    dsr_p_value = float(stats.norm.cdf(z_stat))

    return {
        "annualized_sharpe": annualized_sharpe,
        "n_samples": n_samples,
        "n_trials": n_trials,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "standard_error": se_annualized_sharpe,
        "expected_max_null_sharpe": expected_max_sr,
        "hurdle_sharpe": hurdle_sharpe,
        "deflated_sharpe_ratio": dsr_p_value,
        "is_statistically_significant": bool(dsr_p_value >= 0.95),
    }


def compute_probability_of_backtest_overfitting(
    in_sample_matrix: np.ndarray,
    out_of_sample_matrix: np.ndarray,
) -> Dict[str, Any]:
    """
    Computes Probability of Backtest Overfitting (PBO) (Bailey et al. 2016).

    Args:
        in_sample_matrix: Shape (n_splits, n_strategies). In-sample performance metrics.
        out_of_sample_matrix: Shape (n_splits, n_strategies). Out-of-sample performance metrics.

    Returns:
        PBO probability in [0, 1]. PBO > DEFAULT_PBO_THRESHOLD (0.50) signifies severe
        overfitting (Bailey et al. 2016): the in-sample champion fails to beat the
        out-of-sample median in the majority of splits.
    """
    if in_sample_matrix.shape != out_of_sample_matrix.shape:
        raise ValueError("in_sample_matrix and out_of_sample_matrix must have matching shapes.")

    n_splits, n_strategies = in_sample_matrix.shape
    if n_strategies < 2:
        raise ValueError(f"PBO requires at least 2 strategy candidates, got {n_strategies}.")

    relative_ranks: List[float] = []

    for s in range(n_splits):
        is_row = in_sample_matrix[s]
        oos_row = out_of_sample_matrix[s]

        # In-sample champion index
        best_is_idx = int(np.argmax(is_row))

        # Rank of the IS champion in the OOS test
        # Rank normalized to (0, 1] where 1.0 is the top performer and 0.0 is the worst
        oos_ranks = stats.rankdata(oos_row) / float(n_strategies)
        champion_oos_rank = float(oos_ranks[best_is_idx])

        relative_ranks.append(champion_oos_rank)

    ranks_arr = np.array(relative_ranks)
    # PBO is fraction of splits where champion ranks below median (rank <= 0.50)
    pbo = float(np.mean(ranks_arr <= 0.50))

    return {
        "probability_of_backtest_overfitting": pbo,
        "median_oos_rank": float(np.median(ranks_arr)),
        "n_splits": n_splits,
        "n_strategies": n_strategies,
        "pbo_threshold": DEFAULT_PBO_THRESHOLD,
        "is_overfitted": bool(pbo > DEFAULT_PBO_THRESHOLD),
    }
