#!/usr/bin/env python3
"""
Purged & Combinatorial Cross-Validation Engine (CPCV)
=====================================================
Implements Marcos López de Prado (2018) institutional cross-validation:
1. Purged K-Fold Cross-Validation: Purges overlapping labels around test splits.
2. Embargoed Cross-Validation: Enforces post-test embargo gap to prevent autoregressive leakage.
3. Combinatorial Purged Cross-Validation (CPCV): Generates C(N, k) combinations yielding
   an empirical distribution of out-of-sample backtest paths.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any, Dict, Iterator, List, Tuple
import numpy as np
import pandas as pd

from vectorflow.utils.stats import annualized_sharpe

DEFAULT_CPCV_GROUPS: int = 6
DEFAULT_CPCV_TEST_GROUPS: int = 2
DEFAULT_EMBARGO_PCT: float = 0.01  # 1% post-test embargo
DEFAULT_PURGE_BARS: int = 2


class PurgedKFold:
    """
    Time-series K-Fold cross-validator with temporal purging and embargoing.
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_bars: int = DEFAULT_PURGE_BARS,
        embargo_pct: float = DEFAULT_EMBARGO_PCT,
    ) -> None:
        if n_splits < 2:
            raise ValueError(f"n_splits must be at least 2, got {n_splits}")
        self.n_splits = n_splits
        self.purge_bars = max(int(purge_bars), 0)
        self.embargo_pct = max(float(embargo_pct), 0.0)

    def split(self, n_samples: int) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate train and test indices with strict purging and embargoing.
        """
        if n_samples < self.n_splits * 2:
            raise ValueError(f"n_samples ({n_samples}) too small for {self.n_splits} splits.")

        indices = np.arange(n_samples)
        fold_bounds = np.linspace(0, n_samples, self.n_splits + 1, dtype=int)
        embargo_bars = int(n_samples * self.embargo_pct)

        for i in range(self.n_splits):
            test_start = fold_bounds[i]
            test_end = fold_bounds[i + 1]

            test_indices = indices[test_start:test_end]

            # Purge before test start: drop bars within purge_bars before test_start
            purge_start = max(0, test_start - self.purge_bars)
            # Embargo after test end: drop bars within embargo_bars after test_end
            embargo_end = min(n_samples, test_end + embargo_bars)

            # Train indices: all indices excluding [purge_start, embargo_end)
            train_mask = np.ones(n_samples, dtype=bool)
            train_mask[purge_start:embargo_end] = False
            train_indices = indices[train_mask]

            yield train_indices, test_indices


def generate_cpcv_folds(
    n_samples: int,
    n_groups: int = DEFAULT_CPCV_GROUPS,
    k_test_groups: int = DEFAULT_CPCV_TEST_GROUPS,
    purge_bars: int = DEFAULT_PURGE_BARS,
    embargo_pct: float = DEFAULT_EMBARGO_PCT,
) -> List[Dict[str, Any]]:
    """
    Generate Combinatorial Purged Cross-Validation (CPCV) splits.
    Total combinations: C(n_groups, k_test_groups).
    """
    if k_test_groups >= n_groups:
        raise ValueError(f"k_test_groups ({k_test_groups}) must be strictly less than n_groups ({n_groups}).")

    indices = np.arange(n_samples)
    group_bounds = np.linspace(0, n_samples, n_groups + 1, dtype=int)
    embargo_bars = int(n_samples * embargo_pct)

    # Precompute group indices
    groups: List[np.ndarray] = [indices[group_bounds[g]:group_bounds[g + 1]] for g in range(n_groups)]

    folds: List[Dict[str, Any]] = []
    combo_list = list(combinations(range(n_groups), k_test_groups))

    for combo_idx, test_group_indices in enumerate(combo_list):
        # Concatenate test group indices
        test_parts = [groups[g] for g in test_group_indices]
        test_indices = np.concatenate(test_parts)

        # Create train mask
        train_mask = np.ones(n_samples, dtype=bool)

        for g in test_group_indices:
            t_start = group_bounds[g]
            t_end = group_bounds[g + 1]

            purge_start = max(0, t_start - purge_bars)
            embargo_end = min(n_samples, t_end + embargo_bars)
            train_mask[purge_start:embargo_end] = False

        train_indices = indices[train_mask]

        folds.append({
            "combination_index": combo_idx,
            "test_groups": list(test_group_indices),
            "train_indices": train_indices,
            "test_indices": test_indices,
            "train_size": len(train_indices),
            "test_size": len(test_indices),
        })

    return folds


def run_cpcv_evaluation(
    returns: pd.Series,
    n_groups: int = DEFAULT_CPCV_GROUPS,
    k_test_groups: int = DEFAULT_CPCV_TEST_GROUPS,
    purge_bars: int = DEFAULT_PURGE_BARS,
    embargo_pct: float = DEFAULT_EMBARGO_PCT,
) -> Dict[str, Any]:
    """
    Evaluate return distribution across Combinatorial Purged Cross-Validation paths.
    
    Generates C(N, k) out-of-sample segments and aggregates the distribution
    of OOS performance metrics.
    """
    clean_returns = returns.dropna().to_numpy(dtype=np.float64)
    n_samples = len(clean_returns)

    folds = generate_cpcv_folds(
        n_samples=n_samples,
        n_groups=n_groups,
        k_test_groups=k_test_groups,
        purge_bars=purge_bars,
        embargo_pct=embargo_pct,
    )

    oos_sharpes: List[float] = []
    oos_returns_list: List[float] = []
    oos_maxdds: List[float] = []

    for fold in folds:
        test_idx = fold["test_indices"]
        test_ret = clean_returns[test_idx]

        if len(test_ret) < 5:
            continue

        fold_sharpe = annualized_sharpe(test_ret, ddof=0)

        cum_equity = np.cumprod(1.0 + test_ret)
        cum_peak = np.maximum.accumulate(cum_equity)
        drawdowns = (cum_equity - cum_peak) / cum_peak
        max_dd = float(abs(np.min(drawdowns)))

        total_ret = float(cum_equity[-1] - 1.0)

        oos_sharpes.append(fold_sharpe)
        oos_returns_list.append(total_ret)
        oos_maxdds.append(max_dd)

    sharpe_arr = np.array(oos_sharpes)
    dd_arr = np.array(oos_maxdds)

    return {
        "n_groups": n_groups,
        "k_test_groups": k_test_groups,
        "total_combinations": len(folds),
        "purge_bars": purge_bars,
        "embargo_pct": embargo_pct,
        "oos_sharpe_distribution": {
            "min": float(np.min(sharpe_arr)),
            "percentile_10": float(np.percentile(sharpe_arr, 10.0)),
            "median": float(np.median(sharpe_arr)),
            "mean": float(np.mean(sharpe_arr)),
            "percentile_90": float(np.percentile(sharpe_arr, 90.0)),
            "max": float(np.max(sharpe_arr)),
        },
        "oos_max_drawdown_distribution": {
            "median": float(np.median(dd_arr)),
            "var_95": float(np.percentile(dd_arr, 95.0)),
            "worst": float(np.max(dd_arr)),
        },
        "positive_sharpe_ratio": float(np.mean(sharpe_arr > 0.0)),
    }
