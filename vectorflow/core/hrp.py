#!/usr/bin/env python3
"""
Hierarchical Risk Parity (HRP) Portfolio Allocation Engine
==========================================================
Implements Marcos López de Prado's (2016) machine-learning graph clustering
portfolio construction algorithm ("Building Diversified Portfolios that Outperform
Out of Sample", Journal of Portfolio Management).

Key Algorithmic Steps:
1. Tree Clustering: Computes Euclidean correlation distance matrix:
   D_{i,j} = sqrt(0.5 * (1 - rho_{i,j})) and builds linkage dendrogram.
2. Quasi-Diagonalization: Reorders the covariance matrix so that collinear
   assets are placed adjacently along the diagonal.
3. Recursive Bisection: Iteratively bisects sorted clusters, allocating risk
   inversely proportional to sub-cluster variance without matrix inversion.
4. Downside Semi-Variance Variant (HERC): Computes downside semi-covariance
   to protect against crash tail risk while preserving upside volatility.
"""

from __future__ import annotations

from typing import List, Optional, Union
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage


def compute_correlation_distance(corr_matrix: np.ndarray) -> np.ndarray:
    """
    Compute distance matrix from correlation matrix: D_ij = sqrt(0.5 * (1 - rho_ij)).
    """
    dist = np.sqrt(0.5 * np.maximum(0.0, 1.0 - corr_matrix))
    np.fill_diagonal(dist, 0.0)
    return dist


def quasi_diagonalize(link: np.ndarray) -> List[int]:
    """
    Sort clustered assets so that similar assets are placed together.
    Extracts leaf order from linkage matrix.
    """
    link = link.astype(int)
    num_leaves = link[-1, 3]
    order = [link[-1, 0], link[-1, 1]]

    while any(i >= num_leaves for i in order):
        new_order = []
        for i in order:
            if i >= num_leaves:
                cluster_idx = i - num_leaves
                new_order.extend([link[cluster_idx, 0], link[cluster_idx, 1]])
            else:
                new_order.append(i)
        order = new_order

    return order


def compute_cluster_variance(cov: np.ndarray, cluster_items: List[int]) -> float:
    """
    Compute variance of an equal-risk sub-cluster: V = w^T * Cov * w,
    where w is inverse-variance weighted within the sub-cluster.
    """
    sub_cov = cov[np.ix_(cluster_items, cluster_items)]
    inv_diag = 1.0 / np.diag(sub_cov)
    w = inv_diag / np.sum(inv_diag)
    cluster_var = float(np.dot(np.dot(w, sub_cov), w))
    return max(cluster_var, 1e-8)


def recursive_bisection(cov: np.ndarray, sorted_items: List[int]) -> np.ndarray:
    """
    Recursively bisect sorted clusters and allocate weights inversely proportional
    to sub-cluster variance.
    """
    weights = np.ones(len(sorted_items), dtype=np.float64)
    cluster_list = [sorted_items]

    while len(cluster_list) > 0:
        next_clusters = []
        for cluster in cluster_list:
            if len(cluster) > 1:
                mid = len(cluster) // 2
                c1 = cluster[:mid]
                c2 = cluster[mid:]

                v1 = compute_cluster_variance(cov, c1)
                v2 = compute_cluster_variance(cov, c2)

                alpha = 1.0 - v1 / (v1 + v2)

                for item in c1:
                    weights[item] *= alpha
                for item in c2:
                    weights[item] *= (1.0 - alpha)

                next_clusters.extend([c1, c2])

        cluster_list = next_clusters

    return weights


def compute_hrp_weights(
    returns: pd.DataFrame,
    downside_only: bool = True,
    linkage_method: str = "single",
) -> pd.Series:
    """
    Compute Hierarchical Risk Parity weights for an asset return matrix.

    Parameters:
        returns: Historical return matrix (bars x assets).
        downside_only: If True, uses downside semi-covariance to penalize crash risk.
        linkage_method: Hierarchical clustering linkage method ('single', 'complete', 'average').

    Returns:
        pd.Series: Asset weights summing to 1.0.
    """
    assets = list(returns.columns)
    n_assets = len(assets)

    if n_assets == 0:
        return pd.Series(dtype=np.float64)
    if n_assets == 1:
        return pd.Series([1.0], index=assets)

    # 1. Covariance matrix (standard or downside semi-covariance)
    if downside_only:
        downside_returns = returns.clip(upper=0.0)
        cov = downside_returns.cov().fillna(0.0).to_numpy()
        # Add tiny ridge for numerical stability if variance is near 0
        np.fill_diagonal(cov, np.maximum(np.diag(cov), 1e-8))
    else:
        cov = returns.cov().fillna(0.0).to_numpy()
        np.fill_diagonal(cov, np.maximum(np.diag(cov), 1e-8))

    # 2. Correlation matrix & distance
    corr = returns.corr().fillna(0.0).to_numpy()
    np.fill_diagonal(corr, 1.0)
    dist = compute_correlation_distance(corr)

    # Convert distance matrix to condensed form for scipy linkage
    triu_indices = np.triu_indices(n_assets, k=1)
    condensed_dist = dist[triu_indices]

    # 3. Hierarchical clustering & quasi-diagonalization
    link = linkage(condensed_dist, method=linkage_method)
    sort_order = quasi_diagonalize(link)

    # 4. Recursive bisection
    raw_weights = recursive_bisection(cov, sort_order)
    raw_weights /= np.sum(raw_weights)

    return pd.Series(raw_weights, index=assets)
