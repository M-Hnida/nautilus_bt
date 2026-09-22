#!/usr/bin/env python3
"""
Regime Robustness & Parameter Plateau Analysis Engine
=====================================================
Evaluates:
1. Regime Decomposition: Audits performance across Bull/Bear, High/Low Vol, and Funding regimes.
2. Parameter Plateau / Knife-Edge Audit: Measures parameter neighborhood stability to distinguish
   robust plateaus from brittle, overfit backtest spikes.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from vectorflow.utils.stats import annualized_sharpe, max_drawdown

DEFAULT_SCAN_MULTIPLIERS: Tuple[float, ...] = (0.50, 0.75, 0.90, 1.00, 1.10, 1.25, 1.50)


def evaluate_regime_robustness(
    daily_returns: pd.Series,
    benchmark_returns: pd.Series,
    funding_series: Optional[pd.Series] = None,
) -> Dict[str, Any]:
    """
    Decomposes strategy returns across multiple structural market regimes:
    1. Trend: Bull (Benchmark > 50-day SMA) vs Bear (Benchmark <= 50-day SMA).
    2. Volatility: High Vol (top quartile) vs Low Vol (bottom quartile) vs Normal.
    3. Funding: Crowded Long Funding (>80th percentile) vs Neutral/Negative.
    """
    aligned_df = pd.DataFrame({
        "strategy": daily_returns,
        "benchmark": benchmark_returns,
    }).dropna()

    if len(aligned_df) < 60:
        raise ValueError(f"Insufficient aligned history for regime audit: {len(aligned_df)} < 60.")

    # 1. Trend Regime (50-day Benchmark SMA)
    bench_cum = (1.0 + aligned_df["benchmark"]).cumprod()
    bench_sma50 = bench_cum.rolling(50, min_periods=20).mean()
    is_bull = bench_cum >= bench_sma50

    # 2. Volatility Regime (20-day rolling annualized realized volatility)
    bench_vol = aligned_df["benchmark"].rolling(20, min_periods=10).std() * np.sqrt(365.25)
    vol_q25 = float(bench_vol.quantile(0.25))
    vol_q75 = float(bench_vol.quantile(0.75))

    vol_regime = pd.Series("normal", index=aligned_df.index)
    vol_regime[bench_vol >= vol_q75] = "high_vol"
    vol_regime[bench_vol <= vol_q25] = "low_vol"

    # 3. Performance attribution helper
    def _regime_stats(mask: pd.Series) -> Dict[str, float]:
        r = aligned_df.loc[mask, "strategy"]
        n_days = len(r)
        if n_days == 0:
            return {"days": 0, "total_return": 0.0, "sharpe_ratio": 0.0, "win_rate": 0.0}
        total_ret = float((1.0 + r).prod() - 1.0)
        sharpe = annualized_sharpe(r, ddof=1)
        win_rate = float((r > 0).mean())
        return {
            "days": n_days,
            "total_return": total_ret,
            "sharpe_ratio": sharpe,
            "win_rate": win_rate,
        }

    bull_stats = _regime_stats(is_bull)
    bear_stats = _regime_stats(~is_bull)

    high_vol_stats = _regime_stats(vol_regime == "high_vol")
    low_vol_stats = _regime_stats(vol_regime == "low_vol")
    norm_vol_stats = _regime_stats(vol_regime == "normal")

    # Audit regime concentration (check if one regime generates all positive return).
    # NOTE: sub-period compounded returns are NOT additive, so dividing a regime's
    # compounded return by the total compounded return is not a valid attribution and
    # can exceed 1.0. Compounding makes contribution additive in log space instead:
    # sum(log1p(r)) per regime, normalised by the total log return.
    total_log_return = float(np.log1p(aligned_df["strategy"]).sum())

    def _log_return_contribution(mask: pd.Series) -> float:
        if abs(total_log_return) < 1e-12:
            return 0.0
        return float(np.log1p(aligned_df.loc[mask, "strategy"]).sum() / total_log_return)

    bull_frac = _log_return_contribution(is_bull)
    bear_frac = _log_return_contribution(~is_bull)

    is_regime_balanced = bool(bull_stats["sharpe_ratio"] > -0.5 and bear_stats["sharpe_ratio"] > -0.5)

    res = {
        "trend_regimes": {
            "bull_market": bull_stats,
            "bear_market": bear_stats,
            "bull_log_return_contribution": float(bull_frac),
            "bear_log_return_contribution": float(bear_frac),
            "total_log_return": total_log_return,
        },
        "volatility_regimes": {
            "high_volatility": high_vol_stats,
            "low_volatility": low_vol_stats,
            "normal_volatility": norm_vol_stats,
        },
        "is_regime_balanced": is_regime_balanced,
    }

    # Optional Funding Regime
    if funding_series is not None:
        aligned_funding = funding_series.reindex(aligned_df.index).dropna()
        if len(aligned_funding) >= 60:
            q80 = float(aligned_funding.quantile(0.80))
            crowded_mask = aligned_funding >= q80
            res["funding_regimes"] = {
                "crowded_long_funding": _regime_stats(crowded_mask),
                "neutral_funding": _regime_stats(~crowded_mask),
            }

    return res


def evaluate_parameter_plateau(
    portfolio_factory: Callable[[Any, Dict[str, Any]], Any],
    data: Any,
    base_parameters: Dict[str, Any],
    target_parameter: str,
    scan_multipliers: Tuple[float, ...] = DEFAULT_SCAN_MULTIPLIERS,
) -> Dict[str, Any]:
    """
    Test parameter neighborhood stability (Plateau vs Knife-Edge).

    Perturbs target_parameter across scan_multipliers. If performance
    is stable across the neighborhood, the parameter lies on a robust plateau.
    If performance collapses sharply outside the exact tuned value, it flags a knife-edge overfit.
    """
    if target_parameter not in base_parameters:
        raise KeyError(f"target_parameter '{target_parameter}' not in base_parameters.")

    base_val = base_parameters[target_parameter]
    if not isinstance(base_val, (int, float)):
        raise TypeError(f"target_parameter '{target_parameter}' must be numerical, got {type(base_val)}")

    is_integer = isinstance(base_val, int)
    scan_results: List[Dict[str, Any]] = []
    sharpe_values: List[float] = []

    for mult in scan_multipliers:
        val = base_val * mult
        perturbed_val = int(round(val)) if is_integer else float(val)

        test_params = dict(base_parameters)
        test_params[target_parameter] = perturbed_val

        portfolio = portfolio_factory(data, test_params)
        val_series = portfolio.value()
        if isinstance(val_series, pd.DataFrame):
            val_series = val_series.sum(axis=1)

        daily_r = val_series.pct_change().dropna()
        sharpe = annualized_sharpe(daily_r, ddof=1)
        total_ret = float((1.0 + daily_r).prod() - 1.0)
        max_dd = max_drawdown((1.0 + daily_r).cumprod())

        scan_results.append({
            "multiplier": float(mult),
            "parameter_value": perturbed_val,
            "sharpe_ratio": sharpe,
            "total_return": total_ret,
            "max_drawdown": max_dd,
        })
        sharpe_values.append(sharpe)

    # Robustness Classification:
    # Check ratio of min Sharpe in neighborhood [0.75, 1.25] to baseline Sharpe (1.00)
    baseline_idx = list(scan_multipliers).index(1.00) if 1.00 in scan_multipliers else len(scan_multipliers) // 2
    baseline_sharpe = sharpe_values[baseline_idx]

    # Find points between 0.75 and 1.25 multiplier
    neighborhood_sharpes = [
        res["sharpe_ratio"] for res in scan_results
        if 0.74 <= res["multiplier"] <= 1.26
    ]

    min_neighborhood_sharpe = min(neighborhood_sharpes) if neighborhood_sharpes else 0.0
    plateau_ratio = min_neighborhood_sharpe / max(baseline_sharpe, 1e-9)

    # Classify: Plateau if ratio >= 0.70; Knife-edge if ratio < 0.50
    if plateau_ratio >= 0.70:
        verdict = "STABLE_PLATEAU"
    elif plateau_ratio >= 0.50:
        verdict = "MODERATE_SENSITIVITY"
    else:
        verdict = "KNIFE_EDGE_OVERFIT"

    return {
        "target_parameter": target_parameter,
        "base_value": base_val,
        "baseline_sharpe": baseline_sharpe,
        "min_neighborhood_sharpe": min_neighborhood_sharpe,
        "plateau_ratio": float(plateau_ratio),
        "verdict": verdict,
        "neighborhood_scan": scan_results,
    }
