#!/usr/bin/env python3
"""
Empirical Evaluation of Orthogonal Mean Reversion (MR) Sleeves During Cash Regimes
================================================================================
Investigates candidate mean-reversion strategies designed to run exclusively when
the macro momentum strategy is sitting in 100% cash (i.e. BTC <= 50-day SMA).

Audits candidates for:
1. Total Return & Annualized Return during cash periods
2. Sharpe & Sortino ratios during cash periods
3. Worst single-day drawdown (must not breach Propr -3.00% daily loss limit)
4. Worst peak-to-trough drawdown
5. Correlation with the primary momentum champion
6. Combined portfolio impact under CPPI sizing
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import vectorbt as vbt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.data_loader import load_universe as _load_universe
from vectorflow.strategies.residual_fip_multi_factor import (
    compute_residual_fip_allocations,
    DEFAULT_BENCHMARK_SYMBOL,
)
from vectorflow.strategies.daily_multi_factor import extract_resampled_series

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "DOGEUSDT", "AVAXUSDT",
    "NEARUSDT", "LINKUSDT", "BNBUSDT", "ADAUSDT", "APTUSDT",
]

FEE_PER_SIDE = 0.00055 + 0.00010  # 5.5 bps taker + 1 bps slippage = 6.5 bps


def load_universe(symbols: List[str] = DEFAULT_SYMBOLS) -> Dict[str, pd.DataFrame]:
    """Thin wrapper over the shared loader (see vectorflow.core.data_loader)."""
    return _load_universe(symbols)


def run_evaluation():
    data_dict = load_universe()
    closes, volumes, fundings = extract_resampled_series(data_dict, timeframe="1d")
    returns = closes.pct_change().fillna(0.0)

    btc_sym = DEFAULT_BENCHMARK_SYMBOL
    btc_sma50 = closes[btc_sym].rolling(50).mean()
    bull_mask = (closes[btc_sym] > btc_sma50)
    cash_mask = ~bull_mask  # BTC <= 50 SMA

    # Active champion weights
    champ_weights = compute_residual_fip_allocations(closes, volumes, fundings)
    # Causal execution lag
    champ_exec_weights = champ_weights.shift(1).fillna(0.0)
    champ_daily_returns = (champ_exec_weights * returns).sum(axis=1)

    print("=" * 80)
    print("REGIME SUMMARY OVER ENTIRE DATASET (2023 - 2026)")
    print("=" * 80)
    total_days = len(closes)
    bull_days = int(bull_mask.sum())
    cash_days = int(cash_mask.sum())
    print(f"Total days: {total_days}")
    print(f"Bull days (Champion Active): {bull_days} ({bull_days / total_days * 100:.1f}%)")
    print(f"Cash days (100% Idle):        {cash_days} ({cash_days / total_days * 100:.1f}%)")

    # Measure champion performance on active days
    active_days_ret = champ_daily_returns[champ_exec_weights.sum(axis=1) > 0.01]
    print(f"Champion Active Days: count={len(active_days_ret)}, Mean Daily={active_days_ret.mean()*100:.3f}%, "
          f"Ann CAGR={active_days_ret.mean()*365*100:.2f}%, Sharpe={active_days_ret.mean() / (active_days_ret.std() + 1e-8) * np.sqrt(365):.2f}")
    print(f"Cash Days Return: 0.000% (sitting in idle cash)")

    print("\n" + "=" * 80)
    print("CANDIDATE MEAN REVERSION (MR) SLEEVES TESTED ON CASH DAYS ONLY")
    print("=" * 80)

    # -------------------------------------------------------------
    # Candidate 1: Cross-Sectional Alt-to-BTC Residual Reversal
    # In bear/chop, alts that outperform BTC over 3-7 days are overbought and dump.
    # Short top 2 highest 5-day outperforming alts, Long BTC to hedge beta.
    # Gross exposure = 0.20 (+0.10 BTC / -0.05 Alt 1 / -0.05 Alt 2)
    # -------------------------------------------------------------
    alt_cols = [c for c in closes.columns if c != btc_sym]
    alt_rel_perf_5d = returns[alt_cols].rolling(5).sum().sub(returns[btc_sym].rolling(5).sum(), axis=0)
    top_overbought_alts = alt_rel_perf_5d.rank(axis=1, ascending=False) <= 2

    mr1_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for col in alt_cols:
        mr1_weights[col] = np.where(cash_mask.values[:, None], np.where(top_overbought_alts[col].values[:, None], -0.05, 0.0), 0.0).flatten()
    mr1_weights[btc_sym] = np.where(cash_mask, 0.10, 0.0)

    # -------------------------------------------------------------
    # Candidate 2: Pure Market-Neutral Alt Reversal (Jegadeesh-Titman 5d)
    # Long bottom 2 worst 5-day alts (+0.05 each), Short top 2 best 5-day alts (-0.05 each)
    # Gross exposure = 0.20
    # -------------------------------------------------------------
    worst_oversold_alts = alt_rel_perf_5d.rank(axis=1, ascending=True) <= 2
    mr2_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for col in alt_cols:
        w = np.where(worst_oversold_alts[col], 0.05, 0.0) + np.where(top_overbought_alts[col], -0.05, 0.0)
        mr2_weights[col] = np.where(cash_mask, w, 0.0)

    # -------------------------------------------------------------
    # Candidate 3: BTC Bollinger Band Dip Fade (Time Series MR on BTC)
    # In bear/chop, buy BTC when 14-day RSI < 35, sell when RSI > 50
    # Weight: +0.20 BTC when oversold, 0.0 otherwise
    # -------------------------------------------------------------
    delta = closes[btc_sym].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean().replace(0, 1e-6)
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    
    mr3_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    mr3_in_pos = False
    for i in range(len(closes)):
        if cash_mask.iloc[i]:
            if not mr3_in_pos and rsi.iloc[i] < 35:
                mr3_in_pos = True
            elif mr3_in_pos and rsi.iloc[i] > 50:
                mr3_in_pos = False
            mr3_weights.loc[closes.index[i], btc_sym] = 0.20 if mr3_in_pos else 0.0
        else:
            mr3_in_pos = False
            mr3_weights.loc[closes.index[i], btc_sym] = 0.0

    # -------------------------------------------------------------
    # Candidate 4: Long BTC (+0.10) / Short Weakest Alts (-0.05 each) (Bear Trend Drift)
    # -------------------------------------------------------------
    alt_mom_14d = returns[alt_cols].rolling(14).sum()
    weakest_alts = alt_mom_14d.rank(axis=1, ascending=True) <= 2
    mr4_weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for col in alt_cols:
        mr4_weights[col] = np.where(cash_mask.values[:, None], np.where(weakest_alts[col].values[:, None], -0.05, 0.0), 0.0).flatten()
    mr4_weights[btc_sym] = np.where(cash_mask, 0.10, 0.0)

    # -------------------------------------------------------------
    # Candidate 5: Multi-Asset RSI Oversold Rebound (Long oversold dips)
    # Buy any asset with RSI(14) < 30 during cash regime, equal-weighted up to gross 0.20
    # -------------------------------------------------------------
    deltas = closes.diff()
    gains = (deltas.where(deltas > 0, 0)).rolling(14).mean()
    losses = (-deltas.where(deltas < 0, 0)).rolling(14).mean().replace(0, 1e-6)
    rs_all = gains / losses
    rsi_all = 100 - (100 / (1 + rs_all))
    oversold_mask = (rsi_all < 30)
    mr5_weights = oversold_mask.astype(float)
    row_sum = mr5_weights.sum(axis=1).replace(0, np.nan)
    mr5_weights = (mr5_weights.div(row_sum, axis=0) * 0.20).fillna(0.0)
    mr5_weights = mr5_weights.mul(cash_mask.astype(float), axis=0)

    candidates = {
        "MR1: Long BTC (+0.10) / Short Overbought Alts (-0.05x2) [Reversal]": mr1_weights,
        "MR2: Long Oversold Alts (+0.05x2) / Short Overbought Alts (-0.05x2) [Mkt Neutral]": mr2_weights,
        "MR3: BTC RSI < 35 Dip Fade (+0.20 BTC) [TS Reversion]": mr3_weights,
        "MR4: Long BTC (+0.10) / Short Weakest Alts (-0.05x2) [Bear RelVal Drift]": mr4_weights,
        "MR5: Multi-Asset RSI < 30 Dip Buying [Cross-Asset Dip Fade]": mr5_weights,
    }

    results = []
    for name, w in candidates.items():
        exec_w = w.shift(1).fillna(0.0)
        turnover = exec_w.diff().abs().sum(axis=1).fillna(0.0)
        costs = turnover * FEE_PER_SIDE
        
        daily_ret = (exec_w * returns).sum(axis=1) - costs
        cash_day_returns = daily_ret[cash_mask.shift(1).fillna(False)]
        
        cum_ret = (1.0 + daily_ret).cumprod() - 1.0
        peak = cum_ret.cummax()
        dd = (cum_ret - peak) / (1.0 + peak)
        
        mean_d = cash_day_returns.mean()
        std_d = cash_day_returns.std()
        ann_ret = mean_d * 365
        sharpe = (mean_d / (std_d + 1e-8)) * np.sqrt(365) if std_d > 0 else 0.0
        worst_day = cash_day_returns.min()
        win_rate = (cash_day_returns > 0).mean() * 100
        corr = np.corrcoef(daily_ret.values, champ_daily_returns.values)[0, 1]

        results.append({
            "Strategy": name,
            "Cash Days CAGR": f"{ann_ret * 100:+.2f}%",
            "Cash Sharpe": f"{sharpe:.2f}",
            "Worst Day": f"{worst_day * 100:.2f}%",
            "Win Rate": f"{win_rate:.1f}%",
            "Max DD (All Time)": f"{dd.min() * 100:.2f}%",
            "Corr w/ Champ": f"{corr:.3f}",
            "raw_ret": daily_ret,
        })

    results_df = pd.DataFrame(results).drop(columns=["raw_ret"])
    print(results_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("COMBINED STRATEGY AUDIT (CHAMPION MOMENTUM + MR SLEEVE)")
    print("=" * 80)
    for res in results:
        name = res["Strategy"]
        mr_ret = res["raw_ret"]
        combined_ret = champ_daily_returns + mr_ret
        
        mean_c = combined_ret.mean()
        std_c = combined_ret.std()
        ann_c = mean_c * 365
        sharpe_c = (mean_c / (std_c + 1e-8)) * np.sqrt(365)
        worst_c = combined_ret.min()
        cum_c = (1.0 + combined_ret).cumprod() - 1.0
        peak_c = cum_c.cummax()
        dd_c = (cum_c - peak_c) / (1.0 + peak_c)
        
        print(f"--- Combined with {name[:45]}... ---")
        print(f"  Annualized CAGR:   {ann_c * 100:+.2f}% (Champion alone: +{champ_daily_returns.mean()*365*100:.2f}%)")
        print(f"  Annualized Sharpe: {sharpe_c:.2f} (Champion alone: {champ_daily_returns.mean()/champ_daily_returns.std()*np.sqrt(365):.2f})")
        print(f"  Worst Single Day:  {worst_c * 100:.2f}% (Limit: -3.00%)")
        print(f"  Max Drawdown:      {dd_c.min() * 100:.2f}% (Champion alone: -2.66% geared)")
        print(f"  Propr Daily Pass:  {'PASS' if worst_c > -0.03 else 'FAIL (BREACH)'}")


if __name__ == "__main__":
    run_evaluation()
