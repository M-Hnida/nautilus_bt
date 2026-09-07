#!/usr/bin/env python3
"""
Test 10-Asset Crypto Portfolio with Alpha-Weighted Risk Parity
============================================================
Evaluates performance across 10 liquid perpetual assets:
BTC, ETH, SOL, DOGE, AVAX, NEAR, LINK, BNB, ADA, APT.
Compares:
  1. Top-1 Sizing (All capital on #1 ranked asset)
  2. Top-3 Equal Sizing (1/3 each on top 3)
  3. Top-3 Inverse-Vol Sizing
  4. Alpha-Weighted Risk Parity (Dynamic w_i ~ (z_i - threshold) / vol_i^2)
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
import vectorbt as vbt
from vectorflow.core.paths import get_data_path

SYMBOLS_10 = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "DOGEUSDT",
    "AVAXUSDT",
    "NEARUSDT",
    "LINKUSDT",
    "BNBUSDT",
    "ADAUSDT",
    "APTUSDT",
]

SPLIT_DATE = "2025-09-07"
FEE_RATE = 0.0002
SLIPPAGE_RATE = 0.0001
INITIAL_CASH = 10000.0


def load_universe(symbols: List[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dfs = {}
    for sym in symbols:
        p = get_data_path(f"{sym}_1h_futures_with_funding.csv")
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        d_close = df["close"].resample("1D").last()
        d_vol = df["volume"].resample("1D").sum()
        d_fund = df["funding"].resample("1D").sum()
        dfs[sym] = pd.DataFrame({"close": d_close, "volume": d_vol, "funding": d_fund}).dropna()

    closes = pd.DataFrame({s: dfs[s]["close"] for s in symbols}).dropna()
    volumes = pd.DataFrame({s: dfs[s]["volume"] for s in symbols}).reindex(closes.index).fillna(0.0)
    fundings = pd.DataFrame({s: dfs[s]["funding"] for s in symbols}).reindex(closes.index).fillna(0.0)
    return closes, volumes, fundings


def cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    m = df.mean(axis=1)
    s = df.std(axis=1).replace(0, np.nan)
    return df.sub(m, axis=0).div(s, axis=0).fillna(0.0)


def compute_rolling_ic(factor_df: pd.DataFrame, closes: pd.DataFrame, window: int = 30) -> pd.Series:
    fwd_ret = closes.pct_change()
    daily_ics = []
    idx = factor_df.index
    for i in range(1, len(idx)):
        dt = idx[i]
        dt_prev = idx[i - 1]
        f_vals = factor_df.loc[dt_prev].values
        r_vals = fwd_ret.loc[dt].values
        valid = np.isfinite(f_vals) & np.isfinite(r_vals)
        if np.sum(valid) >= 3 and np.std(f_vals[valid]) > 0 and np.std(r_vals[valid]) > 0:
            c, _ = stats.spearmanr(f_vals[valid], r_vals[valid])
            daily_ics.append(c if np.isfinite(c) else 0.0)
        else:
            daily_ics.append(0.0)
    ic_s = pd.Series(daily_ics, index=idx[1:])
    return ic_s.rolling(window).mean().reindex(idx).fillna(0.0)


def run_portfolio_backtest(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    mode: str = "alpha_risk_parity",  # "top1", "top3_equal", "top3_invvol", "alpha_risk_parity"
    max_positions: int = 3,
    confidence_threshold: float = 0.20,
    tolerance_band: float = 0.08,
):
    # 1. Compute multi-factor components
    ret_fast = closes.pct_change(5)
    ret_slow = closes.pct_change(15)
    mom = 0.5 * ret_fast + 0.5 * ret_slow
    ma20 = closes.rolling(20).mean()
    trend = (closes - ma20) / ma20.replace(0, np.nan)
    funding_smoothed = -fundings.rolling(3).mean()
    volume_vol = volumes.pct_change().rolling(10).std()

    z_mom = cross_sectional_zscore(mom)
    z_trend = cross_sectional_zscore(trend)
    z_fund = cross_sectional_zscore(funding_smoothed)
    z_vol = cross_sectional_zscore(volume_vol)

    # 2. Dynamic Bayesian Shrunk IC Weighting
    prior_ic = 0.03
    ic_mom = (0.30 * compute_rolling_ic(z_mom, closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
    ic_trend = (0.30 * compute_rolling_ic(z_trend, closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
    ic_fund = (0.30 * compute_rolling_ic(z_fund, closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
    ic_vol = (0.30 * compute_rolling_ic(z_vol, closes, 30) + 0.70 * prior_ic).clip(lower=0.005)

    tot_ic = ic_mom + ic_trend + ic_fund + ic_vol
    composite = (
        z_mom.mul(ic_mom / tot_ic, axis=0)
        + z_trend.mul(ic_trend / tot_ic, axis=0)
        + z_fund.mul(ic_fund / tot_ic, axis=0)
        + z_vol.mul(ic_vol / tot_ic, axis=0)
    )

    # 3. Macro BTC gate: BTC > 50d SMA
    btc_sma50 = closes["BTCUSDT"].rolling(50).mean()
    macro_gate = closes["BTCUSDT"] > btc_sma50

    # 4. Volatility (20d annualized)
    realized_vol = closes.pct_change().rolling(20).std() * np.sqrt(365)
    realized_vol = realized_vol.replace(0, np.nan).fillna(0.60)
    variance = (realized_vol ** 2).replace(0, np.nan)

    # 5. Asset Allocation Modes
    ranks = composite.rank(axis=1, ascending=False)

    if mode == "top1":
        selected = (ranks <= 1) & (composite >= confidence_threshold)
        raw_w = selected.astype(float).div(realized_vol)
        sum_w = raw_w.sum(axis=1).replace(0, np.nan)
        weights = raw_w.div(sum_w, axis=0).fillna(0.0)

    elif mode == "top3_equal":
        selected = (ranks <= max_positions) & (composite >= confidence_threshold)
        raw_w = selected.astype(float)
        sum_w = raw_w.sum(axis=1).replace(0, np.nan)
        weights = raw_w.div(sum_w, axis=0).fillna(0.0)

    elif mode == "top3_invvol":
        selected = (ranks <= max_positions) & (composite >= confidence_threshold)
        raw_w = selected.astype(float).div(realized_vol)
        sum_w = raw_w.sum(axis=1).replace(0, np.nan)
        weights = raw_w.div(sum_w, axis=0).fillna(0.0)

    elif mode == "alpha_risk_parity":
        # Conviction above threshold: (z - threshold) divided by asset variance
        selected = (ranks <= max_positions) & (composite >= confidence_threshold)
        excess_alpha = (composite - confidence_threshold).clip(lower=0.0)
        raw_w = (excess_alpha / variance).mul(selected.astype(float))
        sum_w = raw_w.sum(axis=1).replace(0, np.nan)
        weights = raw_w.div(sum_w, axis=0).fillna(0.0)

    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Enforce macro gate
    weights = weights.mul(macro_gate, axis=0).fillna(0.0)

    # Apply tolerance band
    buffered = weights.copy()
    curr = np.zeros(weights.shape[1], dtype=np.float64)
    for i in range(len(weights)):
        target = weights.iloc[i].to_numpy()
        if np.any(np.abs(target - curr) >= tolerance_band):
            curr = target.copy()
        buffered.iloc[i] = curr

    # Full VectorBT Portfolio
    pf = vbt.Portfolio.from_orders(
        close=closes,
        size=buffered,
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE_RATE,
        freq="1d",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )

    # In-Sample & Out-of-Sample metrics
    is_mask = closes.index < SPLIT_DATE
    oos_mask = closes.index >= SPLIT_DATE

    pf_is = vbt.Portfolio.from_orders(
        close=closes.loc[is_mask],
        size=buffered.loc[is_mask],
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE_RATE,
        freq="1d",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )
    pf_oos = vbt.Portfolio.from_orders(
        close=closes.loc[oos_mask],
        size=buffered.loc[oos_mask],
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE_RATE,
        freq="1d",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )

    return {
        "Full Return": pf.total_return(),
        "Full Sharpe": pf.sharpe_ratio(),
        "Full MaxDD": pf.max_drawdown(),
        "IS Sharpe": pf_is.sharpe_ratio(),
        "IS Return": pf_is.total_return(),
        "OOS Sharpe": pf_oos.sharpe_ratio(),
        "OOS Return": pf_oos.total_return(),
        "OOS MaxDD": pf_oos.max_drawdown(),
        "Trades": pf.trades.count(),
    }


def main():
    print("Loading 10-Asset Universe...")
    closes, volumes, fundings = load_universe(SYMBOLS_10)
    print(f"Loaded {len(SYMBOLS_10)} assets, {len(closes)} daily bars from {closes.index[0].strftime('%Y-%m-%d')} to {closes.index[-1].strftime('%Y-%m-%d')}\n")

    experiments = [
        ("1. Top-1 Solo Concentration", "top1", 1),
        ("2. Top-3 Equal Capital", "top3_equal", 3),
        ("3. Top-3 Inverse Volatility", "top3_invvol", 3),
        ("4. Alpha-Weighted Risk Parity (Top 3)", "alpha_risk_parity", 3),
        ("5. Alpha-Weighted Risk Parity (Top 4)", "alpha_risk_parity", 4),
    ]

    results = []
    for name, mode, k in experiments:
        print(f"Running: {name} ...")
        res = run_portfolio_backtest(closes, volumes, fundings, mode=mode, max_positions=k)
        results.append({
            "Strategy / Portfolio Architecture": name,
            "Full Return": f"{res['Full Return']:>7.1%}",
            "Full Sharpe": f"{res['Full Sharpe']:>6.3f}",
            "Full MaxDD": f"{res['Full MaxDD']:>7.1%}",
            "OOS Return": f"{res['OOS Return']:>7.1%}",
            "OOS Sharpe": f"{res['OOS Sharpe']:>6.3f}",
            "OOS MaxDD": f"{res['OOS MaxDD']:>7.1%}",
            "Trades": f"{res['Trades']:>4d}",
        })

    df = pd.DataFrame(results)
    print("\n" + "=" * 115)
    print("            10-ASSET CRYPTO UNIVERSE: PORTFOLIO THEORY & RISK PARITY BENCHMARK            ")
    print("=" * 115)
    print(df.to_string(index=False))
    print("=" * 115)


if __name__ == "__main__":
    main()
