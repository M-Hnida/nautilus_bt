#!/usr/bin/env python3
"""
Systematic Ablation Study: Daily Multi-Factor Strategy
======================================================
Tests each quantitative mechanism in isolation:
  - Baseline (Static Weights, Inverse-Vol, BTC 50d SMA)
  - Ablation 1A: Dynamic IC (Raw Unshrunk 30d Spearman IC)
  - Ablation 1B: Dynamic IC (Bayesian Shrunk IC towards prior)
  - Ablation 2A: Naive Fractional Kelly (Raw IC - "Garbage In Leverage Out")
  - Ablation 2B: Shrunk Fractional Kelly (c=0.25, Shrunk IC, Bounded [0, 1])
  - Ablation 3:  Volume-Based Liquidity Sizing (ADV participation)
  - Ablation 4:  RitOnchain Shannon Entropy Uncertainty Filter (K=3 Causal)
  - Ablation 5:  Dub0x3A Meta Confidence Filter (Purged z-score gate >= 0.20)
  - Ensemble:    Only techniques that passed OOS improvement!

Strict In-Sample (IS: 2023-09-08 to 2025-09-07) and
Out-Of-Sample (OOS: 2025-09-07 to 2026-09-07) Evaluation.
"""

from typing import Dict, Tuple
import numpy as np
import pandas as pd
from scipy import stats
import vectorbt as vbt
from vectorflow.core.paths import get_data_path

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
SPLIT_DATE = "2025-09-07"
FEE_RATE = 0.0002
SLIPPAGE_RATE = 0.0001
INITIAL_CASH = 10000.0


def load_daily_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dfs = {}
    for sym in SYMBOLS:
        p = get_data_path(f"{sym}_1h_futures_with_funding.csv")
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        d_close = df["close"].resample("1D").last()
        d_vol = df["volume"].resample("1D").sum()
        d_fund = df["funding"].resample("1D").sum()
        dfs[sym] = pd.DataFrame({"close": d_close, "volume": d_vol, "funding": d_fund}).dropna()

    closes = pd.DataFrame({s: dfs[s]["close"] for s in SYMBOLS}).dropna()
    volumes = pd.DataFrame({s: dfs[s]["volume"] for s in SYMBOLS}).dropna()
    fundings = pd.DataFrame({s: dfs[s]["funding"] for s in SYMBOLS}).dropna()
    return closes, volumes, fundings


def cross_sectional_zscore(df: pd.DataFrame) -> pd.DataFrame:
    m = df.mean(axis=1)
    s = df.std(axis=1).replace(0, np.nan)
    return df.sub(m, axis=0).div(s, axis=0).fillna(0.0)


def compute_base_factors(closes: pd.DataFrame, volumes: pd.DataFrame, fundings: pd.DataFrame):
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

    return {
        "mom": z_mom,
        "trend": z_trend,
        "fund": z_fund,
        "vol": z_vol,
    }


def compute_rolling_ic(factor_df: pd.DataFrame, closes: pd.DataFrame, window: int = 30) -> pd.Series:
    # 1-day backward returns for causal evaluation: r_t / r_{t-1} - 1 evaluated against factor_{t-1}
    # Strictly causal: correlation between factor_{t-1} and realization r_t
    fwd_ret = closes.pct_change()
    daily_ics = []
    idx = factor_df.index
    for i in range(1, len(idx)):
        dt = idx[i]
        dt_prev = idx[i - 1]
        f_vals = factor_df.loc[dt_prev].values
        r_vals = fwd_ret.loc[dt].values
        if np.std(f_vals) > 0 and np.std(r_vals) > 0:
            c, _ = stats.spearmanr(f_vals, r_vals)
            daily_ics.append(c if np.isfinite(c) else 0.0)
        else:
            daily_ics.append(0.0)
    ic_s = pd.Series(daily_ics, index=idx[1:])
    return ic_s.rolling(window).mean().reindex(idx).fillna(0.0)


def compute_shannon_entropy_filter(closes: pd.DataFrame) -> pd.Series:
    """
    Causal 3-state regime model and Shannon entropy calculation on BTC.
    State 1: Low-Vol Bull (mu50 > 0, vol20 < rolling median vol)
    State 2: High-Vol Trending (|mu50| > 0, vol20 >= rolling median vol)
    State 3: Crisis (mu20 < -1.5*vol20 or vol20 > rolling 85th percentile)
    """
    btc = closes["BTCUSDT"]
    ret_50 = btc.pct_change(50)
    ret_20 = btc.pct_change(20)
    vol_20 = btc.pct_change().rolling(20).std()
    rolling_med_vol = vol_20.rolling(180).median()
    rolling_high_vol = vol_20.rolling(180).quantile(0.85)

    n = len(btc)
    scale_factor = pd.Series(1.0, index=btc.index)

    # Rolling causal window to compute state probabilities
    window = 60
    for i in range(window, n):
        w_ret50 = ret_50.iloc[i - window : i]
        w_ret20 = ret_20.iloc[i - window : i]
        w_vol20 = vol_20.iloc[i - window : i]
        w_med = rolling_med_vol.iloc[i - window : i]
        w_high = rolling_high_vol.iloc[i - window : i]

        is_crisis = (w_ret20 < -1.5 * w_vol20) | (w_vol20 > w_high)
        is_bull = (w_ret50 > 0) & (w_vol20 < w_med) & (~is_crisis)
        is_highvol = (~is_bull) & (~is_crisis)

        p_crisis = float(is_crisis.mean())
        p_bull = float(is_bull.mean())
        p_highvol = float(is_highvol.mean())

        probs = np.array([p_bull, p_highvol, p_crisis]) + 1e-6
        probs /= probs.sum()

        entropy = -np.sum(probs * np.log(probs))
        normalized_entropy = entropy / np.log(3.0)

        # Gate rule: if crisis > 0.40 or entropy > 0.85, scale down
        if p_crisis > 0.40:
            scale_factor.iloc[i] = 0.0
        elif normalized_entropy > 0.85:
            scale_factor.iloc[i] = max(0.0, 1.0 - normalized_entropy)
        else:
            scale_factor.iloc[i] = 1.0

    return scale_factor


def run_single_simulation(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    fundings: pd.DataFrame,
    weighting_mode: str = "static",  # "static", "dynamic_raw", "dynamic_shrunk"
    sizing_mode: str = "inverse_vol",  # "inverse_vol", "kelly_raw", "kelly_shrunk", "volume_adj"
    use_entropy_filter: bool = False,
    use_confidence_gate: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float], pd.Series]:
    factors = compute_base_factors(closes, volumes, fundings)

    # 1. Weighting
    if weighting_mode == "static":
        composite = (
            0.30 * factors["mom"]
            + 0.20 * factors["trend"]
            + 0.35 * factors["fund"]
            + 0.15 * factors["vol"]
        )
    elif weighting_mode == "dynamic_raw":
        ic_mom = compute_rolling_ic(factors["mom"], closes, 30).clip(lower=0.0)
        ic_trend = compute_rolling_ic(factors["trend"], closes, 30).clip(lower=0.0)
        ic_fund = compute_rolling_ic(factors["fund"], closes, 30).clip(lower=0.0)
        ic_vol = compute_rolling_ic(factors["vol"], closes, 30).clip(lower=0.0)

        tot_ic = (ic_mom + ic_trend + ic_fund + ic_vol).replace(0, np.nan)
        w_mom = (ic_mom / tot_ic).fillna(0.25)
        w_trend = (ic_trend / tot_ic).fillna(0.25)
        w_fund = (ic_fund / tot_ic).fillna(0.25)
        w_vol = (ic_vol / tot_ic).fillna(0.25)

        composite = (
            factors["mom"].mul(w_mom, axis=0)
            + factors["trend"].mul(w_trend, axis=0)
            + factors["fund"].mul(w_fund, axis=0)
            + factors["vol"].mul(w_vol, axis=0)
        )
    elif weighting_mode == "dynamic_shrunk":
        # Bayesian shrinkage: 0.3 * IC_rolling + 0.7 * IC_prior
        prior_ic = 0.03
        ic_mom = (0.30 * compute_rolling_ic(factors["mom"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_trend = (0.30 * compute_rolling_ic(factors["trend"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_fund = (0.30 * compute_rolling_ic(factors["fund"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_vol = (0.30 * compute_rolling_ic(factors["vol"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)

        tot_ic = ic_mom + ic_trend + ic_fund + ic_vol
        w_mom = ic_mom / tot_ic
        w_trend = ic_trend / tot_ic
        w_fund = ic_fund / tot_ic
        w_vol = ic_vol / tot_ic

        composite = (
            factors["mom"].mul(w_mom, axis=0)
            + factors["trend"].mul(w_trend, axis=0)
            + factors["fund"].mul(w_fund, axis=0)
            + factors["vol"].mul(w_vol, axis=0)
        )
    else:
        raise ValueError(f"Unknown weighting mode: {weighting_mode}")

    # Macro regime gate: BTC > 50d SMA
    btc_sma50 = closes["BTCUSDT"].rolling(50).mean()
    macro_gate = closes["BTCUSDT"] > btc_sma50

    # Top asset selection
    ranks = composite.rank(axis=1, ascending=False)
    selected = ranks <= 1

    # Meta confidence filter (Dub0x3A): require composite z-score >= 0.20
    if use_confidence_gate:
        selected = selected & (composite >= 0.20)

    # 2. Sizing
    realized_vol = closes.pct_change().rolling(20).std() * np.sqrt(365)
    realized_vol = realized_vol.replace(0, np.nan).fillna(0.50)

    if sizing_mode == "inverse_vol":
        raw_weights = selected.astype(float).div(realized_vol)
        sum_raw = raw_weights.sum(axis=1).replace(0, np.nan)
        weights = raw_weights.div(sum_raw, axis=0).fillna(0.0)

    elif sizing_mode == "kelly_raw":
        # Naive Kelly: f* = c * IC_raw * z / sigma
        comp_ic_raw = compute_rolling_ic(composite, closes, 30)  # can be negative or huge
        raw_kelly = 0.25 * comp_ic_raw.to_frame().values * (composite / realized_vol)
        weights = raw_kelly.clip(lower=0.0, upper=1.0)
        weights = weights.mul(selected.astype(float)).fillna(0.0)

    elif sizing_mode == "kelly_shrunk":
        # Shrunk Kelly: f* = clip(c * IC_shrunk * z / sigma, 0, 1)
        comp_ic_raw = compute_rolling_ic(composite, closes, 30)
        comp_ic_shrunk = (0.30 * comp_ic_raw + 0.70 * 0.03).clip(lower=0.01)
        
        raw_kelly = pd.DataFrame(index=closes.index, columns=closes.columns)
        for col in closes.columns:
            # Grinold-Kahn Kelly sizing
            # z is standardized score; when top asset, z > 0
            k_val = 0.50 * comp_ic_shrunk * (composite[col].clip(lower=0.1) / realized_vol[col])
            raw_kelly[col] = k_val.clip(lower=0.0, upper=1.0)
            
        weights = raw_kelly.mul(selected.astype(float)).fillna(0.0)

    elif sizing_mode == "volume_adj":
        # Inverse vol * volume participation factor
        adv20 = volumes.rolling(20).mean()
        vol_ratio = (volumes / adv20.replace(0, np.nan)).fillna(1.0)
        vol_factor = np.sqrt(vol_ratio).clip(0.5, 1.5)

        raw_weights = selected.astype(float).div(realized_vol).mul(vol_factor)
        sum_raw = raw_weights.sum(axis=1).replace(0, np.nan)
        weights = raw_weights.div(sum_raw, axis=0).fillna(0.0)
    else:
        raise ValueError(f"Unknown sizing mode: {sizing_mode}")

    # Enforce macro regime gate
    weights = weights.mul(macro_gate, axis=0).fillna(0.0)

    # Shannon entropy uncertainty filter
    if use_entropy_filter:
        entropy_scale = compute_shannon_entropy_filter(closes)
        weights = weights.mul(entropy_scale, axis=0).fillna(0.0)

    # Apply 8% tolerance band
    buffered = weights.copy()
    curr = np.zeros(weights.shape[1], dtype=np.float64)
    for i in range(len(weights)):
        target = weights.iloc[i].to_numpy()
        if np.any(np.abs(target - curr) >= 0.08):
            curr = target.copy()
        buffered.iloc[i] = curr

    # VectorBT Portfolio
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

    # Split IS and OOS
    is_idx = closes.index < SPLIT_DATE
    oos_idx = closes.index >= SPLIT_DATE

    # VectorBT sub-portfolios for clean metrics
    pf_is = vbt.Portfolio.from_orders(
        close=closes.loc[is_idx],
        size=buffered.loc[is_idx],
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE_RATE,
        freq="1d",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )
    pf_oos = vbt.Portfolio.from_orders(
        close=closes.loc[oos_idx],
        size=buffered.loc[oos_idx],
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE_RATE,
        freq="1d",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )

    metrics_is = {
        "Return": pf_is.total_return(),
        "Sharpe": pf_is.sharpe_ratio(),
        "MaxDD": pf_is.max_drawdown(),
        "Calmar": pf_is.calmar_ratio(),
        "Trades": pf_is.trades.count(),
    }
    metrics_oos = {
        "Return": pf_oos.total_return(),
        "Sharpe": pf_oos.sharpe_ratio(),
        "MaxDD": pf_oos.max_drawdown(),
        "Calmar": pf_oos.calmar_ratio(),
        "Trades": pf_oos.trades.count(),
    }

    return metrics_is, metrics_oos, pf.value()


def main():
    print("Loading data...")
    closes, volumes, fundings = load_daily_data()
    print(f"Data range: {closes.index[0].strftime('%Y-%m-%d')} to {closes.index[-1].strftime('%Y-%m-%d')}")
    print(f"Split Date: {SPLIT_DATE} (IS: 2 years, OOS: 1 year)\n")

    experiments = [
        ("0. Baseline (Static, InvVol)", "static", "inverse_vol", False, False),
        ("1A. Dynamic IC (Raw Unshrunk)", "dynamic_raw", "inverse_vol", False, False),
        ("1B. Dynamic IC (Bayesian Shrunk)", "dynamic_shrunk", "inverse_vol", False, False),
        ("2A. Kelly Sizing (Raw IC)", "static", "kelly_raw", False, False),
        ("2B. Kelly Sizing (Shrunk IC)", "static", "kelly_shrunk", False, False),
        ("3. Volume Sizing (ADV Adj)", "static", "volume_adj", False, False),
        ("4. Shannon Entropy Filter (K=3)", "static", "inverse_vol", True, False),
        ("5. Meta Confidence Gate", "static", "inverse_vol", False, True),
    ]

    results = []
    for name, w_mode, s_mode, ent_filt, conf_gate in experiments:
        print(f"Running: {name} ...")
        m_is, m_oos, _ = run_single_simulation(
            closes=closes,
            volumes=volumes,
            fundings=fundings,
            weighting_mode=w_mode,
            sizing_mode=s_mode,
            use_entropy_filter=ent_filt,
            use_confidence_gate=conf_gate,
        )
        results.append({
            "Experiment": name,
            "IS Return": f"{m_is['Return']:>7.1%}",
            "IS Sharpe": f"{m_is['Sharpe']:>6.3f}",
            "IS MaxDD": f"{m_is['MaxDD']:>7.1%}",
            "OOS Return": f"{m_oos['Return']:>7.1%}",
            "OOS Sharpe": f"{m_oos['Sharpe']:>6.3f}",
            "OOS MaxDD": f"{m_oos['MaxDD']:>7.1%}",
            "OOS Calmar": f"{m_oos['Calmar']:>6.3f}",
            "OOS Trades": f"{m_oos['Trades']:>4d}",
            "raw_oos_sharpe": m_oos["Sharpe"],
            "raw_oos_maxdd": m_oos["MaxDD"],
        })

    df_res = pd.DataFrame(results)
    baseline_oos_sharpe = df_res.loc[0, "raw_oos_sharpe"]
    baseline_oos_maxdd = df_res.loc[0, "raw_oos_maxdd"]

    print("\n" + "=" * 105)
    print("                      ABLATION STUDY SCORECARD: IN-SAMPLE vs OUT-OF-SAMPLE                      ")
    print("=" * 105)
    fmt_cols = ["Experiment", "IS Return", "IS Sharpe", "IS MaxDD", "OOS Return", "OOS Sharpe", "OOS MaxDD", "OOS Calmar", "OOS Trades"]
    print(df_res[fmt_cols].to_string(index=False))
    print("=" * 105)

    print("\nDECISION & ATTRIBUTION ANALYSIS (OOS Delta vs Baseline):")
    for i, row in df_res.iterrows():
        if i == 0:
            continue
        d_sharpe = row["raw_oos_sharpe"] - baseline_oos_sharpe
        d_dd = row["raw_oos_maxdd"] - baseline_oos_maxdd
        passed = (d_sharpe > 0.05) or (d_dd < -0.03 and d_sharpe >= -0.05)
        status = "PASSED (KEEP)" if passed else "FAILED (DISCARD)"
        print(f"- {row['Experiment']}: OOS Sharpe delta={d_sharpe:+.3f}, OOS MaxDD delta={d_dd:+.1%}. -> {status}")


if __name__ == "__main__":
    main()
