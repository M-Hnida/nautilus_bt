#!/usr/bin/env python3
"""
Refined Ablation Study:
1. Volume Sizing as Cash Throttle (Exposure = clip(V / ADV, 0.5, 1.0))
2. Shannon Entropy Filter with 7-day EMA Smoothing (Hysteresis to prevent churn)
3. Kelly as Portfolio Exposure Scaler (Risk budget scaled by shrunk IC / vol)
4. Dynamic IC (Bayesian Shrunk) + Meta Confidence Gate Combination
"""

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


def load_daily_data():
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


def compute_base_factors(closes, volumes, fundings):
    ret_fast = closes.pct_change(5)
    ret_slow = closes.pct_change(15)
    mom = 0.5 * ret_fast + 0.5 * ret_slow
    ma20 = closes.rolling(20).mean()
    trend = (closes - ma20) / ma20.replace(0, np.nan)
    fund = -fundings.rolling(3).mean()
    vol_vol = volumes.pct_change().rolling(10).std()

    return {
        "mom": cross_sectional_zscore(mom),
        "trend": cross_sectional_zscore(trend),
        "fund": cross_sectional_zscore(fund),
        "vol": cross_sectional_zscore(vol_vol),
    }


def compute_rolling_ic(factor_df: pd.DataFrame, closes: pd.DataFrame, window: int = 30) -> pd.Series:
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


def run_experiment(closes, volumes, fundings, config):
    factors = compute_base_factors(closes, volumes, fundings)

    # 1. Composite Alpha
    if config.get("use_dynamic_shrunk_ic", False):
        prior_ic = 0.03
        ic_mom = (0.30 * compute_rolling_ic(factors["mom"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_trend = (0.30 * compute_rolling_ic(factors["trend"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_fund = (0.30 * compute_rolling_ic(factors["fund"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)
        ic_vol = (0.30 * compute_rolling_ic(factors["vol"], closes, 30) + 0.70 * prior_ic).clip(lower=0.005)

        tot_ic = ic_mom + ic_trend + ic_fund + ic_vol
        composite = (
            factors["mom"].mul(ic_mom / tot_ic, axis=0)
            + factors["trend"].mul(ic_trend / tot_ic, axis=0)
            + factors["fund"].mul(ic_fund / tot_ic, axis=0)
            + factors["vol"].mul(ic_vol / tot_ic, axis=0)
        )
    else:
        composite = (
            0.30 * factors["mom"]
            + 0.20 * factors["trend"]
            + 0.35 * factors["fund"]
            + 0.15 * factors["vol"]
        )

    # Macro regime: BTC > 50d SMA
    btc_sma50 = closes["BTCUSDT"].rolling(50).mean()
    macro_gate = closes["BTCUSDT"] > btc_sma50

    # Top asset selection
    ranks = composite.rank(axis=1, ascending=False)
    selected = ranks <= 1

    # Meta Confidence Gate
    if config.get("use_confidence_gate", False):
        selected = selected & (composite >= config.get("min_composite_score", 0.20))

    # Base allocation: 100% of risk allocation to top asset
    base_weights = selected.astype(float)

    # Volume Liquidity Throttle: scale cash if asset volume < 20d ADV
    if config.get("use_volume_throttle", False):
        adv20 = volumes.rolling(20).mean()
        vol_ratio = (volumes / adv20.replace(0, np.nan)).fillna(1.0)
        # Sizing multiplier: if volume drops below 70% of ADV, cut exposure
        vol_throttle = (vol_ratio / 0.70).clip(0.4, 1.0)
        base_weights = base_weights.mul(vol_throttle)

    # Kelly Sizing as Risk Multiplier:
    # Scale allocation between [0.5, 1.0] proportional to signal conviction / volatility
    if config.get("use_kelly_scaler", False):
        realized_vol = closes.pct_change().rolling(20).std() * np.sqrt(365)
        realized_vol = realized_vol.replace(0, np.nan).fillna(0.50)
        # Expected return per unit vol: z / vol normalized around median crypto Sharpe ~ 1.5
        conviction_ratio = (composite.clip(lower=0.2) / realized_vol) / 2.0
        kelly_scale = conviction_ratio.clip(0.5, 1.0)
        base_weights = base_weights.mul(kelly_scale)

    # Shannon Entropy Filter with 7-day EMA Smoothing (hysteresis to prevent whipsaw)
    if config.get("use_smoothed_entropy", False):
        btc = closes["BTCUSDT"]
        ret_50 = btc.pct_change(50)
        ret_20 = btc.pct_change(20)
        vol_20 = btc.pct_change().rolling(20).std()
        rolling_med_vol = vol_20.rolling(180).median()
        rolling_high_vol = vol_20.rolling(180).quantile(0.85)

        scale_factor = pd.Series(1.0, index=btc.index)
        window = 60
        for i in range(window, len(btc)):
            w_ret50 = ret_50.iloc[i - window : i]
            w_ret20 = ret_20.iloc[i - window : i]
            w_vol20 = vol_20.iloc[i - window : i]
            w_med = rolling_med_vol.iloc[i - window : i]
            w_high = rolling_high_vol.iloc[i - window : i]

            is_crisis = (w_ret20 < -1.5 * w_vol20) | (w_vol20 > w_high)
            is_bull = (w_ret50 > 0) & (w_vol20 < w_med) & (~is_crisis)
            is_highvol = (~is_bull) & (~is_crisis)

            probs = np.array([is_bull.mean(), is_highvol.mean(), is_crisis.mean()]) + 1e-6
            probs /= probs.sum()

            entropy = -np.sum(probs * np.log(probs))
            norm_entropy = entropy / np.log(3.0)

            if is_crisis.mean() > 0.40:
                scale_factor.iloc[i] = 0.0
            elif norm_entropy > 0.85:
                scale_factor.iloc[i] = max(0.0, 1.0 - norm_entropy)
            else:
                scale_factor.iloc[i] = 1.0

        # Smooth with 7-day EMA to prevent churn!
        smoothed_scale = scale_factor.ewm(span=7).mean()
        base_weights = base_weights.mul(smoothed_scale, axis=0)

    # Macro regime gate
    final_weights = base_weights.mul(macro_gate, axis=0).fillna(0.0)

    # 8% tolerance band
    buffered = final_weights.copy()
    curr = np.zeros(final_weights.shape[1], dtype=np.float64)
    for i in range(len(final_weights)):
        target = final_weights.iloc[i].to_numpy()
        if np.any(np.abs(target - curr) >= 0.08):
            curr = target.copy()
        buffered.iloc[i] = curr

    # IS and OOS portfolios
    is_idx = closes.index < SPLIT_DATE
    oos_idx = closes.index >= SPLIT_DATE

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

    return {
        "IS Return": pf_is.total_return(),
        "IS Sharpe": pf_is.sharpe_ratio(),
        "IS MaxDD": pf_is.max_drawdown(),
        "OOS Return": pf_oos.total_return(),
        "OOS Sharpe": pf_oos.sharpe_ratio(),
        "OOS MaxDD": pf_oos.max_drawdown(),
        "OOS Calmar": pf_oos.calmar_ratio(),
        "OOS Trades": pf_oos.trades.count(),
    }


def main():
    closes, volumes, fundings = load_daily_data()

    experiments = {
        "Baseline": {},
        "Dynamic Shrunk IC": {"use_dynamic_shrunk_ic": True},
        "Meta Confidence Gate": {"use_confidence_gate": True, "min_composite_score": 0.20},
        "Volume Cash Throttle": {"use_volume_throttle": True},
        "Smoothed Shannon Entropy": {"use_smoothed_entropy": True},
        "Kelly Sizing Scaler": {"use_kelly_scaler": True},
        "Ensemble (Dynamic IC + Meta Gate)": {
            "use_dynamic_shrunk_ic": True,
            "use_confidence_gate": True,
            "min_composite_score": 0.20,
        },
        "Ensemble (Dynamic IC + Meta Gate + Volume Throttle)": {
            "use_dynamic_shrunk_ic": True,
            "use_confidence_gate": True,
            "min_composite_score": 0.20,
            "use_volume_throttle": True,
        },
    }

    results = []
    for name, cfg in experiments.items():
        m = run_experiment(closes, volumes, fundings, cfg)
        results.append({
            "Experiment": name,
            "IS Return": f"{m['IS Return']:>7.1%}",
            "IS Sharpe": f"{m['IS Sharpe']:>6.3f}",
            "IS MaxDD": f"{m['IS MaxDD']:>7.1%}",
            "OOS Return": f"{m['OOS Return']:>7.1%}",
            "OOS Sharpe": f"{m['OOS Sharpe']:>6.3f}",
            "OOS MaxDD": f"{m['OOS MaxDD']:>7.1%}",
            "OOS Calmar": f"{m['OOS Calmar']:>6.3f}",
            "OOS Trades": f"{m['OOS Trades']:>4d}",
            "raw_oos_sharpe": m["OOS Sharpe"],
            "raw_oos_return": m["OOS Return"],
            "raw_oos_maxdd": m["OOS MaxDD"],
        })

    df = pd.DataFrame(results)
    print("\n" + "=" * 115)
    print("                      REFINED ABLATION STUDY: OOS METRIC SCORECARD                      ")
    print("=" * 115)
    cols = ["Experiment", "IS Return", "IS Sharpe", "IS MaxDD", "OOS Return", "OOS Sharpe", "OOS MaxDD", "OOS Calmar", "OOS Trades"]
    print(df[cols].to_string(index=False))
    print("=" * 115)


if __name__ == "__main__":
    main()
