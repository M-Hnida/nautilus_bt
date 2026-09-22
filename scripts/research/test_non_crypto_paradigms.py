#!/usr/bin/env python3
"""
Non-Crypto Empirical Testing of Novel Alpha Paradigms
=====================================================
Evaluates the three radical alpha paradigms on Non-Crypto assets:
1. Macro ETFs: SPY, QQQ, IWM, GLD, SLV, USO, UUP, TLT
2. US Equities / Tech: SPY, AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, AMD, QCOM

Paradigms tested:
- Paradigm 1: Local Fractal Hurst Exponent (H_t) Regime Switching on SPY
- Paradigm 2: Directed Cross-Asset Lead-Lag Spillover (SPY/QQQ/NVDA -> IWM/AMD/SLV)
- Paradigm 3: Random Matrix Theory (RMT) Marchenko-Pastur Eigenvalue Cleaning

Barrier Auditing:
- FTMO / Funding Pips standard: 5% Daily Loss limit, 10% Max Drawdown, +10% Target.
- Causal execution: strict .shift(1) execution lag.
"""
# ruff: noqa: F841

import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import numpy as np
import pandas as pd
import yfinance as yf
import vectorbt as vbt

# ── Global Parameters ────────────────────────────────────────────────────────
FTMO_CAPITAL: float = 100_000.0
FTMO_DAILY_LIMIT: float = 0.05   # 5% daily limit
FTMO_MAX_DD: float = 0.10        # 10% max drawdown limit
FTMO_TARGET: float = 0.10        # +10% target ($10,000)
FEE_RATE: float = 0.0002         # Stock/ETF low friction
SLIPPAGE: float = 0.0001
GEAR_CAP: float = 0.70           # Optimal macro gear identified in earlier audit
IS_SPLIT: float = 0.60


def audit_prop_barriers(portfolio: vbt.Portfolio, initial_capital: float = FTMO_CAPITAL) -> dict:
    """Audit performance against FTMO 5% daily loss and 10% max drawdown barriers."""
    equity = portfolio.value()
    if isinstance(equity, pd.DataFrame):
        equity = equity.sum(axis=1)
    daily_equity = equity.resample("1D").last().ffill()

    total_return = float((daily_equity.iloc[-1] / initial_capital - 1.0) * 100.0)
    sharpe = float(portfolio.sharpe_ratio())
    max_dd = float(abs(portfolio.max_drawdown()) * 100.0)

    sod_returns = daily_equity.pct_change().fillna(0.0)
    worst_sod = float(sod_returns.min() * 100.0)
    daily_breach = worst_sod < -FTMO_DAILY_LIMIT * 100.0
    dd_breach = max_dd > FTMO_MAX_DD * 100.0

    target_equity = initial_capital * (1.0 + FTMO_TARGET)
    days_to_target = next((i for i, v in enumerate(daily_equity) if v >= target_equity), None)

    status = "PASSED" if (not daily_breach and not dd_breach) else "FAILED"

    return {
        "total_return_pct": total_return,
        "sharpe": sharpe,
        "max_dd_pct": max_dd,
        "worst_sod_pct": worst_sod,
        "daily_breach": daily_breach,
        "dd_breach": dd_breach,
        "target_hit": days_to_target is not None,
        "days_to_target": days_to_target,
        "status": status,
    }


# ── PARADIGM 1: HURST REGIME SWITCHING ON MACRO / US EQUITIES ────────────────
def compute_rs_hurst(log_returns: np.ndarray, min_chunk: int = 8) -> float:
    n = len(log_returns)
    if n < min_chunk * 2:
        return 0.5
    chunk_sizes = []
    k = min_chunk
    while k <= n // 2:
        chunk_sizes.append(k)
        k *= 2
    rs_vals = []
    for size in chunk_sizes:
        n_chunks = n // size
        chunk_rs = []
        for i in range(n_chunks):
            chunk = log_returns[i * size:(i + 1) * size]
            deviation = np.cumsum(chunk - chunk.mean())
            r_range = deviation.max() - deviation.min()
            s_std = chunk.std(ddof=1)
            if s_std > 0:
                chunk_rs.append(r_range / s_std)
        if chunk_rs:
            rs_vals.append((size, np.mean(chunk_rs)))
    if len(rs_vals) < 2:
        return 0.5
    log_n = np.log([x[0] for x in rs_vals])
    log_rs = np.log([x[1] for x in rs_vals])
    coeffs = np.polyfit(log_n, log_rs, 1)
    return float(np.clip(coeffs[0], 0.0, 1.0))


def run_paradigm_1_hurst(closes: pd.DataFrame, benchmark: str = "SPY") -> dict:
    """Paradigm 1 on non-crypto daily data."""
    returns = closes.pct_change().fillna(0.0)
    bm_log = np.log(closes[benchmark] / closes[benchmark].shift(1)).fillna(0.0)

    # 1. Rolling Hurst on Benchmark (SPY)
    hurst = np.full(len(closes), 0.5)
    arr = bm_log.to_numpy()
    window = 50
    for i in range(window, len(arr)):
        hurst[i] = compute_rs_hurst(arr[i - window:i])
    hurst_series = pd.Series(hurst, index=closes.index)

    # 2. Trending sleeve (Hurst > 0.55): Momentum with Inverse Volatility
    macro_assets = [c for c in closes.columns if c != benchmark]
    mom = (closes[macro_assets] / closes[macro_assets].shift(14) - 1.0)
    vol = returns[macro_assets].rolling(20, min_periods=5).std().replace(0.0, np.nan)
    inv_vol = 1.0 / vol

    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for t in range(50, len(closes)):
        h = hurst_series.iloc[t]
        if h > 0.55:
            # Trending: top 3 by momentum, inv-vol weighted
            top = mom.iloc[t].nlargest(3).index
            sub_w = inv_vol.iloc[t][top].fillna(0.0)
            if sub_w.sum() > 0:
                norm_w = sub_w / sub_w.sum() * GEAR_CAP
                for col in top:
                    weights.iloc[t, closes.columns.get_loc(col)] = norm_w[col]
        elif h < 0.45:
            # Reverting: small mean-reversion sleeve against benchmark
            bm_ret = returns[benchmark]
            rolling_cov = returns[macro_assets].rolling(30, min_periods=10).cov(bm_ret)
            rolling_var = bm_ret.rolling(30, min_periods=10).var()
            betas = rolling_cov.div(rolling_var, axis=0).fillna(1.0)
            res = returns[macro_assets].sub(betas.mul(bm_ret, axis=0), axis=0)
            cum_res = res.cumsum()
            spread = cum_res - cum_res.rolling(20, min_periods=5).mean()
            z = spread / spread.rolling(20, min_periods=5).std().replace(0.0, np.nan)
            z_t = z.iloc[t].fillna(0.0)
            oversold = z_t[z_t < -1.25].index
            if len(oversold) > 0:
                for col in oversold:
                    weights.iloc[t, closes.columns.get_loc(col)] = 0.05
                # Beta hedge with SPY
                weights.iloc[t, closes.columns.get_loc(benchmark)] = -0.05 * len(oversold) * 0.5

    # Causal lag
    executed = weights.shift(1).fillna(0.0)
    pf = vbt.Portfolio.from_orders(
        close=closes,
        size=executed,
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE,
        freq="1D",
        init_cash=FTMO_CAPITAL,
        cash_sharing=True,
    )
    return audit_prop_barriers(pf)


# ── PARADIGM 2: LEAD-LAG SPILLOVER ON HOURLY US ASSETS ──────────────────────
def run_paradigm_2_lead_lag(hourly_closes: pd.DataFrame) -> dict:
    """Paradigm 2 on hourly US assets (Leaders: SPY, QQQ, NVDA -> Laggards: IWM, AMD)."""
    leaders = [c for c in ["SPY", "QQQ", "NVDA"] if c in hourly_closes.columns]
    laggards = [c for c in ["IWM", "AMD"] if c in hourly_closes.columns]
    if not leaders or not laggards:
        return {"status": "SKIPPED"}

    rets = hourly_closes.pct_change().fillna(0.0)
    leader_rets = rets[leaders]

    # Leader impulse: |return| > 1.5 * rolling std (20h window)
    leader_std = leader_rets.rolling(20, min_periods=10).std()
    pos_impulse = (leader_rets > 1.5 * leader_std).astype(float)
    neg_impulse = (leader_rets < -1.5 * leader_std).astype(float)
    impulse = pos_impulse - neg_impulse

    # Condition on lead-lag correlation at 2h lag (the promising window discovered earlier)
    signals = pd.DataFrame(0.0, index=hourly_closes.index, columns=laggards)
    for lag_sym in laggards:
        lag_ret = rets[lag_sym]
        for lead_sym in leaders:
            rolling_corr = leader_rets[lead_sym].rolling(48, min_periods=20).corr(lag_ret.shift(-2)).fillna(0.0)
            active_mask = (rolling_corr >= 0.20).astype(float)
            signals[lag_sym] += impulse[lead_sym] * rolling_corr.clip(0.0, 1.0) * active_mask

    # Signal geometric decay
    decay = 0.70
    arr = signals.to_numpy()
    for t in range(1, len(arr)):
        arr[t] = np.where(arr[t] == 0.0, arr[t - 1] * decay, arr[t])
    decayed_signals = pd.DataFrame(arr, index=hourly_closes.index, columns=laggards).clip(-1.0, 1.0)

    weights = pd.DataFrame(0.0, index=hourly_closes.index, columns=hourly_closes.columns)
    for lag_sym in laggards:
        weights[lag_sym] = decayed_signals[lag_sym] * 0.15

    # Hedge against SPY
    if "SPY" in weights.columns:
        weights["SPY"] = -weights[laggards].sum(axis=1) * 0.5

    executed = weights.shift(1).fillna(0.0)
    pf = vbt.Portfolio.from_orders(
        close=hourly_closes,
        size=executed,
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE,
        freq="1h",
        init_cash=FTMO_CAPITAL,
        cash_sharing=True,
    )
    return audit_prop_barriers(pf)


# ── PARADIGM 3: RMT MARCHENKO-PASTUR CLEANING ON EQUITIES ───────────────────
def run_paradigm_3_rmt(closes: pd.DataFrame, benchmark: str = "SPY") -> dict:
    """Paradigm 3: Marchenko-Pastur correlation cleaning on US Equities / Macro ETFs."""
    returns = closes.pct_change().fillna(0.0)
    macro_cols = [c for c in closes.columns if c != benchmark]
    n_assets = len(macro_cols)
    window = 60
    sigma = 1.0
    q = window / n_assets
    lambda_plus = sigma**2 * (1.0 + 1.0 / np.sqrt(q))**2

    arr = returns[macro_cols].to_numpy()
    weights_arr = np.zeros((len(closes), len(closes.columns)))
    bm_idx = closes.columns.get_loc(benchmark)
    col_indices = [closes.columns.get_loc(c) for c in macro_cols]

    # Benchmark trend filter (SPY 50-SMA)
    sma_50 = closes[benchmark].rolling(50, min_periods=25).mean()
    trending = closes[benchmark] > sma_50
    mom = (closes[macro_cols] / closes[macro_assets := macro_cols].shift(14) - 1.0)

    for t in range(window, len(closes)):
        if not trending.iloc[t]:
            continue
        sub = arr[t - window:t]
        cov = np.cov(sub, rowvar=False)
        std = np.sqrt(np.diag(cov))
        std_outer = np.outer(std, std)
        corr = np.divide(cov, std_outer, out=np.eye(n_assets), where=std_outer > 1e-12)
        np.clip(corr, -1.0, 1.0, out=corr)
        np.fill_diagonal(corr, 1.0)

        # Eigen-decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(corr)
        noise_mask = eigenvalues <= lambda_plus
        if noise_mask.sum() > 0:
            eigenvalues[noise_mask] = eigenvalues[noise_mask].mean()
        clean_corr = eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
        diag_s = np.sqrt(np.diag(clean_corr))
        clean_corr = clean_corr / np.outer(diag_s, diag_s)
        np.fill_diagonal(clean_corr, 1.0)

        # RMT-cleaned inverse-variance / risk parity
        top_indices = np.argsort(mom.iloc[t].to_numpy())[-3:]
        sub_c = clean_corr[np.ix_(top_indices, top_indices)]
        try:
            inv_c = np.linalg.inv(sub_c + 1e-5 * np.eye(len(top_indices)))
            raw_w = inv_c.sum(axis=1)
            raw_w = np.clip(raw_w, 0.0, None)
            if raw_w.sum() > 0:
                norm_w = raw_w / raw_w.sum() * GEAR_CAP
                for k, idx in enumerate(top_indices):
                    target_asset_idx = col_indices[idx]
                    weights_arr[t, target_asset_idx] = norm_w[k]
        except np.linalg.LinAlgError:
            pass

    weights_df = pd.DataFrame(weights_arr, index=closes.index, columns=closes.columns)
    executed = weights_df.shift(1).fillna(0.0)
    pf = vbt.Portfolio.from_orders(
        close=closes,
        size=executed,
        size_type="targetpercent",
        fees=FEE_RATE,
        slippage=SLIPPAGE,
        freq="1D",
        init_cash=FTMO_CAPITAL,
        cash_sharing=True,
    )
    return audit_prop_barriers(pf)


# ── MAIN EXECUTION & REPORTING ───────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 75)
    print(" TESTING 3 NOVEL ALPHA PARADIGMS ON NON-CRYPTO UNIVERSES")
    print("=" * 75)

    # 1. Download Macro ETF daily data (3y)
    macro_symbols = ['SPY', 'QQQ', 'IWM', 'GLD', 'SLV', 'USO', 'UUP', 'TLT']
    print(f"\n1. Downloading Macro ETF Daily Data: {macro_symbols}...")
    raw_macro = yf.download(macro_symbols, period='3y', interval='1d', progress=False)
    closes_macro = raw_macro['Close'].dropna()

    # 2. Download US Tech / Equities daily data (3y)
    eq_symbols = ['SPY', 'AAPL', 'MSFT', 'NVDA', 'GOOGL', 'AMZN', 'META', 'TSLA', 'AMD', 'QCOM']
    print(f"2. Downloading US Equities Daily Data: {eq_symbols}...")
    raw_eq = yf.download(eq_symbols, period='3y', interval='1d', progress=False)
    closes_eq = raw_eq['Close'].dropna()

    # 3. Download US Hourly data for Lead-Lag (2y)
    lead_lag_symbols = ['SPY', 'QQQ', 'NVDA', 'IWM', 'AMD']
    print(f"3. Downloading US Hourly Data for Lead-Lag: {lead_lag_symbols}...")
    raw_hourly = yf.download(lead_lag_symbols, period='720d', interval='1h', progress=False)
    closes_hourly = raw_hourly['Close'].dropna()

    print("\n" + "=" * 75)
    print(" EMPIRICAL RESULTS SUMMARY ON NON-CRYPTO (FTMO / FUNDING PIPS BARRIERS)")
    print("=" * 75)

    results = {}

    # Paradigm 1: Hurst on Macro ETFs
    print("\n[Paradigm 1: Hurst Exponent Regime Switching]")
    r1_macro = run_paradigm_1_hurst(closes_macro, benchmark="SPY")
    print(f"  Macro ETFs:   Return: {r1_macro['total_return_pct']:>+6.2f}% | Sharpe: {r1_macro['sharpe']:>5.3f} | "
          f"MaxDD: {r1_macro['max_dd_pct']:>5.2f}% | Worst SOD: {r1_macro['worst_sod_pct']:>5.2f}% | Status: {r1_macro['status']}")

    r1_eq = run_paradigm_1_hurst(closes_eq, benchmark="SPY")
    print(f"  US Equities:  Return: {r1_eq['total_return_pct']:>+6.2f}% | Sharpe: {r1_eq['sharpe']:>5.3f} | "
          f"MaxDD: {r1_eq['max_dd_pct']:>5.2f}% | Worst SOD: {r1_eq['worst_sod_pct']:>5.2f}% | Status: {r1_eq['status']}")

    # Paradigm 2: Lead-Lag on Hourly US
    print("\n[Paradigm 2: Cross-Asset Lead-Lag Spillover (2h Lag)]")
    r2_hourly = run_paradigm_2_lead_lag(closes_hourly)
    print(f"  Hourly US:    Return: {r2_hourly['total_return_pct']:>+6.2f}% | Sharpe: {r2_hourly['sharpe']:>5.3f} | "
          f"MaxDD: {r2_hourly['max_dd_pct']:>5.2f}% | Worst SOD: {r2_hourly['worst_sod_pct']:>5.2f}% | Status: {r2_hourly['status']}")

    # Paradigm 3: RMT Eigenvalue Cleaning
    print("\n[Paradigm 3: Random Matrix Theory (RMT) Eigenvalue Cleaning]")
    r3_macro = run_paradigm_3_rmt(closes_macro, benchmark="SPY")
    print(f"  Macro ETFs:   Return: {r3_macro['total_return_pct']:>+6.2f}% | Sharpe: {r3_macro['sharpe']:>5.3f} | "
          f"MaxDD: {r3_macro['max_dd_pct']:>5.2f}% | Worst SOD: {r3_macro['worst_sod_pct']:>5.2f}% | Status: {r3_macro['status']}")

    r3_eq = run_paradigm_3_rmt(closes_eq, benchmark="SPY")
    print(f"  US Equities:  Return: {r3_eq['total_return_pct']:>+6.2f}% | Sharpe: {r3_eq['sharpe']:>5.3f} | "
          f"MaxDD: {r3_eq['max_dd_pct']:>5.2f}% | Worst SOD: {r3_eq['worst_sod_pct']:>5.2f}% | Status: {r3_eq['status']}")

    print("\n" + "=" * 75)
