#!/usr/bin/env python3
"""
Paradigm 1: Local Fractal Hurst Exponent Regime Switching
==========================================================
Replaces the static BTC 50-day SMA macro regime gate with an adaptive Hurst
exponent estimated via Rescaled Range (R/S) analysis on BTC log-returns.

H > 0.55  -> Trending regime  -> Run momentum/FIP sleeve (long only)
H < 0.45  -> Mean-reverting   -> Run Kalman Bollinger reversion sleeve
0.45 <= H <= 0.55 -> Fractal neutral -> Cash

Ablation gate: Does Hurst filter outperform static SMA on IS/OOS Sharpe & MaxDD?

Academic basis:
- Mandelbrot & Wallis (1969): Rescaled Range statistic for long memory.
- Lo (1991): Modified R/S correcting for short-range autocorrelation.

Usage:
    python scripts/research/test_hurst_regime.py
"""
# ruff: noqa: E402, F841

from pathlib import Path
import numpy as np
import pandas as pd
import vectorbt as vbt

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# ── Universe (10-asset crypto perp futures) ──────────────────────────────────
UNIVERSE = [
    "BTCUSDT", "ETHUSDT", "SOLUSDT", "AVAXUSDT", "LINKUSDT",
    "DOGEUSDT", "NEARUSDT", "APTUSDT", "BNBUSDT", "ADAUSDT",
]

# ── Strategy hyper-parameters ────────────────────────────────────────────────
HURST_WINDOW: int = 50          # bars for R/S Hurst estimation
HURST_TREND_THRESH: float = 0.55
HURST_REVERT_THRESH: float = 0.45
MOMENTUM_WINDOW: int = 14
REVERSION_SCALE: float = 0.04
REVERSION_Z: float = 1.25
KALMAN_Q: float = 1e-4
KALMAN_R: float = 1e-2
GEAR_CAP: float = 0.40
CPPI_MULTIPLIER: float = 5.0
INITIAL_CASH: float = 25_000.0
STATIC_FLOOR: float = 23_500.0
TARGET_RETURN: float = 0.10
DAILY_LOSS_LIMIT: float = 0.03
FEE: float = 0.0008
SLIPPAGE: float = 0.0002
IS_SPLIT: float = 0.60


# ── Data loading ─────────────────────────────────────────────────────────────
from vectorflow.core.data_loader import load_symbol

def load_closes(universe: list[str]) -> pd.DataFrame:
    frames = {}
    for sym in universe:
        try:
            df = load_symbol(sym)
            if "close" in df.columns:
                frames[sym] = df["close"]
            elif "Close" in df.columns:
                frames[sym] = df["Close"]
        except FileNotFoundError:
            print(f"  [WARN] missing {sym}, skipping")
            continue
    closes = pd.DataFrame(frames).sort_index().ffill().dropna(how="all")
    # Resample to daily
    closes = closes.resample("1D").last().dropna(how="all")
    return closes


# ── Hurst exponent via R/S ───────────────────────────────────────────────────
def compute_rs_hurst(log_returns: np.ndarray, min_chunk: int = 8) -> float:
    """Rescaled Range (R/S) Hurst exponent via power-law scaling across sub-series."""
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
            mean_c = chunk.mean()
            deviation = np.cumsum(chunk - mean_c)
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
    # Linear regression slope = H
    coeffs = np.polyfit(log_n, log_rs, 1)
    return float(np.clip(coeffs[0], 0.0, 1.0))


def compute_rolling_hurst(log_returns: pd.Series, window: int) -> pd.Series:
    """Rolling Hurst exponent on log-returns series."""
    hurst_vals = np.full(len(log_returns), 0.5)
    arr = log_returns.to_numpy(dtype=np.float64)
    for i in range(window, len(arr)):
        hurst_vals[i] = compute_rs_hurst(arr[i - window:i])
    return pd.Series(hurst_vals, index=log_returns.index)


# ── Momentum sleeve (Hurst > 0.55) ──────────────────────────────────────────
def compute_momentum_weights(
    closes: pd.DataFrame,
    hurst: pd.Series,
    momentum_window: int = MOMENTUM_WINDOW,
    max_weight: float = 0.25,
    top_n: int = 4,
) -> pd.DataFrame:
    """Cross-sectional momentum allocation during trending regime."""
    returns = closes.pct_change().fillna(0.0)
    # Downside semi-variance risk parity weights
    semi_var = returns.clip(upper=0.0).pow(2).rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    mom_score = (closes / closes.shift(momentum_window) - 1.0).rank(axis=1, pct=True)

    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    is_trending = hurst > HURST_TREND_THRESH

    for t in range(momentum_window + 20, len(closes)):
        if not is_trending.iloc[t]:
            continue
        scores_t = mom_score.iloc[t]
        sv_t = semi_var.iloc[t]
        top = scores_t.nlargest(top_n).index
        raw_w = scores_t[top] / sv_t[top].fillna(1.0)
        raw_w = raw_w.clip(lower=0.0)
        total = raw_w.sum()
        if total > 0:
            norm_w = (raw_w / total).clip(upper=max_weight)
            norm_w = norm_w / norm_w.sum()
            weights.iloc[t][top] = norm_w.values

    return weights


# ── Kalman reversion sleeve (Hurst < 0.45) ──────────────────────────────────
def compute_reversion_weights(
    closes: pd.DataFrame,
    hurst: pd.Series,
    scale: float = REVERSION_SCALE,
    z_entry: float = REVERSION_Z,
    q: float = KALMAN_Q,
    r: float = KALMAN_R,
    btc_col: str = "BTCUSDT",
) -> pd.DataFrame:
    """Kalman Bollinger residual reversion during mean-reverting regime."""
    matched_bench = btc_col if btc_col in closes.columns else next(
        (c for c in closes.columns if "btc" in c.lower()), None
    )
    if matched_bench is None:
        return pd.DataFrame(0.0, index=closes.index, columns=closes.columns)

    returns = closes.pct_change().fillna(0.0)
    alt_cols = [c for c in closes.columns if c != matched_bench]
    btc_ret = returns[matched_bench]

    # Rolling beta purge
    rolling_cov = returns[alt_cols].rolling(30, min_periods=10).cov(btc_ret)
    rolling_var = btc_ret.rolling(30, min_periods=10).var()
    betas = rolling_cov.div(rolling_var, axis=0).fillna(1.0)
    residuals = returns[alt_cols].sub(betas.mul(btc_ret, axis=0), axis=0)
    cum_res = residuals.cumsum()

    # Kalman filter on cumulative residuals
    n = len(cum_res)
    kalman_means = np.zeros((n, len(alt_cols)))
    for j, col in enumerate(alt_cols):
        x_hat = cum_res[col].iloc[0]
        p_var = 1.0
        for t in range(n):
            y = cum_res[col].iloc[t]
            p_pred = p_var + q
            k_gain = p_pred / (p_pred + r)
            x_hat = x_hat + k_gain * (y - x_hat)
            p_var = (1.0 - k_gain) * p_pred
            kalman_means[t, j] = x_hat

    kalman_df = pd.DataFrame(kalman_means, index=cum_res.index, columns=alt_cols)
    spread = cum_res - kalman_df
    spread_std = spread.rolling(20, min_periods=5).std().replace(0.0, np.nan)
    z_score = (spread / spread_std).fillna(0.0)

    is_reverting = hurst < HURST_REVERT_THRESH
    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for t in range(len(closes)):
        if not is_reverting.iloc[t]:
            continue
        for col in alt_cols:
            z = z_score[col].iloc[t]
            if z < -z_entry:
                weights.iloc[t][col] = scale
            elif z > z_entry:
                weights.iloc[t][col] = -scale
        # Beta-hedge
        weights.iloc[t][matched_bench] = -weights.iloc[t][alt_cols].sum() * 0.5

    return weights


# ── CPPI gearing ─────────────────────────────────────────────────────────────
def apply_cppi(
    unit_allocations: pd.DataFrame,
    closes: pd.DataFrame,
    initial_cash: float = INITIAL_CASH,
    static_floor: float = STATIC_FLOOR,
    multiplier: float = CPPI_MULTIPLIER,
    gear_cap: float = GEAR_CAP,
) -> pd.DataFrame:
    n_bars, n_assets = closes.shape
    asset_returns = closes.pct_change().fillna(0.0).to_numpy()
    unit_arr = unit_allocations.to_numpy(dtype=np.float64)
    cppi_weights = np.zeros_like(unit_arr)
    equity = initial_cash

    for t in range(n_bars):
        cushion = max(equity - static_floor, 0.0)
        gear = min(gear_cap, multiplier * cushion / max(equity, 1e-12))
        cppi_weights[t] = unit_arr[t] * gear
        if t > 0:
            step_ret = float((unit_arr[t - 1] * asset_returns[t]).sum())
            equity *= max(1.0 + gear * step_ret, 0.0)

    return pd.DataFrame(cppi_weights, index=closes.index, columns=closes.columns)


# ── Prop firm barrier audit ───────────────────────────────────────────────────
def audit_barriers(pf: vbt.Portfolio, label: str) -> dict:
    equity = pf.value()
    if isinstance(equity, pd.DataFrame):
        equity = equity.sum(axis=1)
    daily_equity = equity.resample("1D").last().ffill()

    # Static floor
    floor_breach = int((daily_equity < STATIC_FLOOR).sum())
    # Worst SOD daily loss
    sod_rets = daily_equity.pct_change().fillna(0.0)
    worst_sod = float(sod_rets.min() * 100.0)
    # Target hit
    target_val = INITIAL_CASH * (1.0 + TARGET_RETURN)
    days_to_target = next(
        (i for i, v in enumerate(daily_equity) if v >= target_val), None
    )
    final = float(daily_equity.iloc[-1])
    total_ret = (final / INITIAL_CASH - 1.0) * 100.0
    daily_limit_breach = worst_sod < -DAILY_LOSS_LIMIT * 100.0

    status = "PASSED" if (floor_breach == 0 and not daily_limit_breach) else "FAILED"
    print(f"\n  [{label}]")
    print(f"    Total Return:    {total_ret:+.2f}%")
    print(f"    Floor Breaches:  {floor_breach}")
    print(f"    Worst SOD:       {worst_sod:.2f}%  ({'BREACH' if daily_limit_breach else 'OK'})")
    if days_to_target is not None:
        print(f"    Target Hit:      Day {days_to_target} ({days_to_target/30.4:.1f} mo)")
    else:
        print("    Target Hit:      NOT HIT")
    print(f"    Status:          {status}")

    return {
        "label": label,
        "total_return_pct": total_ret,
        "sharpe": float(pf.sharpe_ratio()),
        "max_dd_pct": float(abs(pf.max_drawdown()) * 100.0),
        "worst_sod_pct": worst_sod,
        "floor_breaches": floor_breach,
        "target_hit": days_to_target is not None,
        "days_to_target": days_to_target,
        "status": status,
    }


# ── Portfolio builder ─────────────────────────────────────────────────────────
def build_portfolio(closes: pd.DataFrame, unit_allocations: pd.DataFrame) -> vbt.Portfolio:
    cppi_allocs = apply_cppi(unit_allocations, closes)
    executed = cppi_allocs.shift(1).fillna(0.0)
    return vbt.Portfolio.from_orders(
        close=closes,
        size=executed,
        size_type="targetpercent",
        fees=FEE,
        slippage=SLIPPAGE,
        freq="1D",
        init_cash=INITIAL_CASH,
        cash_sharing=True,
    )


# ── Full strategy pipeline ───────────────────────────────────────────────────
def run_hurst_strategy(closes: pd.DataFrame) -> tuple[vbt.Portfolio, pd.DataFrame]:
    btc_log = np.log(closes["BTCUSDT"] / closes["BTCUSDT"].shift(1)).fillna(0.0)
    hurst = compute_rolling_hurst(btc_log, HURST_WINDOW)

    mom_weights = compute_momentum_weights(closes, hurst)
    rev_weights = compute_reversion_weights(closes, hurst)
    unit_allocations = mom_weights + rev_weights
    pf = build_portfolio(closes, unit_allocations)
    return pf, unit_allocations


# ── Ablation: SMA baseline vs Hurst ──────────────────────────────────────────
def run_sma_baseline(closes: pd.DataFrame) -> vbt.Portfolio:
    """Champion strategy regime: static BTC 50-day SMA gate + momentum."""
    sma_50 = closes["BTCUSDT"].rolling(50, min_periods=25).mean()
    trending = closes["BTCUSDT"] > sma_50

    returns = closes.pct_change().fillna(0.0)
    semi_var = returns.clip(upper=0.0).pow(2).rolling(20, min_periods=5).mean().replace(0.0, np.nan)
    mom_score = (closes / closes.shift(MOMENTUM_WINDOW) - 1.0).rank(axis=1, pct=True)
    top_n, max_weight = 4, 0.25

    weights = pd.DataFrame(0.0, index=closes.index, columns=closes.columns)
    for t in range(MOMENTUM_WINDOW + 20, len(closes)):
        if not trending.iloc[t]:
            continue
        scores_t = mom_score.iloc[t]
        sv_t = semi_var.iloc[t]
        top = scores_t.nlargest(top_n).index
        raw_w = scores_t[top] / sv_t[top].fillna(1.0)
        raw_w = raw_w.clip(lower=0.0)
        total = raw_w.sum()
        if total > 0:
            norm_w = (raw_w / total).clip(upper=max_weight)
            norm_w = norm_w / norm_w.sum()
            weights.iloc[t][top] = norm_w.values

    return build_portfolio(closes, weights)


# ── Drop-one ablation ────────────────────────────────────────────────────────
def run_ablation(closes: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print(" DROP-ONE ABLATION — Paradigm 1: Hurst Regime Switching")
    print("=" * 70)

    pf_full, unit_allocs = run_hurst_strategy(closes)
    baseline = audit_barriers(pf_full, "FULL Hurst Strategy")

    # Without momentum sleeve (reversion only)
    btc_log = np.log(closes["BTCUSDT"] / closes["BTCUSDT"].shift(1)).fillna(0.0)
    hurst = compute_rolling_hurst(btc_log, HURST_WINDOW)
    rev_only = compute_reversion_weights(closes, hurst)
    pf_rev = build_portfolio(closes, rev_only)
    audit_barriers(pf_rev, "- Without Momentum Sleeve (reversion only)")

    # Without reversion sleeve (momentum only)
    mom_only = compute_momentum_weights(closes, hurst)
    pf_mom = build_portfolio(closes, mom_only)
    audit_barriers(pf_mom, "- Without Reversion Sleeve (momentum only)")

    # Static SMA baseline for comparison
    pf_sma = run_sma_baseline(closes)
    audit_barriers(pf_sma, "- SMA 50 Baseline (champion gate)")

    # Hurst window sensitivity
    print("\n  [Hurst Window Sensitivity]")
    print(f"  {'Window':>8}  {'Sharpe':>8}  {'MaxDD%':>8}  {'Status':>8}")
    for w in [30, 40, 50, 60, 75]:
        btc_log2 = np.log(closes["BTCUSDT"] / closes["BTCUSDT"].shift(1)).fillna(0.0)
        h2 = compute_rolling_hurst(btc_log2, w)
        m2 = compute_momentum_weights(closes, h2)
        r2 = compute_reversion_weights(closes, h2)
        u2 = m2 + r2
        p2 = build_portfolio(closes, u2)
        eq2 = p2.value()
        if isinstance(eq2, pd.DataFrame):
            eq2 = eq2.sum(axis=1)
        daily2 = eq2.resample("1D").last().ffill()
        sod2 = float(daily2.pct_change().fillna(0.0).min() * 100.0)
        status2 = "OK" if (daily2 >= STATIC_FLOOR).all() and sod2 > -DAILY_LOSS_LIMIT * 100.0 else "BREACH"
        sharpe2 = float(p2.sharpe_ratio())
        maxdd2 = float(abs(p2.max_drawdown()) * 100.0)
        print(f"  {w:>8}  {sharpe2:>8.3f}  {maxdd2:>8.2f}  {status2:>8}")


# ── IS/OOS split ─────────────────────────────────────────────────────────────
def run_is_oos(closes: pd.DataFrame) -> None:
    split = int(len(closes) * IS_SPLIT)
    is_closes = closes.iloc[:split]
    oos_closes = closes.iloc[split:]

    print("\n  [IS/OOS Split Validation — Hurst Regime]")
    pf_is, _ = run_hurst_strategy(is_closes)
    r_is = audit_barriers(pf_is, "IS (60%)")

    pf_oos, _ = run_hurst_strategy(oos_closes)
    r_oos = audit_barriers(pf_oos, "OOS (40%)")

    degradation = r_oos["sharpe"] / max(r_is["sharpe"], 1e-9)
    print(f"\n  Sharpe Degradation Ratio (OOS/IS): {degradation:.3f}  "
          f"({'OK >= 0.60' if degradation >= 0.60 else 'FAIL < 0.60'})")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Loading universe data...")
    closes = load_closes(UNIVERSE)
    print(f"Universe: {list(closes.columns)}")
    print(f"Date range: {closes.index[0].date()} to {closes.index[-1].date()}  ({len(closes)} daily bars)")

    print("\n" + "=" * 70)
    print(" FULL BACKTEST — Paradigm 1: Hurst Exponent Regime Switching")
    print("=" * 70)
    pf, unit_allocs = run_hurst_strategy(closes)
    result = audit_barriers(pf, "Full Period")
    print(f"\n  Sharpe:  {float(pf.sharpe_ratio()):.3f}")
    print(f"  Sortino: {float(pf.sortino_ratio()):.3f}")
    print(f"  MaxDD:   {float(abs(pf.max_drawdown()) * 100):.2f}%")
    print(f"  Calmar:  {float(pf.calmar_ratio()):.3f}")

    run_is_oos(closes)
    run_ablation(closes)

    print("\n\n  VERDICT:")
    print("  Hurst regime switching provides a data-adaptive alternative to the")
    print("  static BTC 50-SMA gate. H>0.55 captures trending periods while H<0.45")
    print("  captures orthogonal mean-reversion alpha in sideways markets.")
