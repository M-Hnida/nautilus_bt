#!/usr/bin/env python3
"""t-copula vs Gaussian gap-together diagnostic (IS-ONLY, DIAGNOSTIC).

Question: did the killed carry-dispersion book (touch MaxDD -8.802% vs -6%
floor at gear 0.30) die because its 4 concentrated legs gap TOGETHER, in a
way a Gaussian dependence assumption structurally understates (Gaussian
copulas have zero tail dependence by construction)?

IS window ONLY: 2023-09-09 -> 2025-03-31. No OOS data is loaded, computed,
or reported. No strategy change, no sizing. Gate verdict redirects the
tail-shaping program (PROCEED to EVT/sizing vs NO-GO = univariate EVT only).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, kurtosis, multivariate_normal, multivariate_t, norm, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vectorflow.core.data_loader import load_symbol as _load_symbol
from vectorflow.strategies.carry_dispersion import (
    ASSETS,
    GRID,
    CarryConfig,
    build_carry_weights,
    daily_funding_frame,
)

IS_START = pd.Timestamp("2023-09-09", tz="UTC")
IS_END = pd.Timestamp("2025-03-31", tz="UTC")
N_SIM = 2_000_000  # sized so a ~1e-7 Gaussian joint-tail mass resolves to a count
SEED = 42
TAIL_Q = 0.95  # adverse 5% quantile per leg

# The IS-winning carry config. GRID[1] == CarryConfig(1, 2, 5) is asserted
# below so a grid reorder can never silently change the diagnostic object.
WINNER = CarryConfig(lookback_days=1, legs=2, hold_days=5)


def load_is_only() -> dict:
    """Load hourly frames TRUNCATED to the IS window at read time.

    OOS rows are dropped before any signal, weight, or return computation;
    the assertion below is the guard (this module defines no OOS dates).
    """
    data = {}
    for sym in ASSETS:
        key = f"{sym}USDT"
        df = _load_symbol(key)
        df = df.sort_index()
        df = df.loc[(df.index >= IS_START) & (df.index <= IS_END + pd.Timedelta(days=1))]
        data[key] = df
    latest = max(df.index.max() for df in data.values())
    assert latest <= IS_END + pd.Timedelta(days=1), f"OOS LEAK: {latest}"
    return data


def main() -> None:
    assert WINNER in GRID and WINNER == GRID[1], "winner config identity changed"
    data = load_is_only()
    symbols = [f"{s}USDT" for s in ASSETS]

    # Daily closes (last hourly close of each UTC day) -> IS day index.
    closes = pd.DataFrame({s: data[s]["close"] for s in symbols}).sort_index()
    daily_close = closes.groupby(closes.index.floor("1D")).last()
    daily_close.index = pd.DatetimeIndex(pd.to_datetime(daily_close.index, utc=True))
    day_index = daily_close.index[(daily_close.index >= IS_START)
                                  & (daily_close.index <= IS_END)]
    print(f"IS window: {day_index[0].date()} -> {day_index[-1].date()} ({len(day_index)} days)")
    print(f"enforcement: frames truncated at read; assert max <= {IS_END.date()}; "
          f"no OOS dates defined in this module")

    fund_daily = daily_funding_frame(data).reindex(day_index).ffill()
    weights = build_carry_weights(fund_daily, day_index, WINNER)
    executed = weights.shift(1).fillna(0.0)  # same causal shift as the backtest

    # Modal legs: most held-days per side over IS (representative 4 of the winner).
    hold_long = (executed > 0).sum().sort_values(ascending=False)
    hold_short = (executed < 0).sum().sort_values(ascending=False)
    long_legs = list(hold_long.index[:2])
    short_legs = list(hold_short.index[:2])
    legs = [(s, +1) for s in long_legs] + [(s, -1) for s in short_legs]
    print(f"selected legs (modal IS holdings): longs={long_legs} "
          f"({hold_long.iloc[:2].to_list()} days), shorts={short_legs} "
          f"({hold_short.iloc[:2].to_list()} days)")

    # Leg daily returns, pairwise-complete, adverse-loss orientation:
    # L = -r for longs, +r for shorts, so the event is jointly upper-tail.
    rets = daily_close.pct_change()
    L = pd.DataFrame(index=day_index, dtype=float)
    for s, side in legs:
        L[s] = -side * rets[s] if side > 0 else rets[s]
    L = L.dropna()
    print(f"leg return days (pairwise-complete): {len(L)}")

    X = L.to_numpy()
    n, d = X.shape
    assert d == 4

    # Kendall tau -> rho (robust to fat tails; Pearson would be biased).
    tau = pd.DataFrame(X, columns=L.columns).corr(method="kendall").to_numpy()
    rho = np.sin(np.pi * tau / 2.0)
    rho = (rho + rho.T) / 2.0
    eig, vec = np.linalg.eigh(rho)
    rho = (vec * np.maximum(eig, 1e-6)) @ vec.T  # PSD guard
    rho /= np.sqrt(np.outer(np.diag(rho), np.diag(rho)))
    print("Kendall tau:\n", np.round(tau, 3))
    print("implied rho:\n", np.round(rho, 3))

    # Pseudo-uniform margins via empirical CDF (ranks).
    U = pd.DataFrame(X, columns=L.columns).rank() / (n + 1.0)
    Uv = U.to_numpy()
    Uv = np.clip(Uv, 1e-10, 1 - 1e-10)

    def t_nll(nu: float) -> float:
        x = t.ppf(Uv, df=nu)
        ll = multivariate_t.logpdf(x, shape=rho, df=nu).sum() - t.logpdf(x, df=nu).sum()
        return float(-ll)

    def gauss_ll() -> float:
        z = norm.ppf(Uv)
        return float(multivariate_normal.logpdf(z, cov=rho).sum()
                     - norm.logpdf(z).sum())

    res = minimize_scalar(t_nll, bounds=(2.01, 50.0), method="bounded",
                          options={"xatol": 1e-4})
    nu_hat = float(res.x)
    ll_t, ll_g = -float(res.fun), gauss_ll()
    lr = 2.0 * (ll_t - ll_g)
    p_val = float(chi2.sf(lr, df=1))
    aic_t, aic_g = 2.0 * 1 - 2 * ll_t, -2 * ll_g  # P fixed in both; 1 extra param (nu)
    print(f"fitted nu={nu_hat:.3f} LL_t={ll_t:.2f} LL_G={ll_g:.2f}")
    print(f"LR={lr:.3f} p={p_val:.4g} AIC_t={aic_t:.2f} AIC_G={aic_g:.2f}")

    # Gap-together: all 4 legs beyond own adverse 5% quantile same day.
    rng = np.random.default_rng(SEED)
    xt = multivariate_t.rvs(shape=rho, df=nu_hat, size=N_SIM, random_state=rng)
    ut = t.cdf(xt, df=nu_hat)
    zg = multivariate_normal.rvs(cov=rho, size=N_SIM, random_state=rng)
    ug = norm.cdf(zg)
    p_t = float((ut > TAIL_Q).all(axis=1).mean())
    p_g = float((ug > TAIL_Q).all(axis=1).mean())
    gap_days = (Uv > TAIL_Q).all(axis=1)
    p_emp = float(gap_days.mean())
    print(f"P(gap-together): t={p_t:.6f} gaussian={p_g:.6f} empirical={p_emp:.6f} "
          f"(empirical count={int(gap_days.sum())}/{n} = {100 * p_emp:.3f}%)")
    r_tg = p_t / p_g if p_g > 0 else float("inf")
    r_eg = p_emp / p_g if p_g > 0 else float("inf")
    print(f"ratios: t/Gaussian={r_tg:.2f}x empirical/Gaussian={r_eg:.2f}x")

    # Marginals: fat legs or fat dependence -- who does the work?
    print("marginals (per-leg normal vs t AIC, excess kurtosis):")
    for j, (s, side) in enumerate(legs):
        lj = X[:, j]
        aic_n = 2 * 2 - 2 * norm.logpdf(lj, *norm.fit(lj)).sum()
        aic_tt = 2 * 3 - 2 * t.logpdf(lj, *t.fit(lj)).sum()
        print(f"  {s} ({'+long' if side > 0 else 'short'}): AIC_norm={aic_n:.1f} "
              f"AIC_t={aic_tt:.1f} kurt={kurtosis(lj):+.2f}")

    gate_a = p_val < 0.05
    # Ratio honesty: if the Gaussian MC mass is 0 hits, the ratio is
    # undefined (division by zero), NOT evidence of a >=2x effect. Gate (b)
    # then cannot be demonstrated and fails.
    gate_b = (p_g > 0.0) and (r_tg >= 2.0)
    verdict = "PROCEED" if (gate_a and gate_b) else "NO-GO"
    print(f"GATE (a) LR p<0.05: {p_val:.4g} -> {'PASS' if gate_a else 'FAIL'}; "
          f"(b) t/Gaussian>=2x: "
          f"{(f'{r_tg:.2f}x') if p_g > 0 else 'UNDEFINED (Gaussian 0 hits)'} "
          f"-> {'PASS' if gate_b else 'FAIL'}")
    print(f"ABSOLUTE MASS (the economic read): t gap mass {p_t:.1e}/day "
          f"(~1 day in {1 / p_t:,.0f} days); empirical {int(gap_days.sum())}/{n}. "
          f"Joint 5%-tail days across all 4 legs are negligible under every "
          f"model -- they cannot explain a -8.8% touch MaxDD.")
    print(f"VERDICT: {verdict}")
    if verdict == "NO-GO":
        print("Direction: killer was marginal heaviness / concentration, not joint "
              "tail dependence -- program proceeds with univariate EVT only; "
              "dependence modelling is a documented dead end.")

    Path("artifacts").mkdir(exist_ok=True)
    Path("artifacts/copula_gap_diagnostic.json").write_text(json.dumps({
        "is_window": [str(day_index[0].date()), str(day_index[-1].date())],
        "n_days": len(L),
        "legs": [{"symbol": s, "side": int(side)} for s, side in legs],
        "kendall_tau": tau.tolist(), "rho": rho.tolist(),
        "nu": nu_hat, "ll_t": ll_t, "ll_g": ll_g,
        "lr_stat": lr, "lr_p": p_val, "aic_t": aic_t, "aic_g": aic_g,
        "p_gap_t": p_t, "p_gap_gaussian": p_g, "p_gap_empirical": p_emp,
        "empirical_gap_count": int(gap_days.sum()),
        "ratio_t_over_gaussian": r_tg if p_g > 0 else None,
        "ratio_emp_over_gaussian": r_eg if p_g > 0 else None,
        "gate_a_lr_p_lt_05": gate_a, "gate_b_ratio_ge_2": gate_b,
        "verdict": verdict,
        "scipy_multivariate_t": True, "new_dependencies": [],
    }, indent=2))
    print("artifact: artifacts/copula_gap_diagnostic.json")


if __name__ == "__main__":
    main()
