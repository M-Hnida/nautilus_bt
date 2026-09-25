#!/usr/bin/env python3
"""Drawdown attribution for the frozen funding-carry model (measurement, not a ledger trial).

Reconstructs hourly positions from the exact engine's fills and splits P&L by leg (long =
low funding, short = high funding), by asset, into price vs funding, and measures the book's
market beta and holding periods. Window: phase A of scripts/research/carry_study.py.

    python -m scripts.research.carry_attribution
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.research.carry_study import COSTS, FIXED, FROZEN_PARAMS, PHASE_A, candidates, carry_spec
from vectorflow.sim import compute_signal, load_market, run_simulation
from vectorflow.sim.policy import daily_equity


def main() -> int:
    spec = carry_spec(FROZEN_PARAMS, FIXED, candidates(PHASE_A), COSTS).with_overrides(start=PHASE_A[0], end=PHASE_A[1])
    market = load_market(spec)
    weights = compute_signal(spec.strategy, market.frames(), spec.params, spec.execution.signal_timeframe)
    run = run_simulation(spec, market, weights)
    idx, syms = market.close_time, market.symbols

    fills = run.fills.pivot_table(index="ts", columns="symbol", values="qty", aggfunc="sum")
    qty = fills.reindex(index=idx, columns=syms).fillna(0.0).cumsum()        # held after each bar's fills
    close = pd.DataFrame(np.where(market.tradable, market.close, np.nan), index=idx, columns=syms).ffill()
    held = qty.shift(1).fillna(0.0)                                           # position through the bar
    price_pnl = (held * close.diff()).fillna(0.0)
    funding_pnl = pd.DataFrame(-qty.shift(1).fillna(0.0).to_numpy() * np.nan_to_num(market.close) * market.funding_settle,
                               index=idx, columns=syms)
    fees = run.fills.groupby(["ts"])["commission"].sum().reindex(idx).fillna(0.0)
    long_mask, short_mask = held > 0, held < 0

    equity = run.records["equity"]
    daily = daily_equity(equity)
    peak = daily.cummax()
    trough = (daily / peak - 1.0).idxmin()
    start = daily.loc[:trough].idxmax()
    print(f"max drawdown {daily.loc[trough] / daily.loc[start] - 1.0:.1%}: {start:%Y-%m-%d} -> {trough:%Y-%m-%d} "
          f"({(trough - start).days} days)")

    def split(frame_window: slice) -> dict:
        p, f = price_pnl.loc[frame_window], funding_pnl.loc[frame_window]
        return {
            "long price": float(p.where(long_mask.loc[frame_window], 0.0).sum().sum()),
            "short price": float(p.where(short_mask.loc[frame_window], 0.0).sum().sum()),
            "long funding": float(f.where(long_mask.loc[frame_window], 0.0).sum().sum()),
            "short funding": float(f.where(short_mask.loc[frame_window], 0.0).sum().sum()),
            "fees": -float(fees.loc[frame_window].sum()),
        }

    for name, window in (("whole window", slice(None)), ("max drawdown", slice(start, trough))):
        parts = split(window)
        print(f"{name:13s} " + "  ".join(f"{k} {v:+,.0f}" for k, v in parts.items()) + f"  total {sum(parts.values()):+,.0f}")

    dd = price_pnl.loc[start:trough] + funding_pnl.loc[start:trough]
    by_asset = dd.sum().sort_values()
    side = np.sign(held.loc[start:trough]).where(held.loc[start:trough] != 0).mean()
    print("worst assets in the drawdown:", ", ".join(f"{s} {v:+,.0f} ({'long' if side[s] > 0 else 'short'})"
                                                     for s, v in by_asset.head(6).items()))
    print("best assets in the drawdown: ", ", ".join(f"{s} {v:+,.0f}" for s, v in by_asset.tail(3).items()))

    # Market exposure: beta of daily strategy returns to BTC, rolling and overall.
    btc = pd.Series(market.close[:, syms.index("BTCUSDT")], index=idx)
    r = daily.pct_change().dropna()
    b = daily_equity(btc).pct_change().reindex(r.index)
    beta = float(np.cov(r, b)[0, 1] / np.var(b))
    rolling = r.rolling(90).cov(b) / b.rolling(90).var()
    print(f"beta to BTC: overall {beta:+.2f}; 90d rolling range {rolling.min():+.2f} .. {rolling.max():+.2f}; "
          f"in the drawdown {float(np.cov(r.loc[start:trough], b.loc[start:trough])[0, 1] / np.var(b.loc[start:trough])):+.2f}")
    up, down = b > 0.02, b < -0.02
    print(f"mean strategy day when BTC > +2%: {r[up].mean():+.2%}   when BTC < -2%: {r[down].mean():+.2%}")

    # Holding periods: consecutive hours an asset stays on one side.
    signs = np.sign(held)
    spells = []
    for s in syms:
        col = signs[s].to_numpy()
        change = np.flatnonzero(np.diff(np.r_[0, col, 0]) != 0)
        for a, z in zip(change[:-1], change[1:]):
            if col[a] != 0:
                spells.append(((z - a) / 24.0, float((price_pnl[s].iloc[a:z] + funding_pnl[s].iloc[a:z]).sum())))
    spells = pd.DataFrame(spells, columns=["days", "pnl"])
    spells["bucket"] = pd.cut(spells["days"], [0, 3, 7, 14, 30, 60, 1e9], labels=["<3d", "3-7d", "7-14d", "14-30d", "30-60d", ">60d"])
    stats = spells.groupby("bucket", observed=True)["pnl"].agg(["count", "sum", "mean", "std"])
    print(f"holding spells: {len(spells)}, median {spells['days'].median():.1f} days")
    print(stats.round(0).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
