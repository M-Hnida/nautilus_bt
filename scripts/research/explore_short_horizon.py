#!/usr/bin/env python3
"""Tier-1 exploration (plain vectorbt): short-horizon market-neutral ideas over parameter grids.

Search on 2020-07 -> 2023-12, check on 2024-01 -> 2025-11 (holdout from 2025-12 untouched).
Fills one bar after the decision, fees + slippage on every order, funding charged through
funding-adjusted prices. Judge plateaus, not the best cell; the grid size is printed because
it inflates the best Sharpe. Survivors graduate to the exact engine (tier 2).

    python -m scripts.research.explore_short_horizon
"""

from __future__ import annotations

from itertools import product

import pandas as pd
import vectorbt as vbt

from scripts.research.carry_study import candidates
from vectorflow.sim import RunSpec, compute_signal, load_market
from vectorflow.validation.funding_ledger import funding_adjusted_closes

SEARCH = ("2020-07-01", "2023-12-31 23:00")
CHECK = ("2024-01-01", "2025-11-30 23:00")
COST = 0.00075 + 0.0001


def explore(strategy: str, timeframe: str, grid: dict) -> pd.DataFrame:
    window = (SEARCH[0], CHECK[1])
    spec = RunSpec.model_validate({"name": "explore", "strategy": strategy, "universe": candidates(window),
                                   "start": window[0], "end": window[1], "warmup_days": 30,
                                   "data_source": "binance_um", "alignment": "listed"})
    market = load_market(spec)
    frames = market.frames()
    close = pd.DataFrame(market.close, index=market.close_time, columns=market.symbols).ffill()
    settle = pd.DataFrame(market.funding_settle, index=market.close_time, columns=market.symbols)
    prices = funding_adjusted_closes(close, settle).bfill()
    rows = []
    for values in product(*grid.values()):
        params = {"liquidity_top_n": 30, **dict(zip(grid, values))}
        weights = compute_signal(strategy, frames, params, timeframe).reindex(columns=market.symbols)
        # Decision at the signal-bar close -> fill at the next hourly close; NaN = no order.
        size = weights.reindex(market.close_time).shift(1)
        row = dict(params)
        for name, (a, b) in (("search", SEARCH), ("check", CHECK)):
            sl = slice(pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
            pf = vbt.Portfolio.from_orders(prices.loc[sl], size.loc[sl], size_type="targetpercent", fees=COST,
                                           init_cash=25_000, cash_sharing=True, group_by=True, freq="1h")
            daily = pf.value().resample("1D").last().pct_change().dropna()
            acc = daily.vbt.returns(freq="1D", year_freq="365 days")
            fees = float(pf.orders.records_readable["Fees"].sum())
            row.update({f"{name}_sharpe": acc.sharpe_ratio(), f"{name}_ann": acc.annualized(),
                        f"{name}_maxdd": -acc.max_drawdown(), f"{name}_fees/eq": fees / 25_000,
                        f"{name}_orders": int(pf.orders.count())})
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return pd.DataFrame(rows)


def main() -> int:
    pd.set_option("display.width", 200)
    grids = {
        "funding_timing": ("1h", {"pre_hours": [1, 2, 3, 4, 6], "n_per_side": [3, 5, 10]}),
        "residual_reversal": ("4h", {"lookback": [1, 2, 6], "n_per_side": [3, 5, 10]}),
    }
    for strategy, (timeframe, grid) in grids.items():
        n = 1
        for v in grid.values():
            n *= len(v)
        print(f"\n=== {strategy} ({timeframe}), grid of {n} ===", flush=True)
        table = explore(strategy, timeframe, grid)
        print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
