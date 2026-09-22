"""Funding ledger: pure 8h funding credit/debit on net exposure.

No strategy logic. Takes daily target allocations (fraction of equity,
long-positive / short-negative) plus per-asset funding-rate frames and
returns a funding PnL series plus a summary dict.

Conventions
-----------
- ``allocations``: DataFrame indexed by date (daily bars), columns = assets,
  values = target fraction of equity (e.g. 0.05 = 5% long).
- ``funding_rates``: DataFrame of per-period funding rates (decimal, e.g.
  0.0001 = 1 bp) indexed by timestamp, columns = assets. May be at 8h or
  1h frequency; aggregated to per-period totals by ``aggregate_funding_rates``
  (see the broadcast warning there -- summing raw hourly rows overcounts 8x).
- Each funding payment = -position_notional_frac * rate for that period,
  i.e. longs pay positive funding, shorts receive it.
- ``equity`` (optional Series): per-bar equity for scaling absolute PnL.
  If omitted, PnL is returned as fraction-of-equity returns.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

FUNDING_PERIODS_PER_DAY = 3  # 8h funding
FUNDING_BLOCK = "8h"         # the period the exchange quotes a rate for


def aggregate_funding_rates(series: pd.Series, freq_rule: str) -> pd.Series:
    """Total funding charged over each ``freq_rule`` bar.

    The source column holds a RATE PER HOUR that is broadcast unchanged across each
    8h funding block (verified on ``data/*_1h_futures_with_funding.csv``: ~8 identical
    rows per block, changing only at the 00/08/16 UTC settlements). A naive
    ``series.resample(freq_rule).sum()`` therefore counts each of the 3 daily
    settlements 8 times -- a factor-8 overstatement, i.e. BTC funding reads 58.8%/yr
    instead of the true ~7.3%/yr.

    Rule: collapse each 8h block to its mean rate (the mean also absorbs the 1-hour
    labelling jitter seen on ~29% of blocks, where the previous rate lingers at the
    boundary hour), then sum the blocks inside the target bar.
    """
    if series.empty:
        return series
    idx = pd.DatetimeIndex(pd.to_datetime(series.index, utc=True))
    framed = series.copy()
    framed.index = idx

    # One effective rate per 8h settlement (per block, so partial edge blocks and the
    # labelling jitter are handled locally instead of flipping the whole series).
    blocks = framed.resample(FUNDING_BLOCK, origin="start_day")
    per_block = blocks.mean()
    return per_block.resample(freq_rule).sum(min_count=1).fillna(0.0)


def funding_adjusted_closes(
    closes: pd.DataFrame, per_bar_funding: pd.DataFrame
) -> pd.DataFrame:
    """Mark closes down by the funding paid to hold them, bar by bar.

    Holding one unit of notional through a positive funding rate ``f`` costs ``f``, so
    the mark of a held position follows ``closes * prod(1 - f)``. Passing this series
    to ``Portfolio.from_orders`` charges the carry on the DEPLOYED notional, and short
    positions receive it automatically (their weight is negative).

    Signals must be computed on the RAW closes: this series is only for execution
    accounting. Rates are clipped to -50% per bar as a sanity guard against corrupt
    input.
    """
    rates = per_bar_funding.reindex(closes.index).fillna(0.0)
    common = [c for c in closes.columns if c in rates.columns]
    if not common:
        return closes
    factor = (1.0 - rates[common].clip(lower=-0.5)).cumprod()
    return closes * factor


def resample_funding_to_daily(funding_rates: pd.DataFrame) -> pd.DataFrame:
    """Total funding charged per day, per asset (see ``aggregate_funding_rates``)."""
    if funding_rates.empty:
        return funding_rates
    daily = pd.DataFrame(
        {col: aggregate_funding_rates(funding_rates[col], "1D") for col in funding_rates.columns}
    )
    daily.index = (
        daily.index.tz_convert(None) if daily.index.tz is not None else daily.index
    )
    return daily.fillna(0.0)


def _align_daily(
    allocations: pd.DataFrame, funding_rates: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    daily_funding = resample_funding_to_daily(funding_rates)
    alloc_idx = pd.DatetimeIndex(
        pd.to_datetime(allocations.index, utc=True).tz_convert(None)
    )
    fund_idx = pd.DatetimeIndex(
        pd.to_datetime(daily_funding.index, utc=True).tz_convert(None)
    )
    assets = [c for c in allocations.columns if c in daily_funding.columns]
    if not assets:
        raise ValueError(
            "No overlapping asset columns between allocations and funding_rates."
        )
    alloc = allocations[assets].copy()
    alloc.index = alloc_idx
    fund = daily_funding[assets].copy()
    fund.index = fund_idx
    common = alloc.index.intersection(fund.index)
    if common.empty:
        raise ValueError("No overlapping dates between allocations and funding_rates.")
    return alloc.loc[common].fillna(0.0), fund.loc[common].fillna(0.0)


def compute_funding_pnl(
    allocations: pd.DataFrame,
    funding_rates: pd.DataFrame,
    equity: pd.Series | None = None,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Return (funding_pnl_series, per_asset_funding_pnl DataFrame).

    funding_pnl is in equity-fraction units unless ``equity`` is given, in
    which case each bar is scaled by that bar's equity value.
    """
    target_tz = getattr(allocations.index, "tz", None)
    alloc, fund = _align_daily(allocations, funding_rates)
    per_asset = -alloc * fund
    series = per_asset.sum(axis=1)
    series.name = "funding_pnl"
    if equity is not None:
        eq = pd.Series(equity)
        eq.index = pd.DatetimeIndex(pd.to_datetime(eq.index, utc=True).tz_convert(None))
        eq = (
            eq.reindex(series.index)
            .ffill()
            .fillna(float(eq.iloc[0]) if len(eq) else 1.0)
        )
        per_asset = per_asset.mul(eq, axis=0)
        series = series.mul(eq)

    if target_tz is not None:
        series.index = series.index.tz_localize(target_tz)
        per_asset.index = per_asset.index.tz_localize(target_tz)

    return series, per_asset


def funding_summary(
    funding_pnl: pd.Series,
    gross_pnl: pd.Series | None = None,
    periods_per_year: int = 365,
) -> Dict[str, Any]:
    """Summarise funding drag: total, mean-daily, annualized drag, with-vs-without."""
    s = pd.Series(funding_pnl, dtype=float).dropna()
    total = float(s.sum()) if len(s) else 0.0
    n = len(s)
    mean_daily = float(s.mean()) if n else 0.0
    annualized_drag = float(mean_daily * periods_per_year)
    out: Dict[str, Any] = {
        "bars": int(n),
        "total_funding_pnl": total,
        "mean_daily_funding_pnl": mean_daily,
        "annualized_funding_drag": annualized_drag,
    }
    if gross_pnl is not None:
        g = pd.Series(gross_pnl, dtype=float).reindex(s.index).fillna(0.0)
        gross_total = float(g.sum())
        net_total = float(gross_total + total)
        out.update(
            {
                "gross_total_pnl": gross_total,
                "net_total_pnl": net_total,
                "funding_drag_share": float(total / gross_total)
                if gross_total
                else 0.0,
            }
        )
    return out


def apply_funding(
    allocations: pd.DataFrame,
    funding_rates: pd.DataFrame,
    equity: pd.Series | None = None,
    gross_pnl: pd.Series | None = None,
    periods_per_year: int = 365,
) -> Tuple[pd.Series, pd.DataFrame, Dict[str, Any]]:
    """One-call helper: funding series + per-asset frame + summary dict."""
    series, per_asset = compute_funding_pnl(allocations, funding_rates, equity)
    return series, per_asset, funding_summary(series, gross_pnl, periods_per_year)


def funding_carry_filter(
    allocations: pd.DataFrame,
    funding_rates: pd.DataFrame,
    halve_threshold: float = 0.0001,
    skip_threshold: float = 0.0004,
) -> pd.DataFrame:
    """Negative-carry veto: halve/skip allocations when funding is deeply against direction.

    Pure function (no strategy edits, no IO). Rule per asset/bar, on daily-summed
    funding rates ``f`` and target allocation ``a`` (long-positive/short-negative):

    - carry is against the holder when ``a * f > 0`` (longs pay ``f > 0``,
      shorts pay ``f < 0`` since each payment is ``-a * f``);
    - ``a * f >= skip_threshold`` -> veto to 0.0 (skip);
    - ``a * f >= halve_threshold`` -> halve the allocation;
    - otherwise unchanged.

    Thresholds are per-day summed 8h rates in equity-fraction units. Assets or
    dates without funding data pass through unchanged. Returns a new DataFrame.
    """
    alloc = allocations.fillna(0.0).astype(float)
    try:
        daily = resample_funding_to_daily(funding_rates)
    except (AttributeError, ValueError, TypeError):
        return alloc.copy()
    if daily.empty:
        return alloc.copy()
    try:
        if alloc.index.tz is not None and daily.index.tz is None:
            daily = daily.copy()
            daily.index = daily.index.tz_localize(alloc.index.tz)
        elif alloc.index.tz is None and daily.index.tz is not None:
            daily = daily.copy()
            daily.index = daily.index.tz_convert(None)
        fund = daily.reindex(index=alloc.index, columns=alloc.columns).fillna(0.0).astype(float)
    except (TypeError, ValueError):
        return alloc.copy()
    against = alloc * fund
    out = alloc.copy()
    halve_mask = (against >= float(halve_threshold)) & (against < float(skip_threshold))
    skip_mask = against >= float(skip_threshold)
    out = out.mask(halve_mask, out * 0.5)
    out = out.mask(skip_mask, 0.0)
    return out


def turnover_from_allocations(
    allocations: pd.DataFrame,
    equity: pd.Series | float | None = None,
) -> Tuple[pd.Series, Dict[str, Any]]:
    """Notional traded / equity per bar from allocation changes.

    Turnover bar t = sum_assets |alloc_t - alloc_{t-1}|. Handoff note: the
    validation lane owns costed turnover attribution; this is the cheap
    un-costed series for execution-side friction checks.
    """
    alloc = allocations.fillna(0.0).astype(float)
    delta = alloc.diff()
    if len(delta):
        delta.iloc[0] = alloc.iloc[0].values
    turnover = delta.abs().sum(axis=1)
    turnover.name = "turnover"
    total = float(turnover.sum())
    summary = {
        "bars": int(len(turnover)),
        "total_turnover": total,
        "mean_daily_turnover": float(turnover.mean()) if len(turnover) else 0.0,
        "annualized_turnover": float(turnover.mean() * 365) if len(turnover) else 0.0,
    }
    if equity is not None:
        if isinstance(equity, pd.Series):
            eq = equity.reindex(turnover.index).ffill()
            notional = turnover * eq
        else:
            notional = turnover * float(equity)
        summary["total_notional_traded"] = float(notional.sum())
    return turnover, summary
