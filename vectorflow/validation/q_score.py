#!/usr/bin/env python3
"""
Q Composite Model-Selection Score
=================================
Pure-function ranking of candidate configurations:

    Q = So^0.25 * t^0.20 * IR^0.15 * EV^0.10 * N^0.05 * Stability^0.10 * Calmar^0.15

Rationale: Sortino penalizes only downside volatility, so it is harder to
inflate with upside spikes than Sharpe. Calmar prices return per unit of
realized tail -- the binding Propr constraint.

All seven inputs are min-max normalized to (0, 1] across the candidate set
before the geometric blend. Flat inputs map to 1.0 (no discrimination);
non-positive normalized values are clipped to epsilon because fractional
exponents require non-negative bases.

Variable semantics
------------------
- So: Sortino ratio (downside-deviation risk-adjusted return).
- t: t-stat of mean return (mean / std * sqrt(n)).
- IR: information ratio vs benchmark (for perps: benchmark is BTC, IR_BTC).
- EV: net expected value per trade (or per-year) AFTER fees + slippage +
  funding. Callers must supply EV already net of costs under the
  execution-layer conventions (`execution.cost_config` fee_rate/slippage and
  `execution.funding_ledger.apply_funding` funding PnL); this module performs
  no cost accounting itself and duplicates none of it.
- N: number of trades.
- Stability: OOS/IS Sortino ratio clipped to [0, 1]. For the IS ranking leg,
  supply a within-sample stability proxy (e.g. second-half / first-half
  Sortino, clipped to [0, 1]); for the OOS evaluation leg, supply the true
  OOS/IS ratio clipped to [0, 1].
- Calmar: CAGR / |MaxDD|. Non-finite inputs are sanitized before
  normalization: +inf (MaxDD == 0 with positive CAGR) maps to
  +CALMAR_NONFINITE_CAP, -inf to -CALMAR_NONFINITE_CAP; NaN is rejected as
  a data error. Negative values normalize via the epsilon clip.

Hard constraints (reject regardless of Q)
-----------------------------------------
EV_net > 0 AND N >= N_min AND |MaxDD| <= DD_max AND Sortino >= So_min
AND Calmar >= Calmar_min.
Defaults N_min=30, DD_max=0.06, So_min=2.0 match the Propr 1-Step program;
Calmar_min=1.0 matches the METHODOLOGY.md section 6.4 Calmar > 1.0 target.
Note the general-methodology N default differs (METHODOLOGY.md section 6.4
uses 20%); the 30-trade floor here is the Propr-specific choice.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

EPSILON: float = 1e-12

CALMAR_NONFINITE_CAP: float = 1e6  # finite stand-in for +/-inf Calmar (MaxDD == 0)

EXPONENTS: Dict[str, float] = {
    "sortino": 0.25,
    "t_stat": 0.20,
    "ir": 0.15,
    "ev_net": 0.10,
    "n_trades": 0.05,
    "stability": 0.10,
    "calmar": 0.15,
}

COMPONENT_KEYS: Sequence[str] = tuple(EXPONENTS.keys())

DEFAULT_N_MIN: int = 30
DEFAULT_DD_MAX: float = 0.06  # Propr 1-Step static drawdown
DEFAULT_SO_MIN: float = 2.0  # Propr-calibrated Sortino floor
DEFAULT_CALMAR_MIN: float = 1.0  # METHODOLOGY.md section 6.4 Calmar > 1.0 target


def _normalize_component(values: List[float]) -> List[float]:
    """Min-max normalize to (0, 1]; flat inputs map to 1.0, negatives clip to epsilon."""
    lo = min(values)
    hi = max(values)
    if hi <= lo:
        return [1.0 for _ in values]
    span = hi - lo
    return [max((value - lo) / span, EPSILON) for value in values]


def _coerce_candidate(candidate: Dict[str, Any]) -> Dict[str, float]:
    """Narrow an external candidate dict to the explicit seven-component contract."""
    missing = [key for key in list(COMPONENT_KEYS) + ["max_dd"] if key not in candidate]
    if missing:
        raise ValueError(f"Candidate missing keys: {missing}.")
    try:
        coerced = {key: float(candidate[key]) for key in list(COMPONENT_KEYS) + ["max_dd"]}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Candidate has non-numeric metrics: {exc}.") from exc
    stability = min(max(coerced["stability"], 0.0), 1.0)
    coerced["stability"] = stability
    calmar = coerced["calmar"]
    if math.isnan(calmar):
        raise ValueError("Candidate calmar is NaN.")
    if math.isinf(calmar):
        coerced["calmar"] = math.copysign(CALMAR_NONFINITE_CAP, calmar)
    return coerced


def _check_constraints(
    metrics: Dict[str, float],
    n_min: int,
    dd_max: float,
    so_min: float,
    calmar_min: float,
) -> List[str]:
    """Return names of failed hard constraints (empty means pass)."""
    failed: List[str] = []
    if not metrics["ev_net"] > 0.0:
        failed.append("ev_net_positive")
    if not metrics["n_trades"] >= float(n_min):
        failed.append("n_trades_min")
    if not abs(metrics["max_dd"]) <= float(dd_max):
        failed.append("max_drawdown")
    if not metrics["sortino"] >= float(so_min):
        failed.append("sortino_min")
    if not metrics["calmar"] >= float(calmar_min):
        failed.append("calmar_min")
    return failed


def compute_q_score(
    candidates: Sequence[Dict[str, Any]],
    n_min: int = DEFAULT_N_MIN,
    dd_max: float = DEFAULT_DD_MAX,
    so_min: float = DEFAULT_SO_MIN,
    calmar_min: float = DEFAULT_CALMAR_MIN,
) -> List[Dict[str, Any]]:
    """
    Rank candidates by the Q composite, highest first.

    Each candidate dict carries a ``key`` plus IS metrics ``sortino``,
    ``t_stat``, ``ir``, ``ev_net``, ``n_trades``, ``stability``, ``calmar``
    and ``max_dd`` (drawdown as a fraction; sign is ignored via abs).
    Returns one dict per candidate with raw components, normalized
    components, Q, pass/fail and failed constraint names.
    """
    if not candidates:
        return []
    keys = [candidate.get("key", f"candidate_{index}") for index, candidate in enumerate(candidates)]
    metrics = [_coerce_candidate(candidate) for candidate in candidates]

    normalized: Dict[str, List[float]] = {
        component: _normalize_component([row[component] for row in metrics])
        for component in COMPONENT_KEYS
    }

    ranked: List[Dict[str, Any]] = []
    for index, row in enumerate(metrics):
        norm_row = {component: normalized[component][index] for component in COMPONENT_KEYS}
        score = 1.0
        for component, exponent in EXPONENTS.items():
            score *= norm_row[component] ** exponent
        failed = _check_constraints(row, n_min, dd_max, so_min, calmar_min)
        ranked.append(
            {
                "key": keys[index],
                "components": {component: row[component] for component in COMPONENT_KEYS},
                "max_dd": row["max_dd"],
                "normalized": norm_row,
                "q_score": float(score),
                "passed": not failed,
                "failed_constraints": failed,
            }
        )
    ranked.sort(key=lambda entry: entry["q_score"], reverse=True)
    return ranked


def select_is_evaluate_oos(
    is_candidates: Sequence[Dict[str, Any]],
    oos_metrics_by_key: Dict[str, Dict[str, Any]],
    n_min: int = DEFAULT_N_MIN,
    dd_max: float = DEFAULT_DD_MAX,
    so_min: float = DEFAULT_SO_MIN,
    calmar_min: float = DEFAULT_CALMAR_MIN,
) -> Dict[str, Any]:
    """
    Select on IS Q, then evaluate the winner on OOS metrics with the same formula.

    The winner is the IS rank #1 entry; OOS metrics for every keyed candidate
    are scored as a set (so OOS normalization is meaningful) but the winner's
    OOS entry is reported only -- selection is never re-ranked on OOS.
    """
    is_ranking = compute_q_score(
        is_candidates, n_min=n_min, dd_max=dd_max, so_min=so_min, calmar_min=calmar_min
    )
    if not is_ranking:
        raise ValueError("select_is_evaluate_oos requires at least one IS candidate.")
    winner_key = is_ranking[0]["key"]
    winner_is = is_ranking[0]

    oos_candidates = [
        {"key": key, **metrics}
        for key, metrics in oos_metrics_by_key.items()
    ]
    oos_ranking = compute_q_score(
        oos_candidates, n_min=n_min, dd_max=dd_max, so_min=so_min, calmar_min=calmar_min
    ) if oos_candidates else []
    winner_oos = next((entry for entry in oos_ranking if entry["key"] == winner_key), None)

    return {
        "winner_key": winner_key,
        "winner_is": winner_is,
        "winner_oos": winner_oos,
        "is_ranking": is_ranking,
        "oos_ranking_for_reference_only": oos_ranking,
        "n_min": int(n_min),
        "dd_max": float(dd_max),
        "so_min": float(so_min),
        "calmar_min": float(calmar_min),
    }
