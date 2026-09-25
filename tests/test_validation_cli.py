"""Validation battery CLI: real runs on a committed run spec, both engines."""

from __future__ import annotations

import json

import pytest

from vectorflow.core.paths import PROJECT_ROOT
from vectorflow.validation.cli import main

SPEC = "ts_trend_4h"


def _report(stem: str) -> dict:
    return json.loads((PROJECT_ROOT / "reports" / "validation" / f"{stem}.json").read_text(encoding="utf-8"))


def test_holdout_is_refused_without_flag() -> None:
    with pytest.raises(SystemExit):
        main([SPEC, "--window", "holdout"])


def test_battery_runs_and_engines_agree() -> None:
    pytest.importorskip("nautilus_trader")
    from hyperbot.validation.verification import main as nautilus_main

    exact_code = main([SPEC, "--sims", "100", "--trials", "5"])
    nautilus_code = nautilus_main([SPEC, "--sims", "100", "--trials", "5"])
    exact, nautilus = _report(f"{SPEC}_research"), _report(f"{SPEC}_research_nautilus")
    assert exact_code == nautilus_code == (0 if exact["verdict"] == "PASS" else 1)
    assert set(exact["checks"]) >= {"oos_stability >= 0.6", "deflated_sharpe_significant", "profitable_at_2x_costs"}
    # Same equity path in both engines -> identical battery statistics and verdict.
    for key in ("Sharpe Ratio", "Max Drawdown [%]", "Annualized Return [%]"):
        assert exact["stats"][key] == pytest.approx(nautilus["stats"][key], rel=1e-6, abs=1e-9)
    assert exact["checks"] == nautilus["checks"] and exact["verdict"] == nautilus["verdict"]
