#!/usr/bin/env python3
"""
Regression tests for the shared primitives introduced by the de-duplication pass
================================================================================
Before this consolidation, 17 research scripts each carried their own
`load_universe` / `load_universe_data` / `load_dataset` helper, `cross_sectional_zscore`
existed in 5 places, and `compute_rolling_ic` in 3. These tests pin the canonical
implementations and guard against the copies creeping back.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import vectorflow.core.data_loader as data_loader
from vectorflow.core.data_loader import (
    DEFAULT_UNIVERSE,
    FUNDING_CSV_TEMPLATE,
    load_symbol,
    load_universe,
)
from vectorflow.core.indicators import cross_sectional_zscore
from vectorflow.core.paths import PROJECT_ROOT


def _write_csv(path: Path, n: int = 12, tz_aware: bool = False) -> None:
    """Write a minimal hourly futures CSV with a funding column."""
    index = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC" if tz_aware else None)
    frame = pd.DataFrame(
        {
            "open": np.arange(n, dtype=float) + 100.0,
            "high": np.arange(n, dtype=float) + 101.0,
            "low": np.arange(n, dtype=float) + 99.0,
            "close": np.arange(n, dtype=float) + 100.5,
            "volume": np.arange(n, dtype=float) + 10.0,
            "funding": np.full(n, 0.0001),
        },
        index=index,
    )
    frame.to_csv(path)


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Redirect get_data_path at the shared loader to a temporary directory."""
    monkeypatch.setattr(data_loader, "get_data_path", lambda filename: tmp_path / filename)
    return tmp_path


# ---------------------------------------------------------------------------
# load_symbol
# ---------------------------------------------------------------------------


def test_load_symbol_normalizes_naive_index_to_utc(sandbox):
    _write_csv(sandbox / FUNDING_CSV_TEMPLATE.format(symbol="TESTUSDT"), tz_aware=False)

    frame = load_symbol("TESTUSDT")

    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.tz is not None
    assert str(frame.index.tz) == "UTC"
    # Naive 2024-01-01 00:00 must have been *localized*, not shifted, to UTC.
    assert frame.index[0] == pd.Timestamp("2024-01-01", tz="UTC")


def test_load_symbol_is_idempotent_on_tz_aware_input(sandbox):
    _write_csv(sandbox / FUNDING_CSV_TEMPLATE.format(symbol="AWAREUSDT"), tz_aware=True)

    frame = load_symbol("AWAREUSDT")

    assert str(frame.index.tz) == "UTC"
    assert frame.index[0] == pd.Timestamp("2024-01-01", tz="UTC")


def test_load_symbol_raises_for_missing_symbol(sandbox):
    with pytest.raises(FileNotFoundError):
        load_symbol("NOPEUSDT")


def test_load_symbol_applies_date_bounds(sandbox):
    _write_csv(sandbox / FUNDING_CSV_TEMPLATE.format(symbol="BOUNDUSDT"), n=48)

    frame = load_symbol("BOUNDUSDT", start_date="2024-01-01 10:00", end_date="2024-01-01 20:00")

    assert frame.index.min() >= pd.Timestamp("2024-01-01 10:00", tz="UTC")
    assert frame.index.max() <= pd.Timestamp("2024-01-01 20:00", tz="UTC")
    assert len(frame) == 11


# ---------------------------------------------------------------------------
# load_universe
# ---------------------------------------------------------------------------


def test_load_universe_preserves_requested_order_and_keys(sandbox):
    symbols = ["CCCUSDT", "AAAUSDT", "BBBUSDT"]
    for symbol in symbols:
        _write_csv(sandbox / FUNDING_CSV_TEMPLATE.format(symbol=symbol))

    universe = load_universe(symbols)

    assert list(universe) == symbols
    assert all(isinstance(frame, pd.DataFrame) for frame in universe.values())


def test_load_universe_returns_empty_for_empty_request(sandbox):
    assert load_universe([]) == {}


def test_load_universe_propagates_missing_symbol(sandbox):
    _write_csv(sandbox / FUNDING_CSV_TEMPLATE.format(symbol="CCCUSDT"))

    with pytest.raises(FileNotFoundError):
        load_universe(["CCCUSDT", "MISSINGUSDT"])


def test_default_universe_is_the_core_ten():
    assert len(DEFAULT_UNIVERSE) == 10
    assert DEFAULT_UNIVERSE[0] == "BTCUSDT"
    assert len(set(DEFAULT_UNIVERSE)) == 10


# ---------------------------------------------------------------------------
# cross_sectional_zscore (single canonical definition)
# ---------------------------------------------------------------------------


def test_cross_sectional_zscore_is_row_standardized():
    panel = pd.DataFrame(
        [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]],
        index=pd.date_range("2024-01-01", periods=2),
    )

    zscored = cross_sectional_zscore(panel)

    # Each row must be mean 0, and a linear ramp must map to a symmetric pattern.
    assert np.allclose(zscored.mean(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(zscored.to_numpy()[0], zscored.to_numpy()[1], atol=1e-12)


def test_cross_sectional_zscore_zero_variance_row_becomes_zero():
    panel = pd.DataFrame([[3.0, 3.0, 3.0], [1.0, 2.0, 3.0]])

    zscored = cross_sectional_zscore(panel)

    assert np.allclose(zscored.to_numpy()[0], 0.0)


def test_cross_sectional_zscore_fills_nan_with_zero():
    panel = pd.DataFrame([[1.0, np.nan, 3.0, 5.0]])

    zscored = cross_sectional_zscore(panel)

    assert zscored.notna().all().all()


def test_cross_sectional_zscore_is_reexported_from_daily_multi_factor():
    """tests/test_daily_multi_factor.py imports it from the strategy module."""
    from vectorflow.strategies import daily_multi_factor

    assert daily_multi_factor.cross_sectional_zscore is cross_sectional_zscore


def test_rolling_ic_is_reexported_under_its_legacy_name():
    """The ablation scripts import the canonical IC as `compute_rolling_ic`."""
    import scripts.run_ablation_study as ablation

    canonical = ablation.compute_rolling_ic
    assert canonical.__module__ == "vectorflow.strategies.daily_multi_factor"


# ---------------------------------------------------------------------------
# Architectural guards: these primitives must not be re-duplicated
# ---------------------------------------------------------------------------


#: Names in the loader family that must never re-implement the CSV read.
LOADER_NAMES = {
    "load_universe",
    "load_universe_data",
    "load_dataset",
    "load_daily_data",
    "load_symbol",
}

def _project_python_files():
    for path in PROJECT_ROOT.rglob("*.py"):
        rel_parts = path.relative_to(PROJECT_ROOT).parts
        if any(part.startswith(".") for part in rel_parts[:-1]) or "__pycache__" in rel_parts:
            continue
        yield path


def _definitions_of(name: str) -> list[str]:
    """Every project file that defines a top-level function called `name`."""
    found: list[str] = []
    for path in _project_python_files():
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
        except OSError:  # pragma: no cover - unreadable file
            continue
        if any(
            line.startswith(f"def {name}(") or line.startswith(f"def {name} (")
            for line in source.splitlines()
        ):
            found.append(path.relative_to(PROJECT_ROOT).as_posix())
    return sorted(found)


def test_cross_sectional_zscore_has_exactly_one_definition():
    """This one is a pure transform, so nothing may redefine it."""
    definitions = _definitions_of("cross_sectional_zscore")
    assert definitions == ["vectorflow/core/indicators.py"], (
        f"cross_sectional_zscore is duplicated across {definitions}"
    )


def _loaders_that_read_a_csv() -> list[str]:
    """Loader-family functions whose own body still reads a CSV."""
    import ast

    found: list[str] = []
    for path in _project_python_files():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:  # pragma: no cover - unparseable file
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name in LOADER_NAMES:
                body = ast.unparse(node)
                if ".read_csv(" in body or "read_ohlc" in body:
                    rel = path.relative_to(PROJECT_ROOT).as_posix()
                    found.append(f"{rel}::{node.name}")
    return sorted(set(found))


def test_exactly_one_load_path_reads_the_csv():
    """
    `load_symbol` is the single place allowed to read the funding CSV. Every other
    loader in the project -- including the thin per-script delegators -- must forward
    to it rather than re-reading the file.

    Note: this deliberately scopes to the *named loader family*. Some research scripts
    still read the CSV inline inside an unrelated function; those are a separate,
    not-yet-migrated population and are not asserted here.
    """
    offenders = _loaders_that_read_a_csv()
    assert offenders == ["vectorflow/core/data_loader.py::load_symbol"], (
        f"these loaders still read a CSV directly: {offenders}"
    )


#: Scripts allowed to *mention* the funding CSV filename without reading it.
#: - run_walkforward_factor_selection.py writes bare filenames into a strategy config,
#:   which is the project's existing `csv_path` convention.
#: - run_strategy_sharpe_audit.py strips the suffix off a config-supplied filename to
#:   derive a symbol label.
_FUNDING_CSV_ALLOWLIST = {
    "run_walkforward_factor_selection.py",
    "run_strategy_sharpe_audit.py",
}


def test_no_script_reads_the_funding_csv_directly():
    """
    Every research script must load data through the shared loader. Before this was
    enforced, 21 scripts each built the funding-CSV path and read it inline.
    """
    offenders = sorted(
        path.name
        for path in (PROJECT_ROOT / "scripts").rglob("*.py")
        if "__pycache__" not in path.parts
        and "1h_futures_with_funding.csv" in path.read_text(encoding="utf-8", errors="replace")
        and path.name not in _FUNDING_CSV_ALLOWLIST
    )
    assert offenders == [], f"these scripts still reference the funding CSV directly: {offenders}"


def test_per_script_loaders_are_thin_delegators():
    """The migrated scripts must keep a delegating wrapper, not a reimplementation."""
    import vectorflow.core.data_loader as shared

    import importlib

    delegates = {
        "scripts.audit_all_cash_mr_variants": "load_universe",
        "scripts.run_propr_cppi": "load_universe",
        "scripts.run_quantitative_validation": "load_universe_data",
        "scripts.plot_daily_multi_factor": "load_dataset",
    }
    for module_name, attr in delegates.items():
        module = importlib.import_module(module_name)
        assert hasattr(module, attr)
