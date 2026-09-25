"""Validation battery on NautilusTrader runs of a run spec.

    python -m hyperbot.validation.verification <run_spec> [same options as vectorflow.validation]

Identical battery, thresholds and outputs as `python -m vectorflow.validation`; only the engine
producing the equity path differs (reports are suffixed `_nautilus`).
"""

from __future__ import annotations

from typing import List, Optional

from hyperbot.backtest.target_weight_harness import run_nautilus
from vectorflow.validation.cli import main as validation_main


def main(argv: Optional[List[str]] = None) -> int:
    return validation_main(argv, run_engine=run_nautilus, engine_label="nautilus engine")


if __name__ == "__main__":
    raise SystemExit(main())
