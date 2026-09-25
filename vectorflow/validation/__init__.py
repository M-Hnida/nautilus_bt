"""Validation: `battery.run_battery` wires every test (AGENTS.md Rule 7) for any daily-return
series; `python -m vectorflow.validation <run_spec>` runs it on the exact engine. The primitives
(quant_validator, multiple_testing, purged_cv, regime_robustness, walk_forward, path_randomization,
execution_sensitivity, intraday_brackets, ...) are imported from their submodules.
"""

from vectorflow.validation.battery import format_battery, inputs_from_run, plot_battery, run_battery, save_report

__all__ = ["format_battery", "inputs_from_run", "plot_battery", "run_battery", "save_report"]
