#!/usr/bin/env python3
"""Run reporting for calibration and audit scripts.

Scripts log through the standard logging module (plain messages on stdout,
so shell pipes keep working). A strategy config may set

    reporting:
      save_artifacts: true

to additionally persist each run's JSON stats and a timestamped run log
under the plots directory; by default nothing is written to disk.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def artefacts_enabled(config: Dict[str, Any]) -> bool:
    """True when the config's `reporting.save_artifacts` flag is set."""
    block = config.get("reporting") or {}
    return bool(block.get("save_artifacts", False))


def setup_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """
    Configure a named logger writing plain messages to stdout, plus an
    optional timestamped file sink (truncated on each run).
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(console)
    if log_file is not None and not any(
        isinstance(handler, logging.FileHandler) for handler in logger.handlers
    ):
        target = Path(log_file)
        target.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(target, mode="w", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(file_handler)
    return logger
