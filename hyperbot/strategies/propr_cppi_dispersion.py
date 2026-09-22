"""NautilusTrader Strategy for Propr Classic 1-Step CPPI Dispersion Alpha.

VectorFlow's Daily Multi-Factor Perpetual Dispersion (DMFD) alpha with CPPI dynamic
gearing, on the shared event-driven skeleton `CppiDispersionStrategyBase`.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from hyperbot.strategies.cppi_dispersion_base import (
    DEFAULT_PROPR_INSTRUMENT_IDS,
    CppiDispersionConfigBase,
    CppiDispersionStrategyBase,
)
from vectorflow.strategies.prop_firm_multi_factor import compute_propr_cppi_allocations

__all__ = ["DEFAULT_PROPR_INSTRUMENT_IDS", "ProprCppiStrategyConfig", "ProprCppiDispersionStrategy"]


class ProprCppiStrategyConfig(CppiDispersionConfigBase, frozen=True):
    """Configuration for Propr Classic 1-Step CPPI Strategy."""

    use_vol_haircut: bool = True
    vol_haircut_threshold: float = 0.010
    use_cushion_ratchet: bool = True
    max_ratchet_gear: float = 0.44
    journal_path: str = "artifacts/propr_decision_journal.jsonl"


class ProprCppiDispersionStrategy(CppiDispersionStrategyBase):
    """Production NautilusTrader strategy executing the VectorFlow CPPI dispersion book."""

    STRATEGY_LABEL = "Propr CPPI Dispersion"

    def __init__(self, config: ProprCppiStrategyConfig) -> None:
        super().__init__(config)
        self.cfg: ProprCppiStrategyConfig = config

    def _compute_target_weights(
        self,
        closes: pd.DataFrame,
        volumes: pd.DataFrame,
        fundings: pd.DataFrame,
        current_equity: float,
    ) -> Dict[str, float]:
        return compute_propr_cppi_allocations(
            closes=closes,
            volumes=volumes,
            fundings=fundings,
            current_equity=current_equity,
            static_floor=self.cfg.static_floor,
            cushion_multiplier=self.cfg.cushion_multiplier,
            gear_cap=self.cfg.gear_cap,
            params={
                "top_assets_count": self.cfg.top_assets_count,
                "max_asset_weight": self.cfg.max_asset_weight,
                "use_vol_haircut": self.cfg.use_vol_haircut,
                "vol_haircut_threshold": self.cfg.vol_haircut_threshold,
                "use_cushion_ratchet": self.cfg.use_cushion_ratchet,
                "max_ratchet_gear": self.cfg.max_ratchet_gear,
            },
        )
