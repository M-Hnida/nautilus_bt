"""NautilusTrader Strategy for Residual Momentum & Information Discreteness Dispersion Alpha.

VectorFlow's Residual Momentum purged of BTC beta (Blitz & Hanauer 2024), Frog-in-the-Pan
information discreteness penalty (Da et al. 2014) and the systemic correlation governor,
with CPPI dynamic gearing, on the shared event-driven skeleton `CppiDispersionStrategyBase`.
"""

from __future__ import annotations

from typing import Dict

import pandas as pd

from hyperbot.strategies.cppi_dispersion_base import (
    DEFAULT_PROPR_INSTRUMENT_IDS,
    CppiDispersionConfigBase,
    CppiDispersionStrategyBase,
)
from vectorflow.strategies.residual_fip_multi_factor import compute_propr_cppi_allocations

__all__ = ["DEFAULT_PROPR_INSTRUMENT_IDS", "ResidualFipStrategyConfig", "ResidualFipDispersionStrategy"]


class ResidualFipStrategyConfig(CppiDispersionConfigBase, frozen=True):
    """Configuration for Propr Classic 1-Step Residual Momentum & FIP Strategy."""

    # Allocator only needs the trailing window (was hard-coded to 90 bars).
    panel_lookback_bars: int = 90
    benchmark_symbol: str = "BTCUSDT-PERP.HYPERLIQUID"
    cushion_multiplier: float = 5.5                     # Calibrated for < 60 days pass time (Rule 8)
    gear_cap: float = 0.45                              # 45% gross exposure cap (Rule 8)
    residual_weight: float = 0.30
    base_score_weight: float = 0.70
    use_correlation_governor: bool = True
    use_orthogonal_bear_sleeve: bool = True
    bear_sleeve_scale: float = 0.04
    allocation_method: str = "sortino_risk_parity"


class ResidualFipDispersionStrategy(CppiDispersionStrategyBase):
    """Production NautilusTrader strategy executing the VectorFlow Residual FIP CPPI book."""

    STRATEGY_LABEL = "Residual FIP Dispersion"

    def __init__(self, config: ResidualFipStrategyConfig) -> None:
        super().__init__(config)
        self.cfg: ResidualFipStrategyConfig = config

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
                "benchmark_symbol": self.cfg.benchmark_symbol,
                "residual_weight": self.cfg.residual_weight,
                "base_score_weight": self.cfg.base_score_weight,
                "use_correlation_governor": self.cfg.use_correlation_governor,
                "use_orthogonal_bear_sleeve": self.cfg.use_orthogonal_bear_sleeve,
                "bear_sleeve_scale": self.cfg.bear_sleeve_scale,
                "allocation_method": self.cfg.allocation_method,
            },
        )
