"""NautilusTrader alpha strategies (event-driven signal + risk logic)."""

from hyperbot.strategies.propr_cppi_dispersion import (
    ProprCppiDispersionStrategy,
    ProprCppiStrategyConfig,
)
from hyperbot.strategies.residual_fip_dispersion import (
    ResidualFipDispersionStrategy,
    ResidualFipStrategyConfig,
)

__all__ = [
    "ProprCppiDispersionStrategy",
    "ProprCppiStrategyConfig",
    "ResidualFipDispersionStrategy",
    "ResidualFipStrategyConfig",
]
