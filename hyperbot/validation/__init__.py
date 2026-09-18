"""Research validation and balance reconciliation modules."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hyperbot.validation.reconciliation import BalanceReconciliationEngine, ReconciliationMetrics


def __getattr__(name: str):
    if name in ("BalanceReconciliationEngine", "ReconciliationMetrics"):
        import hyperbot.validation.reconciliation as rec
        return getattr(rec, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BalanceReconciliationEngine",
    "ReconciliationMetrics",
]
