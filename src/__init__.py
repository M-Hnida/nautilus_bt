"""
NautTrader - Modular Algorithmic Trading Framework

Built on NautilusTrader for high-performance backtesting and live trading.

Design Philosophy (aligned with NautilusTrader):
- Modularity: Each module has a single responsibility
- Configuration-driven: YAML configs for strategies, instruments, venues
- Dynamic loading: Strategies imported at runtime via module paths
- Fail fast: No fallbacks with mock data, errors propagate immediately
- Template Method: Base classes define structure, subclasses implement logic

Modules:
    core/       - Configuration loading, shared utilities
    strategies/ - Trading strategy implementations (base + concrete)
    backtesting/- Backtest engine, data loading, reporting
    live/       - Live trading node setup
    instruments/- Instrument definitions and factories
    utils/      - Data downloaders, plotting, risk calculations

Quick Start:
    # Run a backtest
    python run.py config/strategies/ftmo_challenge.yaml

    # Create a new strategy
    1. Subclass BaseStrategy from src.strategies.base
    2. Implement calculate_signal() and should_exit()
    3. Create YAML config in config/strategies/
    4. Run: python run.py config/strategies/my_strategy.yaml
"""

__version__ = "0.2.0"
