# VectorFlow & Hyperbot

Institutional-grade quantitative research framework and event-driven execution engine for crypto perpetuals. Built to eliminate backtest overfitting and ensure that simulated performance translates directly to live execution.

---

## Overview

Most backtests fail in production due to lookahead bias, unmodeled exchange fees, missing funding rate settlements, and execution discrepancies. 

This framework solves this with a **dual-engine architecture** sharing a single, causal policy kernel:
1. **VectorFlow (Research Tier):** Vectorized screening via VectorBT combined with a fast Numba JIT-compiled event simulator for rapid alpha exploration and statistical validation.
2. **Hyperbot (Execution Tier):** Event-driven simulation via NautilusTrader ensuring exact accounting parity (equity gap ≤ 1e-6), order-level reconciliation, and live execution.

---

## Key Capabilities

* **Dual-Engine Parity:** The strategy signal and order decisions (`policy_step`) run on the exact same compiled kernel across both the research simulator and NautilusTrader.
* **Realistic Execution Modeling:**
  * **Strict Causality:** Signals are evaluated at bar close and executed one bar later. Zero same-bar fills.
  * **Perpetual Funding:** Exact 4h and 8h funding rate settlements calculated on pre-trade position sizes.
  * **Exchange Realism:** Dynamic taker/maker fees, realistic slippage models, lot-size quantizations, and minimum notional checks.
  * **Survivorship-Bias-Free:** Historical market panels including delisted contracts and point-in-time listing filters.
* **Institutional Validation Battery:**
  * Combinatorial Purged Cross-Validation (CPCV) to prevent curve-fitting.
  * Deflated Sharpe Ratio (DSR) penalizing multiple testing.
  * Stationary block bootstrapping & Monte Carlo simulations for prop firm challenge constraints (max drawdown, daily loss limit).
  * Out-of-sample (OOS) locked holdout verification.

---

## Workflow

1. **Explore (Tier 1):** Fast parameter grid sweeps and sleeve combinations via VectorBT.
2. **Validate (Tier 2):** Run exact simulation with exchange mechanics and the statistical validation battery.
3. **Parity Check:** Audit fill-by-fill reconciliation between VectorFlow and NautilusTrader to guarantee live feasibility.

---

## Quickstart

### Installation

Requires **Python 3.12+**:

```bash
# Clone and install in editable mode
git clone https://github.com/simowment/VectorBTMasterclass.git
cd VectorBTMasterclass

# Install core research dependencies
pip install -e .

# Install with NautilusTrader support
pip install -e .[nautilus]
```

### Usage

```bash
# 1. Run exact research simulator with screen
python -m vectorflow.sim config/runs/ts_trend_4h.yaml --screen

# 2. Run statistical validation battery (bootstrap, CPCV, deflated Sharpe)
python -m vectorflow.validation config/runs/ts_trend_4h.yaml

# 3. Check exact parity against NautilusTrader engine
python -m hyperbot.validation.parity config/runs/ts_trend_4h.yaml

# 4. Run tests suite
pytest -q
```

---

## Tech Stack

* **Core Engine:** Python 3.12+, Numba (JIT compilation), NumPy, Polars, Pandas
* **Backtesting & Simulation:** VectorBT, NautilusTrader
* **Optimization & Validation:** Optuna (Bayesian optimization), SciPy, Statsmodels
* **Testing & Quality:** Pytest, Ruff

---

## License

MIT
