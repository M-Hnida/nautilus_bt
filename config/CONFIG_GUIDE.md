# Strategy Configuration Guide

Every strategy in VectorFlow and Hyperbot is configured via a YAML file in `config/` matching the strategy name (e.g. `config/residual_fip_multi_factor.yaml`).

---

## Canonical Configuration Schema

```yaml
# config/my_strategy.yaml
strategy: "my_strategy"
description: "Quantitative cross-sectional alpha strategy."

# CSV data files (relative to data/ directory or workspace root)
csv_path:
  - "BTCUSDT_1h_futures_with_funding.csv"
  - "ETHUSDT_1h_futures_with_funding.csv"
  - "SOLUSDT_1h_futures_with_funding.csv"

# Strategy execution and alpha parameters
parameters:
  timeframe: "1d"                 # Resampling timeframe: 1h, 4h, 1d
  initial_cash: 25000.0           # Initial capital in USD
  fee_rate: 0.00055               # Bybit VIP0 perpetual taker fee (5.5 bps)
  slippage: 0.00010               # Model slippage (1.0 bps)
  rebalance_tolerance: 0.05       # Inertia deadband (Carver churn suppression)
  
  # Risk limits & Prop firm barrier controls
  static_floor: 23500.0           # Static floor ($23,500 on $25,000 capital)
  daily_loss_limit: 0.03          # -3.0% SOD daily loss limit
  cushion_multiplier: 5.0         # Dynamic CPPI cushion multiplier
  gear_cap: 0.40                  # Maximum gross portfolio exposure

  # Alpha factor lookbacks
  fast_window: 10
  slow_window: 30

# Optional hyperparameter grid for optimization sweeps
optimization_grid:
  fast_window: [5, 10, 15, 20]
  slow_window: [20, 30, 50, 100]
```

---

## Key Fields & Naming Standards

1. **`strategy`**: The registered strategy name (must match filename without `.yaml`).
2. **`csv_path`**: List of CSV files in `data/`. Supports single-asset or multi-asset panels.
3. **`parameters`**:
   - `timeframe`: Canonical string (`1h`, `4h`, `1d`).
   - `fee_rate`: Taker fee as a decimal fraction (`0.00055` = 5.5 bps).
   - `slippage`: Execution slippage as a decimal fraction (`0.00010` = 1.0 bps).
   - `initial_cash`: Account starting equity (`25000.0`).
   - `rebalance_tolerance`: Churn suppression deadband (default: `0.05`).
4. **`optimization_grid`**: Map of parameter names to lists of candidate values.

---

## Validation

All configurations are validated at load time using Pydantic schemas in `vectorflow.utils.config_validator`. Invalid parameter values (e.g. negative capital or fee rates exceeding 5%) will fail closed.
