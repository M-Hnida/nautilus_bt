# Deep Feature & Hyperparameter Ablation Suite: residual_fip_multi_factor

Audited on full 26 perpetual futures universe over 1,094 days against Propr prop firm barrier rules.

| Experiment | Return (%) | CAGR (%) | Sharpe | Sortino | MaxDD (%) | Worst SOD (%) | Days to Target | Prop Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| [BASELINE] Current Config | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| - Drop Momentum Factor | +65.34 | +18.25 | 1.638 | 2.919 | 7.94 | -2.10 | 67 | PASSED |
| - Drop Trend Distance Factor | +58.01 | +16.47 | 1.511 | 2.677 | 8.32 | -2.10 | 67 | PASSED |
| - Drop Funding Carry Factor | +68.90 | +19.09 | 1.602 | 2.814 | 9.44 | -2.44 | 80 | PASSED |
| - Drop Volume-Vol Dispersion | +65.83 | +18.36 | 1.607 | 2.795 | 8.88 | -2.18 | 67 | PASSED |
| - Pure Residual Momentum (Drop Base) | +82.53 | +22.21 | 1.872 | 3.341 | 10.73 | -2.10 | 67 | PASSED |
| - Pure Base Multi-Factor (Drop Residual) | +64.43 | +18.03 | 1.598 | 2.826 | 7.71 | -2.10 | 67 | PASSED |
| - Drop Frog-in-the-Pan Penalty (fip_window=1) | +63.11 | +17.71 | 1.587 | 2.816 | 7.54 | -2.13 | 69 | PASSED |
| + Multi-Horizon Momentum (1m/3m/6m + Carhart) | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| + Kaufman Regression Slope Momentum | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| + Add Funding Rate Slope (3d - 30d delta) | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| + Carver Forecast Cap (|z| <= 2.0) | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| + Carver Forecast Cap (|z| <= 1.5) | +66.72 | +18.58 | 1.615 | 2.860 | 8.24 | -2.15 | 67 | PASSED |
| Residual Lookback: 14d | +67.40 | +18.74 | 1.634 | 2.899 | 8.17 | -2.15 | 67 | PASSED |
| Residual Lookback: 21d | +68.33 | +18.96 | 1.644 | 2.913 | 8.25 | -2.15 | 67 | PASSED |
| Residual Lookback: 45d | +65.66 | +18.32 | 1.598 | 2.826 | 8.51 | -2.16 | 67 | PASSED |
| Residual Lookback: 60d | +65.35 | +18.25 | 1.589 | 2.801 | 8.48 | -2.16 | 67 | PASSED |
| Residual Momentum Window: 7d | +69.22 | +19.17 | 1.658 | 2.937 | 7.77 | -2.19 | 67 | PASSED |
| Residual Momentum Window: 21d | +68.35 | +18.96 | 1.649 | 2.921 | 7.62 | -2.33 | 67 | PASSED |
| Alloc: Inverse Volatility | +35.50 | +10.66 | 1.385 | 2.382 | 4.72 | -2.10 | 169 | PASSED |
| Alloc: Equal Weight | +35.50 | +10.66 | 1.385 | 2.382 | 4.72 | -2.10 | 169 | PASSED |
| Alloc: Sharpe Risk Parity | +35.50 | +10.66 | 1.385 | 2.382 | 4.72 | -2.10 | 169 | PASSED |
| Concentration: Top 2 (Max 50%) | +94.71 | +24.87 | 1.788 | 3.349 | 8.46 | -2.28 | 67 | PASSED |
| Concentration: Top 3 (Max 33%) | +77.32 | +21.04 | 1.716 | 3.067 | 7.85 | -2.28 | 67 | PASSED |
| Concentration: Top 5 (Max 20%) | +57.20 | +16.27 | 1.525 | 2.595 | 8.42 | -2.18 | 95 | PASSED |
| Target Vol: 20% (Baseline 15%) | +73.56 | +20.18 | 1.546 | 2.719 | 11.03 | -2.75 | 64 | PASSED |
| Target Vol: 25% (Baseline 15%) | +79.53 | +21.54 | 1.497 | 2.624 | 12.79 | -3.10 | 63 | DISQUALIFIED |
| BTC Regime Gate: 20-day SMA | +52.28 | +15.05 | 1.321 | 2.341 | 8.50 | -2.15 | 62 | PASSED |
| BTC Regime Gate: 30-day SMA | +52.77 | +15.17 | 1.323 | 2.318 | 11.77 | -2.15 | 58 | PASSED |
| BTC Regime Gate: 75-day SMA | +40.39 | +11.97 | 1.230 | 2.123 | 7.19 | -2.10 | 447 | PASSED |
| BTC Regime Gate: 100-day SMA | +37.49 | +11.20 | 1.201 | 2.065 | 8.94 | -1.94 | 449 | PASSED |
| Fix C: Top 3 + Gear 0.45 + Cushion 6.0 | +90.49 | +23.96 | 1.721 | 3.078 | 8.83 | -2.57 | 63 | PASSED |
| Fix C + Funding Slope | +90.49 | +23.96 | 1.721 | 3.078 | 8.83 | -2.57 | 63 | PASSED |
| Fix C + Carver Forecast Cap (2.0) | +90.49 | +23.96 | 1.721 | 3.078 | 8.83 | -2.57 | 63 | PASSED |
| Fix C + 21d Residual Lookback | +88.40 | +23.51 | 1.694 | 3.022 | 9.22 | -2.57 | 63 | PASSED |
