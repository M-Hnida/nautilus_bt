# Drop-One Feature Ablation Report: residual_fip_multi_factor

Ablation evaluates the marginal contribution of each layer by disabling it in isolation (`drop-one`).
- **`ESSENTIAL`**: Disabling degrades Sharpe by > 0.05 or increases Max DD by > 1.0pp.
- **`NEUTRAL`**: Disabling causes minimal performance impact (|Delta Sharpe| < 0.05).
- **`PRUNE_CANDIDATE`**: Disabling improves Sharpe or reduces Max DD (layer adds negative alpha/drag).

| Configuration                    | Feature                    | Return (%) | Delta Ret | Sharpe | Delta Sharpe | Max DD (%) | Delta MaxDD | Lowest Eq ($) | Worst SOD (%) | Floor Breaches | Prop Status | Classification  |
| -------------------------------- | -------------------------- | ---------- | --------- | ------ | ------------ | ---------- | ----------- | ------------- | ------------- | -------------- | ----------- | --------------- |
| [FULL] Baseline (All Active)     | ALL_ACTIVE                 | 64.97      | 0.0       | 1.57   | 0.0          | 9.39       | 0.0         | 24824.53      | -2.15         | 0              | PASSED      | NEUTRAL         |
| - Without Orthogonal Bear Sleeve | use_orthogonal_bear_sleeve | 49.26      | -15.71    | 1.47   | -0.099       | 11.33      | 1.94        | 24943.51      | -2.15         | 0              | PASSED      | ESSENTIAL       |
| - Without Correlation Governor   | use_correlation_governor   | 65.16      | 0.19      | 1.507  | -0.062       | 11.54      | 2.15        | 24824.53      | -2.41         | 0              | PASSED      | ESSENTIAL       |
| - Without Confidence Gate        | use_confidence_gate        | 67.88      | 2.91      | 1.615  | 0.045        | 9.49       | 0.09        | 24824.53      | -2.14         | 0              | PASSED      | NEUTRAL         |
| - Without Asset Trend Gate       | use_asset_trend_gate       | 66.72      | 1.76      | 1.615  | 0.045        | 8.24       | -1.15       | 24824.53      | -2.15         | 0              | PASSED      | PRUNE_CANDIDATE |
| - Without Dispersion Scaling     | use_dispersion_scaling     | 61.12      | -3.84     | 1.511  | -0.059       | 9.57       | 0.17        | 24824.53      | -2.1          | 0              | PASSED      | ESSENTIAL       |
| - Without Dynamic Ic             | use_dynamic_ic             | 67.67      | 2.71      | 1.584  | 0.014        | 9.47       | 0.07        | 24824.53      | -2.17         | 0              | PASSED      | NEUTRAL         |
