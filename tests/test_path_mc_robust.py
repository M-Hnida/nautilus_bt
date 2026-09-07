from vectorflow.validation.path_randomization import run_path_randomization_mc
from vectorflow.visualization.plotters import plot_path_mc_results
from vectorflow.core.portfolio_builder import create_portfolio
import numpy as np
import pandas as pd

def test_path_mc_robust():
    # Load data or fallback to synthetic
    try:
        data = pd.read_csv('data/1h_NASDAQ.csv', sep='\t', parse_dates=['DateTime'])
        data.set_index('DateTime', inplace=True)
        data = data.iloc[::-1].iloc[-2000:]
        data.columns = data.columns.str.lower()
    except Exception:
        np.random.seed(42)
        close = 100 + np.cumsum(np.random.randn(2000) * 0.5)
        data = pd.DataFrame({
            'open': close + np.random.randn(2000) * 0.3,
            'high': close + abs(np.random.randn(2000)),
            'low': close - abs(np.random.randn(2000)),
            'close': close,
            'volume': abs(np.random.randn(2000)) * 1e6 + 1e6
        }, index=pd.date_range('2022', periods=2000, freq='1H'))

    portfolio = create_portfolio('liquidation_flush', data, {
        'flush_lookback_h': 16, 'flush_pct': 0.05, 'hold_h': 48,
        'use_accel_filter': False, 'use_volume_filter': False, 'use_reversal_filter': False,
        'initial_cash': 10000, 'fee': 0.0004, 'freq': '1H'
    })

    assert portfolio is not None, "Portfolio creation failed"

    # Run Path MC with small simulation count for quick unit testing
    results = run_path_randomization_mc(portfolio, n_simulations=50, method='shuffle_returns', seed=42)
    assert 'statistics' in results
    stats = results['statistics']
    assert 'original_return' in stats