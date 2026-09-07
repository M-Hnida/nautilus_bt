#!/usr/bin/env python3
"""
Methodology Compliance Test Suite
Tests all strategies against METHODOLOGY.md requirements.

Tests:
1. Walk-Forward Validation (10+ rolling periods, 2yr train / 6mo test)
2. Metrics Compliance (Sharpe > 1.4, Max DD < 20%, Beta < 0.3)
3. Parameter Stability
4. Strategy Classification (Academic vs Indicator-based)
"""

import warnings
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple
import yfinance as yf

warnings.filterwarnings("ignore")

# =============================================================================
# METHODOLOGY CONSTANTS
# =============================================================================

# Metrics thresholds from METHODOLOGY.md
MIN_SHARPE_RATIO = 1.4
MAX_DRAWDOWN_THRESHOLD = 0.20  # 20%
MAX_BETA_TO_SPY = 0.3
MIN_WIN_RATE = 0.0  # Context dependent
MIN_PROFIT_FACTOR = 1.5
MIN_CALMAR_RATIO = 1.0

# Walk-Forward Configuration
TRAIN_WINDOW_YEARS = 2
TEST_WINDOW_MONTHS = 6
MIN_WALK_FORWARD_WINDOWS = 10

# Transaction Costs
DEFAULT_FEE = 0.001
CRYPTO_FEE = 0.001
EQUITY_FEE = 0.0005

# Universe for multi-asset strategies (ETFs)
OFFENSIVE_ASSETS = ["SPY", "VEA", "VWO", "AGG"]  # Equities
DEFENSIVE_ASSETS = ["SHY", "IEF", "LQD"]  # Bonds/Safety
BENCHMARK = "SPY"

# Strategy Classification
ACADEMIC_STRATEGIES = [
    "vaa", "paa", "ts_momentum", "risk_parity",
    "xsm", "liquidation_flush",
]

INDICATOR_STRATEGIES = []

STRUCTURAL_STRATEGIES = [
    "diversified_hold"
]


# =============================================================================
# DATA ACQUISITION
# =============================================================================

def download_etf_data(
    tickers: List[str],
    start_date: str = "2015-01-01",
    end_date: str = None
) -> pd.DataFrame:
    """Download ETF price data using yfinance."""
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")
    
    print(f"[DATA] Downloading data for {len(tickers)} tickers...")
    
    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
    
    # Handle single ticker vs multiple
    if len(tickers) == 1:
        close = data[["Close"]].copy()
        close.columns = tickers
    else:
        close = data["Close"].copy()
    
    # Drop rows with any NaN
    close = close.dropna()
    
    print(f"[OK] Downloaded {len(close)} days of data from {close.index[0].date()} to {close.index[-1].date()}")
    
    return close


def download_single_asset(ticker: str, start_date: str = "2020-01-01") -> pd.DataFrame:
    """Download OHLCV data for a single asset."""
    data = yf.download(ticker, start=start_date, progress=False)
    
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    
    data.columns = [c.lower() for c in data.columns]
    
    return data


# =============================================================================
# METRICS CALCULATION
# =============================================================================

def calculate_beta(portfolio_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """Calculate portfolio beta to benchmark."""
    aligned = pd.concat([portfolio_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 30:
        return np.nan
    
    cov_matrix = aligned.cov()
    var_benchmark = aligned.iloc[:, 1].var()
    
    if var_benchmark == 0:
        return np.nan
    
    beta = cov_matrix.iloc[0, 1] / var_benchmark
    return beta


def calculate_profit_factor(portfolio) -> float:
    """Calculate profit factor: Gross Profit / Gross Loss."""
    try:
        trades = portfolio.trades.records_readable
        if trades.empty:
            return np.nan
        
        pnl = trades["PnL"]
        gross_profit = pnl[pnl > 0].sum()
        gross_loss = abs(pnl[pnl < 0].sum())
        
        if gross_loss == 0:
            return np.inf if gross_profit > 0 else np.nan
        
        return gross_profit / gross_loss
    except Exception:
        return np.nan


def calculate_calmar_ratio(portfolio) -> float:
    """Calculate Calmar ratio: Annualized Return / Max Drawdown."""
    try:
        stats = portfolio.stats()
        total_return = stats.get("Total Return [%]", 0) / 100
        max_dd = abs(stats.get("Max Drawdown [%]", 100) / 100)
        
        if max_dd == 0:
            return np.inf if total_return > 0 else np.nan
        
        # Annualize (assuming daily data)
        years = len(portfolio.returns()) / 252
        if years == 0:
            return np.nan
        
        ann_return = (1 + total_return) ** (1 / years) - 1
        return ann_return / max_dd
    except Exception:
        return np.nan


def extract_metrics(portfolio, benchmark_returns: pd.Series = None) -> Dict[str, Any]:
    """Extract all metrics from portfolio."""
    stats = portfolio.stats()
    
    metrics = {
        "total_return": float(stats.get("Total Return [%]", 0)),
        "sharpe_ratio": float(stats.get("Sharpe Ratio", 0)),
        "max_drawdown": abs(float(stats.get("Max Drawdown [%]", 0))),
        "win_rate": float(stats.get("Win Rate [%]", 0)) / 100,
        "total_trades": int(stats.get("Total Trades", 0)),
        "calmar_ratio": calculate_calmar_ratio(portfolio),
        "profit_factor": calculate_profit_factor(portfolio),
    }
    
    # Calculate beta if benchmark provided
    if benchmark_returns is not None:
        try:
            portfolio_returns = portfolio.returns()
            metrics["beta_to_spy"] = calculate_beta(portfolio_returns, benchmark_returns)
        except Exception:
            metrics["beta_to_spy"] = np.nan
    
    return metrics


# =============================================================================
# WALK-FORWARD VALIDATION
# =============================================================================

def run_walk_forward_validation(
    strategy_name: str,
    data: pd.DataFrame,
    params: Dict[str, Any],
    train_years: int = TRAIN_WINDOW_YEARS,
    test_months: int = TEST_WINDOW_MONTHS,
    min_windows: int = MIN_WALK_FORWARD_WINDOWS,
    benchmark_returns: pd.Series = None,
) -> Dict[str, Any]:
    """
    Run walk-forward validation per METHODOLOGY.md Section 6.1.
    
    Returns:
        Dict with window results and aggregate metrics
    """
    from vectorflow.core.portfolio_builder import create_portfolio
    
    # Calculate window sizes in days
    train_days = train_years * 252
    test_days = int(test_months * 21)  # Approximate trading days per month
    
    total_days = len(data)
    window_size = train_days + test_days
    
    # Calculate number of windows
    num_windows = min(20, (total_days - train_days) // test_days)
    
    if num_windows < min_windows:
        return {
            "status": "insufficient_data",
            "message": f"Need at least {min_windows} windows, got {num_windows}",
            "total_days": total_days,
            "train_days": train_days,
            "test_days": test_days,
        }
    
    windows = []
    
    for i in range(num_windows):
        start_idx = i * test_days
        train_end = start_idx + train_days
        test_end = train_end + test_days
        
        if test_end > total_days:
            break
        
        train_data = data.iloc[start_idx:train_end]
        test_data = data.iloc[train_end:test_end]
        
        try:
            # Train: Get performance
            train_pf = create_portfolio(strategy_name, train_data, params)
            if train_pf is None:
                continue
            train_stats = train_pf.stats()
            train_sharpe = float(train_stats.get("Sharpe Ratio", 0))
            
            # Test: Out-of-sample performance
            test_pf = create_portfolio(strategy_name, test_data, params)
            if test_pf is None:
                continue
            test_stats = test_pf.stats()
            test_sharpe = float(test_stats.get("Sharpe Ratio", 0))
            test_return = float(test_stats.get("Total Return [%]", 0))
            test_max_dd = abs(float(test_stats.get("Max Drawdown [%]", 0)))
            
            window_result = {
                "window": i + 1,
                "train_start": train_data.index[0].strftime("%Y-%m-%d"),
                "train_end": train_data.index[-1].strftime("%Y-%m-%d"),
                "test_start": test_data.index[0].strftime("%Y-%m-%d"),
                "test_end": test_data.index[-1].strftime("%Y-%m-%d"),
                "train_sharpe": train_sharpe,
                "test_sharpe": test_sharpe,
                "test_return": test_return,
                "test_max_dd": test_max_dd,
            }
            
            windows.append(window_result)
            
        except Exception as e:
            print(f"   [WARN] Window {i+1} failed: {str(e)[:50]}")
            continue
    
    if not windows:
        return {
            "status": "no_valid_windows",
            "message": "No valid walk-forward windows completed",
        }
    
    # Aggregate results
    test_sharpes = [w["test_sharpe"] for w in windows]
    test_returns = [w["test_return"] for w in windows]
    test_max_dds = [w["test_max_dd"] for w in windows]
    train_sharpes = [w["train_sharpe"] for w in windows]
    
    # Calculate overfitting ratio
    avg_train_sharpe = np.mean(train_sharpes)
    avg_test_sharpe = np.mean(test_sharpes)
    overfitting_ratio = avg_test_sharpe / avg_train_sharpe if avg_train_sharpe != 0 else 0
    
    return {
        "status": "completed",
        "num_windows": len(windows),
        "windows": windows,
        "avg_train_sharpe": avg_train_sharpe,
        "avg_test_sharpe": avg_test_sharpe,
        "avg_test_return": np.mean(test_returns),
        "avg_test_max_dd": np.mean(test_max_dds),
        "overfitting_ratio": overfitting_ratio,
        "sharpe_consistency": len([s for s in test_sharpes if s > 0]) / len(test_sharpes),
    }


# =============================================================================
# METHODOLOGY COMPLIANCE CHECK
# =============================================================================

def check_methodology_compliance(
    strategy_name: str,
    metrics: Dict[str, Any],
    wf_results: Dict[str, Any] = None,
    strategy_classification: str = "unknown",
) -> Dict[str, Any]:
    """
    Check if strategy meets METHODOLOGY.md requirements.
    
    Returns:
        Dict with compliance status and details
    """
    compliance = {
        "strategy": strategy_name,
        "classification": strategy_classification,
        "passed": True,
        "failures": [],
        "warnings": [],
        "metrics": metrics,
    }
    
    # Rule 1: Sharpe Ratio > 1.4 (Net of fees)
    if metrics.get("sharpe_ratio", 0) < MIN_SHARPE_RATIO:
        compliance["passed"] = False
        compliance["failures"].append(
            f"Sharpe Ratio {metrics['sharpe_ratio']:.2f} < {MIN_SHARPE_RATIO}"
        )
    
    # Rule 2: Max Drawdown < 20%
    if metrics.get("max_drawdown", 100) > MAX_DRAWDOWN_THRESHOLD * 100:
        compliance["passed"] = False
        compliance["failures"].append(
            f"Max Drawdown {metrics['max_drawdown']:.1f}% > {MAX_DRAWDOWN_THRESHOLD*100}%"
        )
    
    # Rule 3: Beta to S&P 500 < 0.3 (if available)
    beta = metrics.get("beta_to_spy")
    if beta is not None and not np.isnan(beta):
        if beta > MAX_BETA_TO_SPY:
            compliance["warnings"].append(
                f"Beta to SPY {beta:.2f} > {MAX_BETA_TO_SPY} (not diversified)"
            )
    
    # Rule 4: Profit Factor > 1.5
    pf = metrics.get("profit_factor")
    if pf is not None and not np.isnan(pf) and pf < MIN_PROFIT_FACTOR:
        compliance["warnings"].append(
            f"Profit Factor {pf:.2f} < {MIN_PROFIT_FACTOR}"
        )
    
    # Rule 5: Calmar Ratio > 1.0
    calmar = metrics.get("calmar_ratio")
    if calmar is not None and not np.isnan(calmar) and calmar < MIN_CALMAR_RATIO:
        compliance["warnings"].append(
            f"Calmar Ratio {calmar:.2f} < {MIN_CALMAR_RATIO}"
        )
    
    # Rule 6: Walk-Forward Validation (if available)
    if wf_results is not None and wf_results.get("status") == "completed":
        # Check overfitting
        if wf_results["overfitting_ratio"] < 0.5:
            compliance["passed"] = False
            compliance["failures"].append(
                f"Overfitting detected: Test/Train Sharpe ratio = {wf_results['overfitting_ratio']:.2f}"
            )
        
        # Check consistency
        if wf_results["sharpe_consistency"] < 0.5:
            compliance["warnings"].append(
                f"Low consistency: Only {wf_results['sharpe_consistency']*100:.0f}% of windows profitable"
            )
        
        compliance["walk_forward"] = wf_results
    
    # Rule 7: Strategy Classification
    if strategy_classification == "indicator":
        compliance["warnings"].append(
            "Strategy uses lagging indicators (MACD, RSI). Per Rule #2, consider structural signals."
        )
    
    return compliance


# =============================================================================
# STRATEGY TEST RUNNER
# =============================================================================

def test_single_asset_strategy(
    strategy_name: str,
    ticker: str = "BTC-USD",
    start_date: str = "2020-01-01",
) -> Dict[str, Any]:
    """Test a single-asset strategy."""
    from vectorflow.core.portfolio_builder import create_portfolio, get_default_parameters
    
    print(f"\n{'='*60}")
    print(f"Testing: {strategy_name} on {ticker}")
    print(f"{'='*60}")
    
    # Download data
    data = download_single_asset(ticker, start_date)
    
    # Get parameters
    params = get_default_parameters(strategy_name)
    params.setdefault("initial_cash", 10000)
    params.setdefault("fee", DEFAULT_FEE)
    params.setdefault("freq", "1d")
    
    # Create portfolio
    try:
        portfolio = create_portfolio(strategy_name, data, params)
        if portfolio is None:
            return {"strategy": strategy_name, "status": "error", "message": "Portfolio creation returned None"}
    except Exception as e:
        return {"strategy": strategy_name, "status": "error", "message": str(e)}
    
    # Extract metrics
    metrics = extract_metrics(portfolio)
    
    # Run walk-forward
    print("   Running walk-forward validation...")
    wf_results = run_walk_forward_validation(strategy_name, data, params)
    
    # Classify strategy
    classification = "unknown"
    if strategy_name.lower() in ACADEMIC_STRATEGIES:
        classification = "academic"
    elif strategy_name.lower() in INDICATOR_STRATEGIES:
        classification = "indicator"
    elif strategy_name.lower() in STRUCTURAL_STRATEGIES:
        classification = "structural"
    
    # Check compliance
    compliance = check_methodology_compliance(
        strategy_name, metrics, wf_results, classification
    )
    
    return compliance


def test_multi_asset_strategy(
    strategy_name: str,
    offensive: List[str] = None,
    defensive: List[str] = None,
    start_date: str = "2015-01-01",
    params_override: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """Test a multi-asset strategy (VAA, PAA, Risk Parity, etc.)."""
    from vectorflow.core.portfolio_builder import create_portfolio, get_default_parameters
    
    print(f"\n{'='*60}")
    print(f"Testing: {strategy_name} (Multi-Asset)")
    print(f"{'='*60}")
    
    offensive = offensive or OFFENSIVE_ASSETS
    defensive = defensive or DEFENSIVE_ASSETS
    all_assets = offensive + defensive + [BENCHMARK]
    
    # Download data
    close = download_etf_data(all_assets, start_date)
    
    # Get parameters
    params = get_default_parameters(strategy_name)
    params.setdefault("initial_cash", 10000)
    params.setdefault("fee", EQUITY_FEE)
    params.setdefault("freq", "1d")
    params["offensive_assets"] = offensive
    params["defensive_assets"] = defensive
    
    if params_override:
        params.update(params_override)
    
    # Create portfolio
    try:
        portfolio = create_portfolio(strategy_name, close, params)
        if portfolio is None:
            return {"strategy": strategy_name, "status": "error", "message": "Portfolio creation returned None"}
    except Exception as e:
        return {"strategy": strategy_name, "status": "error", "message": str(e)}
    
    # Get benchmark returns for beta calculation
    benchmark_returns = close[BENCHMARK].pct_change().dropna()
    
    # Extract metrics
    metrics = extract_metrics(portfolio, benchmark_returns)
    
    # Run walk-forward
    print("   Running walk-forward validation...")
    wf_results = run_walk_forward_validation(strategy_name, close, params)
    
    # Check compliance
    compliance = check_methodology_compliance(
        strategy_name, metrics, wf_results, "academic"
    )
    
    return compliance


# =============================================================================
# REPORT GENERATION
# =============================================================================

def print_compliance_report(results: List[Dict[str, Any]]):
    """Print a formatted compliance report."""
    print("\n" + "=" * 100)
    print("METHODOLOGY COMPLIANCE REPORT")
    print("=" * 100)
    
    # Summary
    passed = [r for r in results if r.get("passed", False)]
    failed = [r for r in results if not r.get("passed", False)]
    
    print(f"\n[STATS] SUMMARY: {len(passed)}/{len(results)} strategies passed")
    
    # Details table
    print("\n" + "-" * 100)
    print(f"{'Strategy':<25} {'Classification':<15} {'Sharpe':>8} {'MaxDD%':>8} {'Beta':>8} {'Status':<15}")
    print("-" * 100)
    
    for r in sorted(results, key=lambda x: x.get("metrics", {}).get("sharpe_ratio", 0) if isinstance(x, dict) else 0, reverse=True):
        if not isinstance(r, dict):
            continue
        metrics = r.get("metrics", {})
        sharpe = metrics.get("sharpe_ratio", 0)
        max_dd = metrics.get("max_drawdown", 0)
        beta = metrics.get("beta_to_spy", np.nan)
        status = "[OK] PASS" if r.get("passed") else "[FAIL] FAIL"
        
        beta_str = f"{beta:.2f}" if not np.isnan(beta) else "N/A"
        
        print(f"{r['strategy']:<25} {r.get('classification', 'unknown'):<15} {sharpe:>8.2f} {max_dd:>8.1f}% {beta_str:>8} {status:<15}")
    
    print("-" * 100)
    
    # Failures detail
    if failed:
        print("\n[FAIL] FAILED STRATEGIES:")
        for r in failed:
            print(f"\n   {r['strategy']}:")
            for failure in r.get("failures", []):
                print(f"      • {failure}")
            for warning in r.get("warnings", []):
                print(f"      [WARN]  {warning}")
    
    # Walk-forward summary
    print("\n[CHART] WALK-FORWARD VALIDATION:")
    for r in results:
        wf = r.get("walk_forward", {})
        if wf.get("status") == "completed":
            print(f"   {r['strategy']}: {wf['num_windows']} windows, "
                  f"Avg Test Sharpe={wf['avg_test_sharpe']:.2f}, "
                  f"Overfitting Ratio={wf['overfitting_ratio']:.2f}")
        elif wf.get("status") == "insufficient_data":
            print(f"   {r['strategy']}: [WARN] Insufficient data ({wf.get('message', '')})")
    
    print("\n" + "=" * 100)


def save_results_to_csv(results: List[Dict[str, Any]], filename: str = None):
    """Save compliance results to CSV."""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"methodology_compliance_{timestamp}.csv"
    
    rows = []
    for r in results:
        metrics = r.get("metrics", {})
        wf = r.get("walk_forward", {})
        
        row = {
            "strategy": r.get("strategy"),
            "classification": r.get("classification"),
            "passed": r.get("passed"),
            "sharpe_ratio": metrics.get("sharpe_ratio"),
            "max_drawdown": metrics.get("max_drawdown"),
            "beta_to_spy": metrics.get("beta_to_spy"),
            "calmar_ratio": metrics.get("calmar_ratio"),
            "profit_factor": metrics.get("profit_factor"),
            "win_rate": metrics.get("win_rate"),
            "total_trades": metrics.get("total_trades"),
            "wf_num_windows": wf.get("num_windows", 0),
            "wf_avg_test_sharpe": wf.get("avg_test_sharpe"),
            "wf_overfitting_ratio": wf.get("overfitting_ratio"),
            "failures": "; ".join(r.get("failures", [])),
            "warnings": "; ".join(r.get("warnings", [])),
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)
    print(f"[SAVE] Results saved to: {filename}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def run_methodology_tests():
    """Run all methodology compliance tests."""
    print("=" * 100)
    print("METHODOLOGY COMPLIANCE TEST SUITE")
    print("Testing strategies against METHODOLOGY.md requirements")
    print("=" * 100)
    
    results = []
    
    multi_asset_strategies = ["vaa", "paa", "risk_parity", "xsm"]
    long_only_strategies = ["ts_momentum"]

    for strategy in multi_asset_strategies:
        try:
            result = test_multi_asset_strategy(strategy)
            results.append(result)
        except Exception as e:
            print(f"[FAIL] {strategy} failed: {e}")
            results.append({
                "strategy": strategy,
                "passed": False,
                "failures": [f"Test error: {str(e)[:100]}"],
            })

    for strategy in long_only_strategies:
        try:
            result = test_multi_asset_strategy(strategy, params_override={"long_only": True})
            results.append(result)
        except Exception as e:
            print(f"[FAIL] {strategy} failed: {e}")
            results.append({
                "strategy": strategy,
                "passed": False,
                "failures": [f"Test error: {str(e)[:100]}"],
            })

    single_asset_strategies = ["liquidation_flush"]

    for strategy in single_asset_strategies:
        try:
            result = test_single_asset_strategy(strategy, ticker="BTC-USD")
            results.append(result)
        except Exception as e:
            print(f"[FAIL] {strategy} failed: {e}")
            results.append({
                "strategy": strategy,
                "passed": False,
                "failures": [f"Test error: {str(e)[:100]}"],
            })

    print_compliance_report(results)
    save_results_to_csv(results)

    return results


if __name__ == "__main__":
    results = run_methodology_tests()
