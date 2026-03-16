#!/usr/bin/env python3
"""
Optuna Optimization Script for NautTrader Strategies.

Uses Bayesian optimization to find optimal strategy parameters.
Caches data loading to avoid reloading CSV on each trial.

Usage:
    python optimize.py config/strategies/cooking.yaml --n-trials 100
"""

import argparse
import sys
import logging
import math
from pathlib import Path
from typing import Dict, Any, Optional, List
from datetime import datetime
from copy import deepcopy

import yaml
import optuna
from optuna.trial import Trial
import pandas as pd

from nautilus_trader.backtest.config import BacktestEngineConfig
from nautilus_trader.backtest.engine import BacktestEngine
from nautilus_trader.config import LoggingConfig, RiskEngineConfig
from nautilus_trader.model import Money, Venue
from nautilus_trader.model.currencies import USD, EUR, GBP, JPY
from nautilus_trader.model.enums import AccountType, OmsType
from nautilus_trader.test_kit.providers import TestInstrumentProvider
from nautilus_trader.model.data import Bar

from src.data import load_bars_from_csv, find_data_file

# Configure Logging
logging.basicConfig(
    level=logging.WARNING,  # Quieter during optimization
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("optimizer")
logger.setLevel(logging.INFO)

# Suppress Optuna's verbose trial logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA CACHE (Load once, reuse across trials)
# ═══════════════════════════════════════════════════════════════════════════════

class DataCache:
    """Singleton cache for instrument data to avoid reloading each trial."""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.bars: Dict[str, List[Bar]] = {}
            cls._instance.instruments: Dict[str, Any] = {}
            cls._instance.loaded = False
        return cls._instance
    
    def load_data(self, config: dict) -> None:
        """Pre-load all data from config."""
        if self.loaded:
            return
        
        logger.info("📦 Pre-loading data into cache (one-time)...")
        
        for inst_cfg in config.get("instruments", []):
            symbol = inst_cfg["symbol"]
            venue_name = inst_cfg.get("venue", "SIM")
            venue = Venue(venue_name)
            tf_str = inst_cfg.get("timeframe", "1h")
            
            # Create instrument
            instrument = TestInstrumentProvider.default_fx_ccy(symbol, venue)
            self.instruments[str(instrument.id)] = instrument
            
            # Load bars into memory
            data_path_str = inst_cfg.get("data")
            data_path = Path(data_path_str) if data_path_str else find_data_file(Path("data"), symbol, tf_str)
            
            if not data_path or not data_path.exists():
                logger.warning(f"No data found for {symbol}")
                continue
            
            # Load into pandas first, then we'll process per-trial
            self._load_bars_to_cache(symbol, instrument, data_path, tf_str)
        
        self.loaded = True
        logger.info(f"✅ Cached {len(self.bars)} instruments")
    
    def _load_bars_to_cache(self, symbol: str, instrument: Any, csv_path: Path, timeframe: str) -> None:
        """Load bars from CSV into cache."""
        from src.utils.data import parse_timeframe
        from nautilus_trader.model.data import BarType, BarSpecification
        from nautilus_trader.model.enums import PriceType, AggregationSource
        from nautilus_trader.persistence.wranglers import BarDataWrangler
        
        duration, agg = parse_timeframe(timeframe)
        bar_type = BarType(
            instrument.id,
            BarSpecification(duration, agg, PriceType.LAST),
            AggregationSource.EXTERNAL,
        )
        
        # Read CSV
        with open(csv_path, "r") as f:
            first_line = f.readline().strip()
        
        has_header = "timestamp" in first_line.lower() or "open" in first_line.lower()
        is_comma_sep = "," in first_line
        
        if is_comma_sep and has_header:
            df = pd.read_csv(csv_path)
            df.columns = df.columns.str.lower()
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
            df = df.set_index("timestamp")
        else:
            df = pd.read_csv(
                csv_path,
                sep=r"\s+",
                header=None,
                names=["date", "time", "open", "high", "low", "close", "volume"],
            )
            df["timestamp"] = pd.to_datetime(df["date"].astype(str) + " " + df["time"].astype(str), utc=True)
            df = df.set_index("timestamp").drop(columns=["date", "time"])
        
        # Clean
        for col in ["open", "high", "low", "close", "volume"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        
        # Wrangle to nautilus bars
        wrangler = BarDataWrangler(bar_type=bar_type, instrument=instrument)
        bars = wrangler.process(df)
        
        self.bars[str(instrument.id)] = bars
        logger.info(f"  → Cached {len(bars):,} bars for {symbol}")


# ═══════════════════════════════════════════════════════════════════════════════
# BACKTEST RUNNER (Optimized for speed)
# ═══════════════════════════════════════════════════════════════════════════════

def run_backtest_trial(
    strategy_cls: type,
    config_cls: type,
    params: Dict[str, Any],
    venues_cfg: list,
    cache: DataCache,
    in_sample_end: Optional[datetime] = None,
) -> Dict[str, float]:
    """
    Run a single backtest trial with given parameters.
    Returns performance metrics.
    """
    # Create Engine (fresh each trial)
    engine = BacktestEngine(
        config=BacktestEngineConfig(
            trader_id="OPTIMIZER-001",
            logging=LoggingConfig(log_level="ERROR"),  # Silent
            risk_engine=RiskEngineConfig(bypass=True),
        )
    )
    
    try:
        # Setup Venue
        for v_cfg in venues_cfg:
            name = v_cfg.get("name", "SIM")
            venue = Venue(name)
            ccy_str = v_cfg.get("currency", "USD").upper()
            balance = float(v_cfg.get("balance", 100_000))
            currency_map = {"USD": USD, "EUR": EUR, "GBP": GBP, "JPY": JPY}
            base_currency = currency_map.get(ccy_str, USD)
            
            # Fee model
            fee_model = None
            fee_model_path = v_cfg.get("fee_model")
            if fee_model_path:
                try:
                    import importlib
                    parts = fee_model_path.split(".")
                    mod = importlib.import_module(".".join(parts[:-1]))
                    fee_model = getattr(mod, parts[-1])()
                except Exception:
                    pass
            
            acc_type = AccountType.MARGIN if v_cfg.get("account_type", "margin").upper() == "MARGIN" else AccountType.CASH
            oms_type = OmsType.HEDGING if v_cfg.get("type", "hedging").upper() == "HEDGING" else OmsType.NETTING
            
            engine.add_venue(
                venue=venue,
                oms_type=oms_type,
                account_type=acc_type,
                base_currency=base_currency,
                starting_balances=[Money(int(balance), base_currency)],
                fee_model=fee_model,
            )
        
        # Add instruments and data from cache
        loaded_instruments = []
        for inst_id, instrument in cache.instruments.items():
            engine.add_instrument(instrument)
            
            bars = cache.bars.get(inst_id, [])
            if bars:
                # Filter to in-sample if specified
                if in_sample_end:
                    bars = [b for b in bars if b.ts_event <= int(in_sample_end.timestamp() * 1e9)]
                
                engine.add_data(bars)
                loaded_instruments.append(inst_id)
        
        if not loaded_instruments:
            return {"sharpe": -999, "pnl": -999999, "trades": 0}
        
        # Auto-inject instrument_id
        if "instrument_id" not in params:
            params["instrument_id"] = loaded_instruments[0]
        
        # Create Strategy
        strategy_config = config_cls(**params)
        strategy = strategy_cls(config=strategy_config)
        engine.add_strategy(strategy)
        
        # Run
        engine.run()
        
        # Extract metrics
        if not engine.portfolio.account:
            return {"sharpe": -999, "pnl": -999999, "trades": 0}
        
        analyzer = engine.portfolio.analyzer
        pnl_stats = analyzer.get_performance_stats_pnls()
        return_stats = analyzer.get_performance_stats_returns()
        
        pnl = pnl_stats.get("PnL (total)", 0)
        sharpe = return_stats.get("Sharpe Ratio (252 days)", float("nan"))
        win_rate = pnl_stats.get("Win Rate", 0)
        expectancy = pnl_stats.get("Expectancy", 0)
        
        # Count trades
        fills = list(engine.cache.fills()) if hasattr(engine.cache, "fills") else []
        num_trades = len(fills) // 2  # Entry + Exit = 2 fills
        
        # Handle NaN
        if math.isnan(sharpe):
            sharpe = -999
        
        return {
            "sharpe": sharpe,
            "pnl": pnl,
            "trades": num_trades,
            "win_rate": win_rate,
            "expectancy": expectancy,
        }
    
    finally:
        engine.dispose()


# ═══════════════════════════════════════════════════════════════════════════════
# OPTUNA OBJECTIVE
# ═══════════════════════════════════════════════════════════════════════════════

def create_objective(
    strategy_cls: type,
    config_cls: type,
    base_params: Dict[str, Any],
    venues_cfg: list,
    cache: DataCache,
    in_sample_end: Optional[datetime] = None,
    min_trades: int = 30,
):
    """Factory function to create the objective with captured context."""
    
    def objective(trial: Trial) -> float:
        """Optuna objective function - returns metric to MAXIMIZE."""
        
        # ═══════════════════════════════════════════════════════════════════
        # SEARCH SPACE - Adjust these ranges based on your strategy
        # ═══════════════════════════════════════════════════════════════════
        
        params = deepcopy(base_params)
        
        # Time Stop: search between 2 and 20 bars
        params["time_stop_bars"] = trial.suggest_int("time_stop_bars", 2, 20)
        
        # Entry Threshold: search between 0.05 and 0.25
        params["xt_entry_threshold"] = trial.suggest_float("xt_entry_threshold", 0.05, 0.25)
        
        # Exit Threshold: search between 0.3 and 0.8
        params["xt_exit_threshold"] = trial.suggest_float("xt_exit_threshold", 0.3, 0.8)
        
        # Variance Quantile: search between 10% and 50%
        params["variance_quantile"] = trial.suggest_float("variance_quantile", 0.1, 0.5)
        
        # StochRSI Length: 7 to 21
        params["stoch_length"] = trial.suggest_int("stoch_length", 7, 21)
        
        # ═══════════════════════════════════════════════════════════════════
        # RUN BACKTEST
        # ═══════════════════════════════════════════════════════════════════
        
        results = run_backtest_trial(
            strategy_cls=strategy_cls,
            config_cls=config_cls,
            params=params,
            venues_cfg=venues_cfg,
            cache=cache,
            in_sample_end=in_sample_end,
        )
        
        # Penalize low trade count (avoid overfitting to few trades)
        if results["trades"] < min_trades:
            return -9999
        
        # Return Sharpe Ratio (maximize)
        return results["sharpe"]
    
    return objective


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Optuna Strategy Optimizer")
    parser.add_argument("config", type=Path, help="Path to strategy config YAML")
    parser.add_argument("--n-trials", type=int, default=100, help="Number of optimization trials")
    parser.add_argument("--min-trades", type=int, default=30, help="Minimum trades per trial")
    parser.add_argument("--in-sample-end", type=str, default=None, 
                        help="End date for in-sample period (YYYY-MM-DD)")
    parser.add_argument("--study-name", type=str, default="cooking_study", help="Optuna study name")
    args = parser.parse_args()
    
    # Load config
    if not args.config.exists():
        logger.error(f"Config not found: {args.config}")
        sys.exit(1)
    
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    
    # Parse in-sample end date
    in_sample_end = None
    if args.in_sample_end:
        in_sample_end = datetime.fromisoformat(args.in_sample_end)
        logger.info(f"📅 In-sample period ends: {in_sample_end}")
    
    # Load strategy class
    import importlib
    strat_cfg = cfg["strategy"]
    strategy_module = importlib.import_module(strat_cfg["module"])
    strategy_cls = getattr(strategy_module, strat_cfg["class"])
    config_cls = getattr(strategy_module, strat_cfg["config_class"])
    
    # Pre-load data
    cache = DataCache()
    cache.load_data(cfg)
    
    # Base params from config
    base_params = strat_cfg.get("params", {})
    venues_cfg = cfg.get("venues", [])
    
    # Create objective
    objective = create_objective(
        strategy_cls=strategy_cls,
        config_cls=config_cls,
        base_params=base_params,
        venues_cfg=venues_cfg,
        cache=cache,
        in_sample_end=in_sample_end,
        min_trades=args.min_trades,
    )
    
    # Create study
    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )
    
    logger.info(f"🚀 Starting optimization with {args.n_trials} trials...")
    logger.info("=" * 60)
    
    # Progress callback
    def callback(study: optuna.Study, trial: optuna.trial.FrozenTrial):
        if trial.number % 10 == 0:
            logger.info(
                f"Trial {trial.number}: Sharpe={trial.value:.4f} | "
                f"Best so far: {study.best_value:.4f}"
            )
    
    # Optimize!
    study.optimize(objective, n_trials=args.n_trials, callbacks=[callback], show_progress_bar=True)
    
    # Results
    print("\n" + "═" * 60)
    print("  🏆 OPTIMIZATION RESULTS")
    print("═" * 60)
    print(f"\n  Best Sharpe Ratio: {study.best_value:.4f}")
    print("\n  Optimal Parameters:")
    for key, value in study.best_params.items():
        if isinstance(value, float):
            print(f"    • {key}: {value:.4f}")
        else:
            print(f"    • {key}: {value}")
    
    # Parameter importance
    try:
        importance = optuna.importance.get_param_importances(study)
        print("\n  Parameter Importance:")
        for param, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(imp * 30)
            print(f"    {param:25} │ {bar} {imp:.1%}")
    except Exception:
        pass
    
    # Save best params to YAML
    output_path = Path("backtest_results") / "best_params.yaml"
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, "w") as f:
        yaml.dump({
            "best_sharpe": study.best_value,
            "best_params": study.best_params,
            "n_trials": args.n_trials,
            "timestamp": datetime.now().isoformat(),
        }, f, default_flow_style=False)
    
    print(f"\n  💾 Best params saved to: {output_path}")
    print("═" * 60)
    
    # Validation hint
    if not args.in_sample_end:
        print("\n⚠️  IMPORTANT: Run Out-of-Sample validation to avoid overfitting!")
        print("   Example: python optimize.py config/strategies/cooking.yaml --in-sample-end 2023-12-31")


if __name__ == "__main__":
    main()
