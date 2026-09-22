"""Run every registered VectorFlow strategy on the same window and print real
risk-adjusted metrics (Sortino included). Uses the repo's own engine + data."""
# ruff: noqa: E402
import warnings



def main() -> int:
    global RANGE, rows

    warnings.filterwarnings("ignore")

    from vectorflow.cli import StrategyEngine
    from vectorflow.core.portfolio_builder import get_available_strategies

    RANGE = "2y"

    rows = []
    for name in get_available_strategies():
        try:
            eng = StrategyEngine(name)
            eng.load_data(time_range=RANGE)
            params = eng.config.get("parameters", {})
            p = eng.run_backtest(params)
            rows.append(
                {
                    "strategy": name,
                    "sortino": float(p.sortino_ratio()),
                    "sharpe": float(p.sharpe_ratio()),
                    "total_return_pct": float(p.total_return()) * 100.0,
                    "max_dd_pct": float(p.max_drawdown()) * 100.0,
                    "trades": int(len(p.trades.records)),
                    "calmar": float(p.calmar_ratio()) if p.calmar_ratio() == p.calmar_ratio() else float("nan"),
                }
            )
        except Exception as exc:  # noqa: BLE001
            rows.append({"strategy": name, "error": f"{type(exc).__name__}: {str(exc)[:90]}"})

    print("\n=== SORTINO / RISK-ADJUSTED (window=%s) ===" % RANGE)
    print(f"{'strategy':26} {'Sortino':>8} {'Sharpe':>7} {'Return%':>9} {'MaxDD%':>8} {'Trades':>7}")
    for r in sorted(rows, key=lambda x: x.get("sortino", -999), reverse=True):
        if "error" in r:
            print(f"{r['strategy']:26} ERROR  {r['error']}")
        else:
            print(
                f"{r['strategy']:26} {r['sortino']:8.3f} {r['sharpe']:7.3f} "
                f"{r['total_return_pct']:9.2f} {r['max_dd_pct']:8.2f} {r['trades']:7d}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
