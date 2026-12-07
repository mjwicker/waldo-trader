#!/usr/bin/env python3
"""
Experiment Runner - Executes all A-B tests in parallel.
Reads variant configurations and runs backtests for each.

Usage:
    # Run backtests only (no Alpaca orders):
    python experiment_runner.py --backtest-only

    # Run full experiments with paper trading (default):
    python experiment_runner.py
"""

import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import concurrent.futures

from prepare import (
    SIMULATED_CAPITAL, CHAMPION_ALLOCATION,
    calculate_composite_score,
    download_data, GROWTH_TICKERS, STABLE_TICKERS
)
from backtest import Backtester
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy

VARIANTS_DIR = Path("strategies/variants")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

# Same order of magnitude as portfolio_/champion Sharpes (~0.5–3). Values above
# this almost always mean a unit/stub bug (e.g. the old linear equity curve).
SHARPE_UNIT_SANITY_BOUND = 20.0


def _market_data_to_historical(market_data: Dict) -> Dict[str, Dict]:
    """Convert download_data DataFrames to Backtester historical_data shape."""
    historical_data: Dict[str, Dict] = {}
    for symbol, df in market_data.items():
        if df is None or getattr(df, "empty", False):
            continue
        close_col = "Close" if "Close" in df.columns else "Adj Close"
        if close_col not in df.columns:
            continue
        historical_data[symbol] = {
            "prices": df[close_col].tolist(),
            "volumes": df["Volume"].tolist() if "Volume" in df.columns else [],
            "timestamps": df.index.tolist(),
        }
    return historical_data


def _strategy_from_variant(variant_config: Dict) -> Any:
    """Build a Momentum or MeanReversion strategy from a variant config."""
    strategy_name = variant_config.get("strategy", "mean_reversion")
    changes = variant_config.get("changes", {}) or {}

    if strategy_name == "momentum":
        base_config = {
            "fast_ma": 10,
            "slow_ma": 30,
            "momentum_period": 20,
            "min_momentum": 1.0,
            "stop_loss_percent": 5.0,
        }
        base_config.update(changes)
        return MomentumStrategy(base_config)

    base_config = {
        "rsi_period": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "bb_length": 20,
        "bb_std": 2.0,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 8.0,
    }
    base_config.update(changes)
    return MeanReversionStrategy(base_config)


def _tag_unit_error(result: Dict[str, Any]) -> Dict[str, Any]:
    """Tag impossible Sharpe scale so audit tools can exclude the row."""
    sharpe = float(result.get("sharpe", 0) or 0)
    if abs(sharpe) > SHARPE_UNIT_SANITY_BOUND:
        result["status"] = "UNIT_ERROR"
        result["status_reason"] = (
            f"sharpe={sharpe:.1f} exceeds sanity bound "
            f"{SHARPE_UNIT_SANITY_BOUND} (unit/stub bug)"
        )
        print(
            f"  [WARN] UNIT_ERROR: {result.get('experiment_id', '?')} "
            f"{result['status_reason']}"
        )
    return result


def run_single_experiment(variant_config: Dict, market_data: Dict, experiment_id: str) -> Dict[str, Any]:
    """Run a single experiment via real Backtester (portfolio-scale Sharpe).

    Previously this path fabricated a smooth linear equity curve and ran
    calculate_metrics on it, producing Sharpe ~500–1300 (near-zero return
    variance × √252). Portfolio/champion paths use Backtester and report
    ~0.5–1.5. This now shares the Backtester path so units match.
    """
    print(f"  → Running {experiment_id}")

    capital = SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION)
    historical_data = _market_data_to_historical(market_data)

    if not historical_data:
        result = {
            "experiment_id": experiment_id,
            "level": str(variant_config.get("name", "unknown")).split("_")[0],
            "timestamp": datetime.now().isoformat(),
            "capital": capital,
            "final_value": capital,
            "total_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "profit_factor": 0.0,
            "win_rate": 0.0,
            "composite_score": 0.0,
            "status": "error",
            "status_reason": "no market data",
            "metadata": {
                "variant_config": variant_config,
                "description": variant_config.get("description", ""),
            },
        }
        return result

    strategy = _strategy_from_variant(variant_config)
    backtester = Backtester(
        strategy=strategy,
        dry_run=True,
        initial_capital=capital,
    )
    bt_result = backtester.run(historical_data)
    metrics = bt_result.get("metrics", {}) or {}

    # Backtester reports percent-scale total_return / max_drawdown / win_rate;
    # exp_* schema historically used decimals for return (and free-form others).
    # Keep total_return as decimal for schema continuity; leave max_drawdown /
    # win_rate in the same units Backtester emits (percent) so they match
    # portfolio_* artifacts written via research_loop.
    total_return_pct = float(metrics.get("total_return", 0) or 0)
    total_return = total_return_pct / 100.0
    sharpe = float(metrics.get("sharpe_ratio", 0) or 0)
    max_drawdown = float(metrics.get("max_drawdown", 0) or 0)
    profit_factor = float(metrics.get("profit_factor", 0) or 0)
    win_rate = float(metrics.get("win_rate", 0) or 0)

    # Composite score expects the prepare.calculate_metrics shape when possible.
    metrics_for_score = {
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "profit_factor": profit_factor if profit_factor != float("inf") else 10.0,
        "win_rate": win_rate / 100.0 if win_rate > 1.0 else win_rate,
        "total_return": total_return,
    }
    try:
        composite_score = float(calculate_composite_score(metrics_for_score))
    except Exception:
        composite_score = max(sharpe, 0.0)

    final_value = capital * (1 + total_return)

    result = {
        "experiment_id": experiment_id,
        "level": str(variant_config.get("name", "unknown")).split("_")[0],
        "timestamp": datetime.now().isoformat(),
        "capital": capital,
        "final_value": final_value,
        "total_return": float(total_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "profit_factor": float(profit_factor) if profit_factor != float("inf") else 999.0,
        "win_rate": float(win_rate),
        "composite_score": float(composite_score),
        "status": "ok",
        "metadata": {
            "variant_config": variant_config,
            "description": variant_config.get("description", ""),
            # BacktestMetrics.to_dict() names the count total_trades.
            "total_trades": int(metrics.get("total_trades", 0) or 0),
        },
    }
    return _tag_unit_error(result)

def load_all_variants() -> List[Dict]:
    """Load all variant configurations."""
    variants = []
    
    for variant_file in VARIANTS_DIR.glob("*.json"):
        try:
            with open(variant_file) as f:
                config = json.load(f)
                config["source_file"] = str(variant_file)
                variants.append(config)
        except Exception as e:
            print(f"Warning: Could not load {variant_file}: {e}")
    
    return variants

def run_all_experiments_parallel(max_workers: int = 4) -> Dict[str, Any]:
    """Run all experiments in parallel."""
    print("\n[EXPERIMENT RUNNER] Loading variants...")
    
    variants = load_all_variants()
    
    if not variants:
        print("No variants found. Nothing to run.")
        return {"status": "no_variants", "results": []}
    
    print(f"Found {len(variants)} variants to test.")
    
    # Download market data (shared across all experiments)
    print("Downloading market data...")
    market_data = {}
    market_data.update(download_data(GROWTH_TICKERS))
    market_data.update(download_data(STABLE_TICKERS))
    
    # Run experiments in parallel
    print(f"Running {len(variants)} experiments with {max_workers} workers...")
    
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_variant = {
            executor.submit(
                run_single_experiment,
                variant,
                market_data,
                f"exp_{variant['name']}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
            ): variant
            for variant in variants
        }
        
        for future in concurrent.futures.as_completed(future_to_variant):
            variant = future_to_variant[future]
            try:
                result = future.result()
                results.append(result)
                print(f"  ✓ Completed: {result['experiment_id']} | Score: {result['composite_score']:.3f}")
            except Exception as e:
                print(f"  ✗ Failed for {variant['name']}: {e}")
    
    # Save all results (re-apply unit guard so bad rows never land untagged)
    print(f"\nSaving {len(results)} results...")
    for result in results:
        result = _tag_unit_error(result)
        result_file = RESULTS_DIR / f"{result['experiment_id']}.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)
    
    # Find best performer
    best_result = max(results, key=lambda r: r["composite_score"]) if results else None
    
    summary = {
        "timestamp": datetime.now().isoformat(),
        "total_experiments": len(results),
        "results": results,
        "best_performer": best_result,
        "market_data_loaded": len(market_data)
    }
    
    return summary


def run_backtest_only() -> None:
    """
    Run backtests using the Backtester class without placing Alpaca orders.
    Fetches historical data, runs backtests on strategy variants, prints metrics, and exits.
    """
    print("\n" + "="*60)
    print("BACKTEST-ONLY MODE")
    print("="*60)
    print("\nDownloading market data...")
    
    # Download historical data
    market_data = {}
    market_data.update(download_data(GROWTH_TICKERS))
    market_data.update(download_data(STABLE_TICKERS))
    print(f"Loaded {len(market_data)} symbols of market data")
    
    # Convert DataFrames to the format expected by Backtester
    historical_data = {}
    for symbol, df in market_data.items():
        historical_data[symbol] = {
            "prices": df["Close"].tolist() if "Close" in df.columns else df["Adj Close"].tolist(),
            "volumes": df["Volume"].tolist() if "Volume" in df.columns else [],
            "timestamps": df.index.tolist()
        }
    
    # Load variants
    variants = load_all_variants()
    if not variants:
        print("No variants found. Nothing to run.")
        return
    
    print(f"Found {len(variants)} variants to backtest.\n")
    
    # Run backtest for each variant
    all_results = []
    for variant in variants:
        variant_name = variant.get("name", "unknown")
        strategy_name = variant.get("strategy", "mean_reversion")
        changes = variant.get("changes", {})
        
        print(f"→ Backtesting {variant_name} ({strategy_name})...")
        
        # Create strategy instance based on strategy name
        if strategy_name == "momentum":
            base_config = {
                "fast_ma_period": 10,
                "slow_ma_period": 30,
                "rsi_period": 14,
                "rsi_overbought": 70,
                "rsi_oversold": 30,
                "stop_loss_percent": 5.0,
                "take_profit_percent": 10.0
            }
            # Apply variant changes
            base_config.update(changes)
            strategy = MomentumStrategy(base_config)
        else:
            # Default to mean reversion
            base_config = {
                "rsi_period": 14,
                "rsi_oversold": 30,
                "rsi_overbought": 70,
                "bb_length": 20,
                "bb_std": 2.0,
                "macd_fast": 12,
                "macd_slow": 26,
                "macd_signal": 9,
                "stop_loss_percent": 5.0,
                "take_profit_percent": 8.0
            }
            # Apply variant changes
            base_config.update(changes)
            strategy = MeanReversionStrategy(base_config)
        
        # Create backtester (dry_run=True for backtesting only)
        capital = SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION)
        backtester = Backtester(
            strategy=strategy,
            dry_run=True,
            initial_capital=capital
        )
        
        # Run backtest
        result = backtester.run(historical_data)
        metrics = result["metrics"]
        
        # Format result in our schema
        run_id = f"bt_{variant_name}_{datetime.now().strftime('%Y%m%d%H%M%S')}"
        trades = result.get("trades", [])
        
        # Convert trades to schema format (entry/exit pairs)
        formatted_trades = []
        for trade in trades:
            formatted_trades.append({
                "symbol": trade.get("symbol", ""),
                "entry_price": trade.get("price", 0) if trade.get("action") == "buy" else 0,
                "exit_price": trade.get("price", 0) if trade.get("action") == "sell" else 0,
                "quantity": trade.get("quantity", 0),
                "pnl": trade.get("pnl", 0),
                "timestamp": trade.get("timestamp", "")
            })
        
        backtest_result = {
            "run_id": run_id,
            "strategy": strategy_name,
            "params": changes,
            "metrics": {
                "sharpe": float(metrics.get("sharpe_ratio", 0)),
                "max_dd": float(metrics.get("max_drawdown", 0)) / 100.0,  # Convert to decimal
                "win_rate": float(metrics.get("win_rate", 0)) / 100.0,  # Convert to decimal
                "profit_factor": float(metrics.get("profit_factor", 0)),
                "total_return": float(metrics.get("total_return", 0)) / 100.0,  # Convert to decimal
                "avg_trade_duration": float(metrics.get("avg_trade_duration_seconds", 0))
            },
            "trades": formatted_trades,
            "timestamp": datetime.now().isoformat()
        }
        
        all_results.append(backtest_result)
        
        # Print metrics for this variant
        print(f"  ✓ {variant_name}")
        print(f"    Sharpe: {backtest_result['metrics']['sharpe']:.3f} | "
              f"Return: {backtest_result['metrics']['total_return']:.2%} | "
              f"Win Rate: {backtest_result['metrics']['win_rate']:.2%} | "
              f"Max DD: {backtest_result['metrics']['max_dd']:.2%}")
        print()
    
    # Save all results
    print("="*60)
    print(f"Saving {len(all_results)} backtest results...")
    for result in all_results:
        result_file = RESULTS_DIR / f"backtest_{result['run_id']}.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2, default=str)
    
    # Find best performer
    if all_results:
        best = max(all_results, key=lambda r: r["metrics"]["sharpe"])
        print(f"\nBest: {best['run_id']} with Sharpe {best['metrics']['sharpe']:.3f}")
    
    print("\n" + "="*60)
    print("Backtest complete. No Alpaca orders placed.")
    print("="*60 + "\n")


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Experiment Runner for WaldoTrader")
    parser.add_argument(
        "--backtest-only",
        action="store_true",
        help="Run backtests only without placing Alpaca orders"
    )
    args = parser.parse_args()
    
    if args.backtest_only:
        # Run backtest-only mode
        run_backtest_only()
    else:
        # Run full experiments (paper trading via Alpaca)
        summary = run_all_experiments_parallel(max_workers=4)
        print("\n=== Experiment Runner Summary ===")
        print(f"Total experiments: {summary['total_experiments']}")
        if summary.get("best_performer"):
            best = summary["best_performer"]
            print(f"Best performer: {best['experiment_id']}")
            print(f"  Composite Score: {best['composite_score']:.3f}")
            print(f"  Total Return: {best['total_return']:.2%}")
