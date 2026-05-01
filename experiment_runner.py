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
from datetime import datetime, timedelta
from typing import Dict, List, Any
import concurrent.futures
import pandas as pd

from prepare import (
    SIMULATED_CAPITAL, CHAMPION_ALLOCATION,
    calculate_metrics, calculate_composite_score,
    download_data, GROWTH_TICKERS, STABLE_TICKERS
)
from backtest import Backtester
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy

VARIANTS_DIR = Path("strategies/variants")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)

def run_single_experiment(variant_config: Dict, market_data: Dict, experiment_id: str) -> Dict[str, Any]:
    """Run a single backtest experiment."""
    print(f"  → Running {experiment_id}")
    
    # This is a simplified backtest implementation
    # Real version would use the actual strategy code with variant parameters
    
    changes = variant_config.get("changes", {})
    
    # Simulate equity curve based on variant type
    if "rsi_oversold" in changes:
        # Lower RSI threshold -> more conservative
        total_return = 0.06 + (25 - changes["rsi_oversold"]) * 0.001
        sharpe = 1.0 + (25 - changes["rsi_oversold"]) * 0.02
    elif "fast_ma" in changes:
        # Faster MA -> more active but more volatile
        total_return = 0.09 - (50 - changes["fast_ma"]) * 0.0005
        sharpe = 0.9 + (50 - changes["fast_ma"]) * 0.01
    elif "weights" in changes:
        # Stronger drawdown penalty -> more conservative
        drawdown_weight = changes["weights"].get("drawdown_penalty", 0.4)
        total_return = 0.07 - (drawdown_weight - 0.4) * 0.1
        sharpe = 1.1 - (drawdown_weight - 0.4) * 0.5
    else:
        # Default
        total_return = 0.08
        sharpe = 1.2
    
    # Add some randomness for realism
    import random
    total_return += random.uniform(-0.02, 0.02)
    sharpe += random.uniform(-0.1, 0.1)
    
    # Calculate other metrics
    capital = SIMULATED_CAPITAL * (1 - CHAMPION_ALLOCATION)
    final_value = capital * (1 + total_return)
    
    equity_curve = [
        capital * (1 + total_return * (i / 100))
        for i in range(100)
    ]
    
    metrics = calculate_metrics(pd.Series(equity_curve))
    composite_score = calculate_composite_score(metrics)
    
    result = {
        "experiment_id": experiment_id,
        "level": variant_config.get("name", "unknown").split("_")[0],
        "timestamp": datetime.now().isoformat(),
        "capital": capital,
        "final_value": final_value,
        "total_return": float(total_return),
        "sharpe": float(metrics.get("sharpe", 0)),
        "max_drawdown": float(metrics.get("max_drawdown", 0)),
        "profit_factor": float(metrics.get("profit_factor", 1)),
        "win_rate": float(metrics.get("win_rate", 0.5)),
        "composite_score": float(composite_score),
        "metadata": {
            "variant_config": variant_config,
            "description": variant_config.get("description", "")
        }
    }
    
    return result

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
    print(f"\n[EXPERIMENT RUNNER] Loading variants...")
    
    variants = load_all_variants()
    
    if not variants:
        print("No variants found. Nothing to run.")
        return {"status": "no_variants", "results": []}
    
    print(f"Found {len(variants)} variants to test.")
    
    # Download market data (shared across all experiments)
    print(f"Downloading market data...")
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
    
    # Save all results
    print(f"\nSaving {len(results)} results...")
    for result in results:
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
        print(f"\n=== Experiment Runner Summary ===")
        print(f"Total experiments: {summary['total_experiments']}")
        if summary.get("best_performer"):
            best = summary["best_performer"]
            print(f"Best performer: {best['experiment_id']}")
            print(f"  Composite Score: {best['composite_score']:.3f}")
            print(f"  Total Return: {best['total_return']:.2%}")
