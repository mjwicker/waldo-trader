#!/usr/bin/env python3
"""
Trading AutoResearch - prepare.py
Fixed utilities. Do NOT modify this file.
The research agents are only allowed to edit strategy_trainer.py and program.md.
"""

import time

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
from datetime import datetime
import json
from dataclasses import dataclass
from typing import Dict, List, Any

# ========================= CONFIG =========================
SIMULATED_CAPITAL = 100_000.0
CHAMPION_ALLOCATION = 0.5  # 50% Champion, 50% Experimental Lab
DATA_CACHE_DIR = Path("data")
DATA_MAX_AGE_HOURS = 20   # refresh cache if older than this (covers weekends: Fri→Mon = 72h)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)
DATA_CACHE_DIR.mkdir(exist_ok=True, parents=True)

# Default tickers for different segments
GROWTH_TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AMD"]
STABLE_TICKERS = ["AAPL", "MSFT", "JNJ", "PG", "KO"]

@dataclass
class ExperimentResult:
    experiment_id: str
    level: str
    timestamp: str
    capital: float
    final_value: float
    total_return: float
    sharpe: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    composite_score: float
    metadata: Dict

def download_data(tickers: List[str], period: str = "2y") -> Dict:
    """Download historical data for backtesting."""
    data = {}
    max_age_seconds = DATA_MAX_AGE_HOURS * 3600
    for ticker in tickers:
        cache_file = DATA_CACHE_DIR / f"{ticker}_{period}.csv"
        cache_fresh = (
            cache_file.exists()
            and (time.time() - cache_file.stat().st_mtime) < max_age_seconds
        )
        if cache_fresh:
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
            if df.index.name != 'Date':
                df.index.name = 'Date'
        else:
            df = yf.download(ticker, period=period, progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.to_csv(cache_file)
        data[ticker] = df
    return data

def calculate_metrics(equity_curve: pd.Series) -> Dict:
    """Calculate standard trading metrics from equity curve."""
    returns = equity_curve.pct_change().dropna()
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0
    
    if len(returns) < 2:
        return {"error": "Insufficient data"}
    
    sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0.0
    
    # Max drawdown
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = drawdown.min()
    
    # Simple profit factor and win rate (needs improvement later)
    winning_days = returns[returns > 0]
    losing_days = returns[returns < 0]
    profit_factor = winning_days.sum() / abs(losing_days.sum()) if len(losing_days) > 0 else float('inf')
    win_rate = len(winning_days) / len(returns) if len(returns) > 0 else 0.0
    
    return {
        "total_return": float(total_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "profit_factor": float(profit_factor),
        "win_rate": float(win_rate),
    }

def calculate_composite_score(metrics: Dict, weights: Dict = None) -> float:
    """Custom composite success metric - this is one of the levels that can evolve."""
    if weights is None:
        weights = {
            "sharpe": 0.25,
            "profit_factor": 0.20,
            "win_rate": 0.15,
            "drawdown_penalty": 0.40
        }
    
    score = 0.0
    score += weights.get("sharpe", 0.25) * min(metrics.get("sharpe", 0.0), 3.0)  # cap at 3.0
    score += weights.get("profit_factor", 0.20) * min(metrics.get("profit_factor", 1.0), 5.0)
    score += weights.get("win_rate", 0.15) * metrics.get("win_rate", 0.0)
    
    # Drawdown penalty (inverted)
    dd = abs(metrics.get("max_drawdown", 0.0))
    score += weights.get("drawdown_penalty", 0.40) * (1.0 - min(dd, 0.5) * 2)
    
    return float(score)

def save_result(result: ExperimentResult):
    """Save experiment result to disk."""
    filepath = RESULTS_DIR / f"{result.experiment_id}.json"
    with open(filepath, 'w') as f:
        json.dump(result.__dict__, f, indent=2, default=str)
    print(f"Result saved: {result.experiment_id} | Composite: {result.composite_score:.4f}")

print("✅ prepare.py loaded - Trading AutoResearch framework ready.")
print(f"Simulated Capital: ${SIMULATED_CAPITAL:,.0f} | Champion Alloc: {CHAMPION_ALLOCATION*100}%")
