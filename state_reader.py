#!/usr/bin/env python3
"""
State Reader - Reads Alpaca data and Python logs before research begins.
This is the first step in every scheduled research cycle.

Note: Pre-fix polluted results are archived to results/_archive_pre_fix/ and
excluded from live stats. This prevents ≈-100% return entries (pre-2026-06-01T23:14:10)
from skewing rolling metrics and champion selection.
"""

import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import pandas as pd

from alpaca_client import AlpacaPaperClient
from prepare import RESULTS_DIR

LOGS_DIR = Path("logs")

def read_alpaca_state() -> Dict[str, Any]:
    """Read current state from Alpaca paper account."""
    try:
        client = AlpacaPaperClient()
        if not client.client:
            return {
                "status": "error",
                "message": "Alpaca client not connected",
                "timestamp": datetime.now().isoformat()
            }
        
        status = client.get_status()
        return {
            "status": "success",
            "account": status["account"],
            "positions": status["positions"],
            "position_count": status["position_count"],
            "timestamp": status["timestamp"]
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat()
        }

def read_python_logs(days_back: int = 7) -> Dict[str, Any]:
    """Read recent experiment logs and results, skipping archived pre-fix polluted results."""
    log_summary = {
        "recent_experiments": [],
        "total_experiments_count": 0,
        "best_performers": {},
        "timestamp": datetime.now().isoformat()
    }

    # Read all result files from the past N days
    cutoff_date = (datetime.now() - pd.Timedelta(days=days_back)).isoformat()

    for result_file in RESULTS_DIR.glob("*.json"):
        try:
            with open(result_file) as f:
                result = json.load(f)
                if result.get("timestamp", "") >= cutoff_date:
                    log_summary["recent_experiments"].append({
                        "experiment_id": result["experiment_id"],
                        "level": result["level"],
                        "composite_score": result["composite_score"],
                        "timestamp": result["timestamp"]
                    })
                    log_summary["total_experiments_count"] += 1
        except Exception as e:
            print(f"Warning: Could not read {result_file}: {e}")
        except (KeyError, TypeError):
            # Skip files without required fields (e.g., SCHEMA.json, current_champion.json)
            pass
    
    # Find best performers by level
    for exp in log_summary["recent_experiments"]:
        level = exp["level"]
        score = exp["composite_score"]
        if level not in log_summary["best_performers"] or score > log_summary["best_performers"][level]["score"]:
            log_summary["best_performers"][level] = {
                "experiment_id": exp["experiment_id"],
                "score": score
            }
    
    return log_summary

def generate_state_summary() -> Dict[str, Any]:
    """Combine Alpaca state and Python logs into one summary."""
    print("\n[STATE READER] Reading current state...")
    
    alpaca_state = read_alpaca_state()
    log_summary = read_python_logs(days_back=7)
    
    summary = {
        "alpaca": alpaca_state,
        "logs": log_summary,
        "generated_at": datetime.now().isoformat(),
        "notes": []
    }
    
    # Add notes based on state
    if alpaca_state.get("status") == "success":
        portfolio_value = alpaca_state["account"].get("portfolio_value", 0)
        settled_cash = alpaca_state["account"].get("buying_power", 0)
        total_cash = alpaca_state["account"].get("cash", 0)
        summary["notes"].append(f"Portfolio value: ${portfolio_value:,.2f}")
        summary["notes"].append(f"Settled cash (deployable): ${settled_cash:,.2f}")
        summary["notes"].append(f"Total cash (incl. unsettled): ${total_cash:,.2f}")
    
    if log_summary["total_experiments_count"] > 0:
        summary["notes"].append(f"Recent experiments: {log_summary['total_experiments_count']}")
    
    return summary

def save_state_summary(summary: Dict):
    """Save state summary for audit purposes."""
    LOGS_DIR.mkdir(exist_ok=True, parents=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filepath = LOGS_DIR / f"state_summary_{timestamp}.json"
    
    with open(filepath, 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print(f"State summary saved: {filepath}")
    return filepath


if __name__ == "__main__":
    summary = generate_state_summary()
    filepath = save_state_summary(summary)
    print("\n=== State Summary ===")
    print(json.dumps(summary, indent=2))
