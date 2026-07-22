#!/usr/bin/env python3
"""
State Reader - Reads Alpaca data and Python logs before research begins.
This is the first step in every scheduled research cycle.

Broker data path (TR-BROKER-3):
  - Default ``BROKER_DATA_PATH=direct`` keeps the existing AlpacaPaperClient path.
  - ``BROKER_DATA_PATH=mcp`` uses broker_mcp.client (optional MCP socket path).
  Returned account/positions dict shape is identical so research_loop / agents /
  director stay unchanged.

Note: Pre-fix polluted results are archived to results/_archive_pre_fix/ and
excluded from live stats. This prevents ≈-100% return entries (pre-2026-06-01T23:14:10)
from skewing rolling metrics and champion selection.
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any
import pandas as pd

from alpaca_client import AlpacaPaperClient
from prepare import RESULTS_DIR

LOGS_DIR = Path("logs")

# TR-BROKER-3: "direct" (default) | "mcp"
# Env BROKER_DATA_PATH overrides; unknown values fall back to direct.
_DEFAULT_BROKER_DATA_PATH = "direct"


def _broker_data_path() -> str:
    raw = (os.environ.get("BROKER_DATA_PATH") or _DEFAULT_BROKER_DATA_PATH).strip().lower()
    if raw in ("mcp", "direct"):
        return raw
    return _DEFAULT_BROKER_DATA_PATH


def read_broker_state_mcp() -> Dict[str, Any]:
    """Read broker account/positions via Generic Broker MCP client (Phase 3).

    Shape matches read_alpaca_state() success/error envelopes so callers that
    only look at status/account/positions/position_count keep working.
    """
    try:
        from broker_mcp.client import read_broker_state

        status = read_broker_state(use_mcp=True)
        return {
            "status": "success",
            "account": status.get("account", {}),
            "positions": status.get("positions", []),
            "position_count": status.get(
                "position_count",
                len(status.get("positions") or []),
            ),
            "timestamp": datetime.now().isoformat(),
            "source": "mcp",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat(),
            "source": "mcp",
        }


def read_alpaca_state() -> Dict[str, Any]:
    """Read current state from Alpaca paper account (direct path)."""
    try:
        client = AlpacaPaperClient()
        if not client.client:
            return {
                "status": "error",
                "message": "Alpaca client not connected",
                "timestamp": datetime.now().isoformat(),
                "source": "direct",
            }
        
        status = client.get_status()
        return {
            "status": "success",
            "account": status["account"],
            "positions": status["positions"],
            "position_count": status["position_count"],
            "timestamp": status["timestamp"],
            "source": "direct",
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "timestamp": datetime.now().isoformat(),
            "source": "direct",
        }


def read_broker_state() -> Dict[str, Any]:
    """Config-routed broker state: direct Alpaca (default) or MCP socket path.

    Set BROKER_DATA_PATH=mcp to use the optional MCP integration. Default and
    any unrecognized value keep the historical direct path.
    """
    if _broker_data_path() == "mcp":
        return read_broker_state_mcp()
    return read_alpaca_state()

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
    """Combine broker state and Python logs into one summary."""
    print("\n[STATE READER] Reading current state...")
    
    # TR-BROKER-3: dual-path reader (default direct). Key remains "alpaca" for
    # backward-compatible consumers of the summary JSON shape.
    alpaca_state = read_broker_state()
    log_summary = read_python_logs(days_back=7)
    
    summary = {
        "alpaca": alpaca_state,
        "logs": log_summary,
        "generated_at": datetime.now().isoformat(),
        "broker_data_path": _broker_data_path(),
        "notes": []
    }
    
    # Add notes based on state
    if alpaca_state.get("status") == "success":
        account = alpaca_state.get("account") or {}
        portfolio_value = account.get("portfolio_value", 0)
        settled_cash = account.get("buying_power", 0)
        total_cash = account.get("cash", 0)
        try:
            summary["notes"].append(f"Portfolio value: ${float(portfolio_value):,.2f}")
            summary["notes"].append(f"Settled cash (deployable): ${float(settled_cash):,.2f}")
            summary["notes"].append(f"Total cash (incl. unsettled): ${float(total_cash):,.2f}")
        except (TypeError, ValueError):
            summary["notes"].append(f"Account keys present: {list(account.keys())[:8]}")
        src = alpaca_state.get("source")
        if src:
            summary["notes"].append(f"Broker data path: {src}")
    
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
