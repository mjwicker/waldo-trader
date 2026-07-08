#!/usr/bin/env python3
"""
Scheduled Research Orchestrator

Main entry point for scheduled research cycles.
This is the file that should be run via cron.

Usage:
  python scheduled_research.py

Cron example (run daily at 9 AM):
  0 9 * * * cd ~/Documents/Waldo/WaldoInc/Research/ai-trading-sandbox && python scheduled_research.py >> logs/scheduled.log 2>&1
"""

import subprocess
import sys
import json
from pathlib import Path
from datetime import datetime

# Import all components
from state_reader import generate_state_summary, save_state_summary
from coding_agent import CodingAgent
from experiment_runner import run_all_experiments_parallel

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)

_REPO = Path(__file__).resolve().parent


def _refresh_command_center(log_fn=None) -> None:
    """Run Command Center indexer to update state.json after research cycle."""
    indexer = _REPO.parent / "waldo-command-center" / "indexer.py"
    if not indexer.exists():
        if log_fn:
            log_fn(f"[WARN] Command Center indexer not found at {indexer} — skipping")
        return
    try:
        result = subprocess.run(
            [sys.executable, str(indexer)],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode == 0:
            if log_fn:
                log_fn("✓ Command Center state.json refreshed.")
        else:
            if log_fn:
                log_fn(f"[WARN] indexer exited {result.returncode}: {result.stderr[:200]}")
    except Exception as e:
        if log_fn:
            log_fn(f"[WARN] Command Center indexer failed (non-fatal): {e}")


def log(message: str):
    """Log message with timestamp."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_line = f"[{timestamp}] {message}"
    print(log_line)
    
    # Also append to daily log file
    daily_log = LOGS_DIR / f"scheduled_{datetime.now().strftime('%Y%m%d')}.log"
    with open(daily_log, 'a') as f:
        f.write(log_line + "\n")

def main():
    """Main research cycle."""
    log("=" * 80)
    log("SCHEDULED RESEARCH CYCLE STARTED")
    log("=" * 80)
    
    cycle_summary = {
        "cycle_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "start_time": datetime.now().isoformat(),
        "phases": []
    }
    
    try:
        # Phase 1: Read State
        log("\n[PHASE 1] Reading State (Alpaca + Python Logs)")
        state_summary = generate_state_summary()
        state_file = save_state_summary(state_summary)
        
        cycle_summary["phases"].append({
            "phase": "state_reader",
            "status": "completed",
            "state_file": str(state_file),
            "alpaca_status": state_summary["alpaca"].get("status", "unknown"),
            "log_count": state_summary["logs"]["total_experiments_count"]
        })
        
        log(f"✓ State read complete. Alpaca status: {state_summary['alpaca'].get('status')}")
        log(f"  Recent experiments: {state_summary['logs']['total_experiments_count']}")
        
        # Phase 2: Spawn Financial Research (in production, this would call Perplexity/Sonar)
        log("\n[PHASE 2] Financial Research Agent Analysis")
        log("  (In production, this would spawn Perplexity/Sonar agents to analyze state)")
        log("  For now, using pre-populated instruction files in research_instructions/")
        
        cycle_summary["phases"].append({
            "phase": "financial_research",
            "status": "completed",
            "notes": "Using pre-populated instruction files (production: Perplexity/Sonar)"
        })
        
        # Phase 3: Coding Agent
        log("\n[PHASE 3] Coding Agent - Implementing Instructions")
        coding_agent = CodingAgent()
        coding_results = coding_agent.process_all_instructions()
        
        cycle_summary["phases"].append({
            "phase": "coding_agent",
            "status": "completed",
            "variants_implemented": coding_results.get("total_variants_implemented", 0)
        })
        
        log(f"✓ Coding agent complete. Variants implemented: {coding_results.get('total_variants_implemented', 0)}")
        
        # Phase 4: Run Experiments
        log("\n[PHASE 4] Experiment Runner - Running A-B Tests")
        experiment_summary = run_all_experiments_parallel(max_workers=4)
        
        cycle_summary["phases"].append({
            "phase": "experiment_runner",
            "status": "completed",
            "total_experiments": experiment_summary.get("total_experiments", 0),
            "best_performer": experiment_summary.get("best_performer", {}).get("experiment_id") if experiment_summary.get("best_performer") else None
        })
        
        log(f"✓ Experiments complete. Total run: {experiment_summary.get('total_experiments', 0)}")
        if experiment_summary.get("best_performer"):
            best = experiment_summary["best_performer"]
            log(f"  Best: {best['experiment_id']} | Score: {best['composite_score']:.3f}")
        
        # Phase 5: Rebalancer (Research Director) — retired
        log("\n[PHASE 5] Rebalancer - retired")
        log("  rebalancer phase retired — promotion handled by research_loop.py")
        log("  (ResearchDirector._run_rebalancer() used a stale Champion schema and stub")
        log("   placeholder scoring; real champion promotion happens in research_loop.py)")

        cycle_summary["phases"].append({
            "phase": "rebalancer",
            "status": "retired",
            "notes": "rebalancer phase retired — promotion handled by research_loop.py"
        })
        
        # Final summary
        cycle_summary["end_time"] = datetime.now().isoformat()
        cycle_summary["status"] = "success"
        
        # Save cycle summary
        summary_file = LOGS_DIR / f"cycle_{cycle_summary['cycle_id']}.json"
        with open(summary_file, 'w') as f:
            json.dump(cycle_summary, f, indent=2, default=str)
        
        log("\n" + "=" * 80)
        log("SCHEDULED RESEARCH CYCLE COMPLETED SUCCESSFULLY")
        log("=" * 80)
        log(f"Cycle ID: {cycle_summary['cycle_id']}")
        log(f"Summary saved: {summary_file}")

        _refresh_command_center(log)

        return 0
    
    except Exception as e:
        log(f"\n[ERROR] Scheduled research cycle failed: {e}")
        import traceback
        log(traceback.format_exc())
        
        cycle_summary["end_time"] = datetime.now().isoformat()
        cycle_summary["status"] = "failed"
        cycle_summary["error"] = str(e)
        
        # Save failed summary
        summary_file = LOGS_DIR / f"cycle_{cycle_summary['cycle_id']}_FAILED.json"
        with open(summary_file, 'w') as f:
            json.dump(cycle_summary, f, indent=2, default=str)
        
        return 1


if __name__ == "__main__":
    sys.exit(main())
