#!/usr/bin/env python3
"""
Scheduled Research Orchestrator

Main entry point for scheduled research cycles (Sunday cron).

Phases:
  1. State reader (Alpaca + recent logs)
  2. Financial research agent (stub / instruction files)
  3. Coding agent (variant template writes — strategy field required)
  4. Experiment runner — diagnostics only (exp_* never promotes champion)
  5. ResearchLoop — real portfolio backtests; sole champion promotion path

Env:
  WALDO_TRADER_RESEARCH_RUNS        default 12
  WALDO_TRADER_RESEARCH_STRATEGIES  comma list, default "momentum,mean_reversion,meta".
                                     "meta" is a special token: routed to
                                     ResearchLoop.run_meta() instead of run() (TR-4
                                     meta-config evolution has no leaf strategy_name).

Usage:
  python scheduled_research.py

Cron (canonical):
  0 18 * * 0 cd ~/Documents/Waldo/WaldoTrader && venv/bin/python scheduled_research.py >> logs/scheduled_$(date +\\%Y\\%m\\%d).log 2>&1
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
from research_loop import ResearchLoop
from logging_utils import emit_event, job_context

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_DIR = Path("results")

_REPO = Path(__file__).resolve().parent

# Sunday Phase 5: real promotion via ResearchLoop only (never exp_* / ResearchDirector).
# Bound wall-clock on constrained hardware; override with env WALDO_TRADER_RESEARCH_RUNS.
import os
_DEFAULT_RESEARCH_RUNS = int(os.environ.get("WALDO_TRADER_RESEARCH_RUNS", "12"))
_DEFAULT_RESEARCH_STRATEGIES = os.environ.get(
    "WALDO_TRADER_RESEARCH_STRATEGIES", "momentum,mean_reversion,meta"
).strip()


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
    with job_context("scheduled_research") as ctx:
        return _run_scheduled_cycle(ctx)


def _run_scheduled_cycle(ctx) -> int:
    """Body of the scheduled research cycle (wrapped by job_context)."""
    log("=" * 80)
    log("SCHEDULED RESEARCH CYCLE STARTED")
    log(f"corr_id: {ctx.corr_id}")
    log("=" * 80)

    cycle_summary = {
        "cycle_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "start_time": datetime.now().isoformat(),
        "corr_id": ctx.corr_id,
        "phases": []
    }

    def _phase_event(phase: str, status: str, message: str = "", **metrics):
        emit_event(
            "JOB_END" if status == "completed" else "JOB_FAIL",
            job="scheduled_research",
            severity="INFO" if status == "completed" else "ERROR",
            message=message or f"phase {phase}: {status}",
            phase=phase,
            corr_id=ctx.corr_id,
            metrics={"phase_status": status, **metrics},
        )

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
        _phase_event(
            "state_reader", "completed",
            f"alpaca={state_summary['alpaca'].get('status')}",
            alpaca_status=state_summary["alpaca"].get("status", "unknown"),
        )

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
        _phase_event("financial_research", "completed", "stub / instruction files")

        # Phase 3: Coding Agent
        log("\n[PHASE 3] Coding Agent - Implementing Instructions")
        coding_agent = CodingAgent()
        coding_results = coding_agent.process_all_instructions()

        cycle_summary["phases"].append({
            "phase": "coding_agent",
            "status": "completed",
            "variants_implemented": coding_results.get("total_variants_implemented", 0)
        })
        _phase_event(
            "coding_agent", "completed",
            f"variants={coding_results.get('total_variants_implemented', 0)}",
            variants=coding_results.get("total_variants_implemented", 0),
        )

        log(f"✓ Coding agent complete. Variants implemented: {coding_results.get('total_variants_implemented', 0)}")

        # Phase 4: Run Experiments (diagnostics only — NEVER used for champion promotion)
        log("\n[PHASE 4] Experiment Runner - Running A-B Tests (diagnostics only)")
        log("  Note: exp_* scores are NOT promotion candidates. Champion writes only via Phase 5 ResearchLoop.")
        experiment_summary = run_all_experiments_parallel(max_workers=4)

        cycle_summary["phases"].append({
            "phase": "experiment_runner",
            "status": "completed",
            "total_experiments": experiment_summary.get("total_experiments", 0),
            "best_performer": experiment_summary.get("best_performer", {}).get("experiment_id") if experiment_summary.get("best_performer") else None,
            "notes": "diagnostics only — not used for champion promotion",
        })
        _phase_event(
            "experiment_runner", "completed",
            f"experiments={experiment_summary.get('total_experiments', 0)}",
            total_experiments=experiment_summary.get("total_experiments", 0),
        )

        log(f"✓ Experiments complete. Total run: {experiment_summary.get('total_experiments', 0)}")
        if experiment_summary.get("best_performer"):
            best = experiment_summary["best_performer"]
            log(f"  Best (diagnostic): {best['experiment_id']} | Score: {best['composite_score']:.3f}")
            if best.get("status") == "UNIT_ERROR" or abs(float(best.get("sharpe") or 0)) > 20:
                log("  [WARN] Best diagnostic sharpe looks unit-invalid — ignored for promotion (Phase 5 only)")

        # Phase 5: Real champion path — ResearchLoop only (never ResearchDirector / exp_*)
        log("\n[PHASE 5] ResearchLoop — portfolio backtests + conditional champion promotion")
        champion_path = RESULTS_DIR / "current_champion.json"
        champion_before = None
        if champion_path.exists():
            try:
                with open(champion_path) as fh:
                    champion_before = json.load(fh)
            except Exception as exc:
                log(f"  [WARN] could not read current champion before Phase 5: {exc}")

        strategies = [
            s.strip()
            for s in _DEFAULT_RESEARCH_STRATEGIES.split(",")
            if s.strip()
        ] or ["momentum"]
        research_runs = max(1, _DEFAULT_RESEARCH_RUNS)
        phase5_details: list[dict] = []
        any_promoted = False

        for strategy_name in strategies:
            log(
                f"  → ResearchLoop strategy={strategy_name!r} runs={research_runs} "
                f"(env WALDO_TRADER_RESEARCH_RUNS / WALDO_TRADER_RESEARCH_STRATEGIES)"
            )
            try:
                is_meta = strategy_name == "meta"
                loop = ResearchLoop(
                    # run_meta() doesn't use strategy_name for leaf variant
                    # selection (it mutates meta_config instead) — "momentum"
                    # here is inert, matching the CLI's own --meta behavior.
                    strategy_name="momentum" if is_meta else strategy_name,
                    runs=research_runs,
                    output_dir=RESULTS_DIR,
                )
                summary = loop.run_meta() if is_meta else loop.run()
                detail = {
                    "strategy": strategy_name,
                    "status": "completed",
                    "total_runs": summary.get("total_runs"),
                    "keep_count": summary.get("keep_count"),
                    "discard_count": summary.get("discard_count"),
                    "crash_count": summary.get("crash_count"),
                    "best_sharpe": None,
                    "best_score": None,
                    "promoted": False,
                }
                completed = [
                    r
                    for r in summary.get("all_results", [])
                    if r.get("status") in ("keep", "discard")
                ]
                if completed:
                    best_r = max(completed, key=lambda r: r.get("composite_score", 0) or 0)
                    detail["best_sharpe"] = best_r.get("sharpe")
                    detail["best_score"] = best_r.get("composite_score")
                log(
                    f"  ✓ {strategy_name}: keep={detail['keep_count']} "
                    f"discard={detail['discard_count']} crash={detail['crash_count']} "
                    f"best_score={detail['best_score']}"
                )
                phase5_details.append(detail)
            except Exception as exc:
                log(f"  ✗ ResearchLoop failed for {strategy_name}: {exc}")
                phase5_details.append({
                    "strategy": strategy_name,
                    "status": "failed",
                    "error": str(exc),
                })
                emit_event(
                    "JOB_FAIL",
                    job="scheduled_research",
                    severity="ERROR",
                    message=f"ResearchLoop failed for {strategy_name}: {exc}",
                    phase="research_loop",
                    corr_id=ctx.corr_id,
                    error_class=type(exc).__name__,
                )

        champion_after = None
        if champion_path.exists():
            try:
                with open(champion_path) as fh:
                    champion_after = json.load(fh)
            except Exception as exc:
                log(f"  [WARN] could not read current champion after Phase 5: {exc}")

        if champion_after and champion_before:
            any_promoted = (
                champion_after.get("version") != champion_before.get("version")
                or champion_after.get("run_id") != champion_before.get("run_id")
                or champion_after.get("last_updated") != champion_before.get("last_updated")
            )
        elif champion_after and not champion_before:
            any_promoted = True

        for d in phase5_details:
            if d.get("status") == "completed":
                d["promoted"] = any_promoted  # cycle-level; true if any write occurred

        phase5_status = "completed"
        if any(d.get("status") == "failed" for d in phase5_details):
            phase5_status = "partial_failure" if any(
                d.get("status") == "completed" for d in phase5_details
            ) else "failed"
        if any_promoted:
            log(
                f"  ★ Champion updated: version={champion_after.get('version') if champion_after else '?'} "
                f"score={champion_after.get('composite_score') if champion_after else '?'}"
            )
            # PROMOTE_OK + STRATEGY_PROMOTED audit emitted from ResearchLoop._update_champion
        else:
            log("  ○ No champion promotion this cycle (best score did not beat incumbent)")
            emit_event(
                "PROMOTE_SKIP",
                job="scheduled_research",
                severity="INFO",
                message="no champion promotion this cycle",
                phase="research_loop",
                corr_id=ctx.corr_id,
            )

        cycle_summary["phases"].append({
            "phase": "research_loop",
            "status": phase5_status,
            "promotion": "promoted" if any_promoted else "no_promote",
            "runs": research_runs,
            "strategies": strategies,
            "details": phase5_details,
            "notes": (
                "Real portfolio backtests via ResearchLoop. "
                "exp_* Phase 4 results are never used for promotion."
            ),
        })
        _phase_event(
            "research_loop",
            "completed" if phase5_status != "failed" else "failed",
            f"promotion={'promoted' if any_promoted else 'no_promote'}",
            phase5_status=phase5_status,
            promoted=any_promoted,
        )

        # Final summary
        cycle_summary["end_time"] = datetime.now().isoformat()
        # Overall success if Phase 5 did not fully fail (no_promote is still success)
        cycle_summary["status"] = "success" if phase5_status != "failed" else "failed"
        cycle_summary["champion_promoted"] = any_promoted
        ctx.metrics.update({
            "cycle_id": cycle_summary["cycle_id"],
            "status": cycle_summary["status"],
            "promoted": any_promoted,
        })
        if cycle_summary["status"] == "failed":
            ctx.ok = False

        # Save cycle summary
        summary_file = LOGS_DIR / f"cycle_{cycle_summary['cycle_id']}.json"
        with open(summary_file, 'w') as f:
            json.dump(cycle_summary, f, indent=2, default=str)

        log("\n" + "=" * 80)
        log("SCHEDULED RESEARCH CYCLE COMPLETED SUCCESSFULLY")
        log("=" * 80)
        log(f"Cycle ID: {cycle_summary['cycle_id']}")
        log(f"Summary saved: {summary_file}")

        try:
            from security.lifecycle import try_append_lifecycle
            try_append_lifecycle(
                "RESEARCH_CYCLE",
                {
                    "cycle_id": cycle_summary["cycle_id"],
                    "status": cycle_summary["status"],
                    "champion_promoted": any_promoted,
                    "corr_id": ctx.corr_id,
                },
                job="scheduled_research",
            )
        except Exception:
            pass

        _refresh_command_center(log)

        return 0 if cycle_summary["status"] != "failed" else 1

    except Exception as e:
        log(f"\n[ERROR] Scheduled research cycle failed: {e}")
        import traceback
        log(traceback.format_exc())

        cycle_summary["end_time"] = datetime.now().isoformat()
        cycle_summary["status"] = "failed"
        cycle_summary["error"] = str(e)
        ctx.ok = False
        ctx.metrics["error"] = str(e)

        # Save failed summary
        summary_file = LOGS_DIR / f"cycle_{cycle_summary['cycle_id']}_FAILED.json"
        with open(summary_file, 'w') as f:
            json.dump(cycle_summary, f, indent=2, default=str)

        try:
            from security.lifecycle import try_append_lifecycle
            try_append_lifecycle(
                "RESEARCH_CYCLE",
                {
                    "cycle_id": cycle_summary.get("cycle_id"),
                    "status": "failed",
                    "error": str(e)[:300],
                    "corr_id": ctx.corr_id,
                },
                job="scheduled_research",
            )
        except Exception:
            pass

        return 1


if __name__ == "__main__":
    sys.exit(main())
