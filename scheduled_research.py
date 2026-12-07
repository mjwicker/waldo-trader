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
  WALDO_TRADER_RESET_INTRA          1/true: ignore stored intra-champion scores
                                     this cycle (same as research_loop --reset-intra).
  WALDO_TRADER_PROMOTE_ONLY         family name: only that family may write
                                     live current_champion.json (intra files still
                                     update). Example: meta

Usage:
  python scheduled_research.py

Cron (canonical):
  0 18 * * 0 cd ~/Documents/Waldo/WaldoTrader && NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=~/Documents/Waldo/WaldoTrader/logs/numba_cache $HOME/.local/bin/uv run python scheduled_research.py >> logs/scheduled_$(date +\\%Y\\%m\\%d).log 2>&1

  NUMBA_NUM_THREADS=1 alone did not fix the Sunday segfaults (still occurred
  2026-07-19, 2026-07-26, 2026-08-02) — kept here because it's still a sane
  guard against unrelated numba threading-layer issues, but the actual fix is
  the `uv run` migration + NUMBA_CACHE_DIR + the in-process warmup below
  (_numba_warmup), which moves the first, fragile JIT compile off of Phase 4's
  worker threads entirely.

  Phase 5 backtests run in a process pool (T-TRADER-BT-PARALLEL-1) sized by
  WALDO_TRADER_BT_WORKERS (default 5; 1 = the old serial path). Workers are
  forked after the warmup so they inherit the compiled numba state, and each
  keeps NUMBA_NUM_THREADS=1 so five workers do not oversubscribe the cores.

  `uv run` resolves the managed project venv the same way manual runs do (manual
  runs have always worked fine; the old `venv/bin/python` invocation used a
  different, drifted interpreter under cron's minimal environment — no DISPLAY,
  different ulimits, systemd cgroup constraints — and that mismatch is the
  suspected root cause of the Sunday 18:00 segfaults during numba's first JIT
  compile, TR-CRON-FIX-1). NUMBA_CACHE_DIR pins the JIT cache to a writable path
  inside the project tree so it survives across cron invocations instead of
  falling back to numba's default (which can land somewhere cron's minimal
  environment can't write to, forcing a full recompile — and another
  first-compile race — every single Sunday).
"""

import json
import os
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# Pin the numba JIT cache to a writable path inside the project tree before
# any module that transitively imports numba (pandas-ta, imported by the
# strategies package) gets a chance to initialize it with its own default
# location — see TR-CRON-FIX-1 / module docstring above.
_REPO = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(_REPO / "logs" / "numba_cache"))
Path(os.environ["NUMBA_CACHE_DIR"]).mkdir(parents=True, exist_ok=True)

# Import all components
from coding_agent import CodingAgent
from experiment_runner import run_all_experiments_parallel
from logging_utils import emit_event, job_context
from research_loop import BT_WORKERS_ENV, ResearchLoop, elect_live_champion, get_bt_workers
from state_reader import generate_state_summary, save_state_summary

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True, parents=True)
RESULTS_DIR = Path("results")

# Sunday Phase 5: real promotion via ResearchLoop only (never exp_* / ResearchDirector).
# Bound wall-clock on constrained hardware; override with env WALDO_TRADER_RESEARCH_RUNS.
_DEFAULT_RESEARCH_RUNS = int(os.environ.get("WALDO_TRADER_RESEARCH_RUNS", "12"))
_DEFAULT_RESEARCH_STRATEGIES = os.environ.get(
    "WALDO_TRADER_RESEARCH_STRATEGIES", "momentum,mean_reversion,meta"
).strip()


# ---------------------------------------------------------------------------
# Resume + SIGTERM (T-TRADER-RESEARCH-SERVICE-1)
#
# The Sunday run is a systemd user service (scripts/waldotrader-research.*).
# A stop, a reboot or a manual kill must not leave a JOB_START without a
# JOB_END, and a restart the same day must continue instead of redoing the
# strategies that already finished.
#
# Granularity is one strategy. A per-strategy checkpoint file records which
# strategies finished plus the byte length of the day's results index
# (results/index_YYYYMMDD.jsonl) at that moment. On resume the index is cut
# back to that length (the in-flight strategy's partial rows are dropped, as
# are their full keep-result JSON files), finished strategies are skipped and
# ResearchLoop is rebuilt for the rest, which reloads mutation_bounds.json from
# disk. The final index is then the same as an uninterrupted run's.
# Resume only applies within the same session day (the YYYYMMDD session id), so
# one run never splits across two index files and a stale file from an earlier
# Sunday is discarded.
# ---------------------------------------------------------------------------
SIGTERM_EXIT_CODE = 128 + int(signal.SIGTERM)


class ResearchInterrupted(BaseException):
    """Raised by the SIGTERM handler to unwind the cycle.

    BaseException on purpose: the cycle is full of ``except Exception`` blocks
    (per-strategy failure handling) that must not swallow a stop request.
    """


def _install_sigterm_handler():
    """Install the SIGTERM handler; return the previous one so callers can restore it.

    Forked backtest workers inherit this handler. A worker that gets SIGTERM
    (systemd signals the whole cgroup) exits at once; only the parent unwinds
    through ResearchInterrupted and does the flushing.
    """
    main_pid = os.getpid()

    def _handler(signum, frame):
        if os.getpid() != main_pid:
            os._exit(128 + signum)
        raise ResearchInterrupted(signum)

    return signal.signal(signal.SIGTERM, _handler)


def _index_file(session_id: str) -> Path:
    return RESULTS_DIR / f"index_{session_id}.jsonl"


def _index_size(session_id: str) -> int:
    try:
        return _index_file(session_id).stat().st_size
    except OSError:
        return 0


def _resume_file(session_id: str) -> Path:
    return RESULTS_DIR / f"scheduled_resume_{session_id}.json"


def _new_resume_state(session_id: str, strategies: list[str], champion_before: object) -> dict[str, Any]:
    return {
        "session_id": session_id,
        "strategies": list(strategies),
        "champion_before": champion_before,
        "completed": {},
        "index_offset": _index_size(session_id),
        "interrupted": False,
        "updated": datetime.now().isoformat(),
    }


def _save_resume_state(state: dict[str, Any]) -> None:
    """Atomic write (temp file then rename) so a kill never leaves half a checkpoint."""
    state["updated"] = datetime.now().isoformat()
    path = _resume_file(state["session_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def _load_resume_state(session_id: str, strategies: list[str]) -> dict[str, Any] | None:
    """Return the checkpoint for this session, or None when absent or not reusable.

    A file from another day, for a different strategy list, or unreadable is
    deleted so it cannot leak into a later run.
    """
    path = _resume_file(session_id)
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log(f"  [WARN] resume checkpoint unreadable ({exc}); starting fresh")
        state = None
    if (
        isinstance(state, dict)
        and state.get("session_id") == session_id
        and state.get("strategies") == list(strategies)
        and isinstance(state.get("completed"), dict)
    ):
        return state
    try:
        path.unlink()
    except OSError as exc:
        log(f"  [WARN] could not remove stale resume checkpoint {path}: {exc}")
    return None


def _clear_resume_state(session_id: str) -> None:
    try:
        _resume_file(session_id).unlink(missing_ok=True)
    except OSError as exc:
        log(f"  [WARN] could not remove resume checkpoint: {exc}")


def _drop_in_flight_rows(state: dict[str, Any]) -> int:
    """Cut the day's index back to the last completed-strategy length.

    Removes the full keep-result JSON files of the dropped rows too. Returns the
    number of rows dropped. A shorter-than-checkpoint file (replaced by someone
    else) is left alone.
    """
    session_id = state["session_id"]
    offset = int(state.get("index_offset") or 0)
    path = _index_file(session_id)
    if not path.exists() or path.stat().st_size <= offset:
        return 0
    with open(path, "rb") as fh:
        fh.seek(offset)
        tail = fh.read().decode("utf-8", errors="replace")
    dropped = 0
    for line in tail.splitlines():
        if not line.strip():
            continue
        dropped += 1
        try:
            run_id = json.loads(line).get("run_id")
        except ValueError:
            run_id = None
        if run_id:
            try:
                (RESULTS_DIR / f"backtest_{session_id}_{run_id}.json").unlink(missing_ok=True)
            except OSError as exc:
                log(f"  [WARN] could not remove partial result for {run_id}: {exc}")
    with open(path, "r+b") as fh:
        fh.truncate(offset)
    return dropped


def _cycle_log_dir_is_live(path: Path) -> bool:
    """True when path is the repo logs/ folder a Sunday cron writes into."""
    try:
        return path.resolve() == (_REPO / "logs").resolve()
    except OSError:
        return False


def _write_cycle_summary(cycle_summary, failed: bool = False) -> Path | None:
    """Write cycle_{id}.json. Skip MagicMock bodies aimed at the live log folder.

    Real Sunday summaries still land in logs/. A pytest that leaves LOGS_DIR
    on that folder must not persist unittest.mock placeholders there.
    A summary whose LOGS_DIR was redirected (a test tmp dir) still writes.
    """
    suffix = "_FAILED" if failed else ""
    summary_file = LOGS_DIR / f"cycle_{cycle_summary['cycle_id']}{suffix}.json"
    try:
        payload = json.dumps(cycle_summary, indent=2)
    except TypeError:
        payload = json.dumps(cycle_summary, indent=2, default=str)
    if _cycle_log_dir_is_live(LOGS_DIR) and "MagicMock" in payload:
        log("[WARN] cycle summary contains MagicMock; not writing it into the live log folder")
        return None
    with open(summary_file, "w") as handle:
        handle.write(payload)
    return summary_file


def _numba_warmup(log_fn=None, corr_id=None) -> None:
    """Force numba's first JIT compile to happen here, single-threaded.

    pandas-ta (a strategies-package dependency) pulls in numba transitively.
    Its very first JIT compile is the expensive, fragile one — and under
    cron's minimal environment (no DISPLAY, different ulimits, systemd cgroup
    constraints), that first compile racing across Phase 4's
    ThreadPoolExecutor worker threads is the suspected cause of the Sunday
    18:00 segfaults (2026-07-19, 2026-07-26, 2026-08-02 — `NUMBA_NUM_THREADS=1`
    alone did not fix it). Running the same indicator calls here, before any
    worker pool exists, moves that first compile into a controlled,
    single-threaded context so Phase 4's threads only ever hit an
    already-compiled, already-cached path.

    Failure here is logged and swallowed, never raised — this is a
    best-effort mitigation, not a correctness requirement. Worst case, a
    warmup failure just means Phase 4 pays the JIT cost itself, same as
    before this warmup existed.
    """
    try:
        from strategies.mean_reversion import MeanReversionStrategy

        dummy_prices = [100.0 + (i % 7) * 0.5 for i in range(60)]
        warm = MeanReversionStrategy({})
        warm._compute_rsi(dummy_prices)
        warm._compute_bbands(dummy_prices)
        warm._compute_macd(dummy_prices)
        if log_fn:
            log_fn("✓ Numba warmup complete (RSI/BBands/MACD compiled single-threaded).")
    except Exception as exc:
        if log_fn:
            log_fn(f"[WARN] Numba warmup failed (non-fatal, Phase 4 will pay JIT cost itself): {exc}")
        emit_event(
            "JOB_FAIL",
            job="scheduled_research",
            severity="WARN",
            message=f"numba warmup failed: {exc}",
            phase="numba_warmup",
            corr_id=corr_id,
            metrics={"phase_status": "failed"},
        )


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
    previous = _install_sigterm_handler()
    try:
        with job_context("scheduled_research") as ctx:
            return _run_scheduled_cycle(ctx)
    except ResearchInterrupted:
        # Stop request that landed outside the cycle body (during job setup);
        # nothing is in flight, so there is no state to flush.
        return SIGTERM_EXIT_CODE
    finally:
        signal.signal(signal.SIGTERM, previous)


def _run_scheduled_cycle(ctx) -> int:
    """Body of the scheduled research cycle (wrapped by job_context)."""
    log("=" * 80)
    log("SCHEDULED RESEARCH CYCLE STARTED")
    log(f"corr_id: {ctx.corr_id}")
    log("=" * 80)

    # Numba warmup: single-threaded, before Phase 4 spins up its
    # ThreadPoolExecutor worker pool (TR-CRON-FIX-1 — see module docstring
    # and _numba_warmup docstring for why this ordering matters).
    log("\n[WARMUP] Numba JIT warmup (single-threaded, before Phase 4 worker pool)")
    _numba_warmup(log_fn=log, corr_id=ctx.corr_id)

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

    resume_state: dict[str, Any] | None = None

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

        # Resume: same session day and same strategy list means an earlier
        # attempt stopped part way. Drop its in-flight rows, keep its finished
        # strategies, and use the champion it saw at the start for promotion
        # detection.
        phase5_session_id = datetime.now().strftime("%Y%m%d")
        resume_state = _load_resume_state(phase5_session_id, strategies)
        if resume_state is not None:
            dropped = _drop_in_flight_rows(resume_state)
            champion_before = resume_state.get("champion_before")
            log(
                f"  ↻ RESUME: finished={sorted(resume_state['completed'])} "
                f"dropped {dropped} in-flight index row(s); mutation bounds reload "
                f"from {RESULTS_DIR / 'mutation_bounds.json'}"
            )
            resume_state["interrupted"] = False
        else:
            resume_state = _new_resume_state(phase5_session_id, strategies, champion_before)
        _save_resume_state(resume_state)
        research_runs = max(1, _DEFAULT_RESEARCH_RUNS)
        phase5_details: list[dict] = []
        any_promoted = False

        # All strategies share phase5_session_id (set above, the moment Phase 5
        # begins), not each ResearchLoop's own instantiation time, so backtests
        # that cross midnight don't split across two daily output files.

        log(
            f"  → Backtest workers: {get_bt_workers()} "
            f"(env {BT_WORKERS_ENV}; 1 = serial; NUMBA_NUM_THREADS stays 1 per worker)"
        )
        for strategy_name in strategies:
            if strategy_name in resume_state["completed"]:
                log(f"  ↻ {strategy_name}: already finished before the restart; skipping")
                phase5_details.append(resume_state["completed"][strategy_name])
                continue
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
                    reset_intra=None,
                    promote_only=None,
                )
                loop.session_id = phase5_session_id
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
                resume_state["completed"][strategy_name] = detail
                resume_state["index_offset"] = _index_size(phase5_session_id)
                _save_resume_state(resume_state)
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

        # Election (T-TRADER-LIVE-ELECT-1): the loops above only update their own
        # intra champion files; the live champion is the best of those. Emits
        # PROMOTE_OK on a change, PROMOTE_SKIP otherwise.
        try:
            election = elect_live_champion(results_dir=RESULTS_DIR, job="scheduled_research")
            log(
                "  Election: "
                + ("promoted " if election["promoted"] else "no change; ")
                + (
                    f"{election['winner']['family']} score={election['winner']['score']:.4f}"
                    if election["winner"]
                    else "no eligible intra champions"
                )
            )
        except Exception as exc:
            log(f"  ✗ Champion election failed: {exc}")
            emit_event(
                "JOB_FAIL",
                job="scheduled_research",
                severity="ERROR",
                message=f"Champion election failed: {exc}",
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
            # PROMOTE_OK + STRATEGY_PROMOTED audit emitted from elect_live_champion
        else:
            # PROMOTE_SKIP is emitted by elect_live_champion
            log("  ○ No champion promotion this cycle (election kept the incumbent)")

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
        summary_file = _write_cycle_summary(cycle_summary)
        if cycle_summary["status"] != "failed" and phase5_status == "completed":
            # Every strategy finished: nothing left to resume. A failed or
            # partially failed cycle keeps its checkpoint so a same-day retry
            # redoes only the strategies that did not finish.
            _clear_resume_state(phase5_session_id)

        log("\n" + "=" * 80)
        log("SCHEDULED RESEARCH CYCLE COMPLETED SUCCESSFULLY")
        log("=" * 80)
        log(f"Cycle ID: {cycle_summary['cycle_id']}")
        if summary_file is not None:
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

    except ResearchInterrupted:
        return _handle_interrupt(ctx, resume_state)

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
        _write_cycle_summary(cycle_summary, failed=True)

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


def _handle_interrupt(ctx, resume_state: dict[str, Any] | None) -> int:
    """SIGTERM landed mid-cycle: drop the in-flight work, flush state, close the job.

    Writes JOB_END with status=interrupted so the JOB_START is never left open
    (health_check.py alarms on an open one). Raises SystemExit rather than
    returning, so job_context does not append a second terminal event.
    """
    log("\n[INTERRUPTED] SIGTERM received; dropping in-flight work and flushing state")
    dropped = 0
    if resume_state is not None:
        # Second SIGTERM during cleanup must not abort the flush.
        previous = signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            dropped = _drop_in_flight_rows(resume_state)
            resume_state["interrupted"] = True
            _save_resume_state(resume_state)
        finally:
            signal.signal(signal.SIGTERM, previous)
    emit_event(
        "JOB_END",
        job="scheduled_research",
        severity="WARN",
        message="scheduled_research interrupted by SIGTERM",
        corr_id=ctx.corr_id,
        status="interrupted",
        metrics={
            "status": "interrupted",
            "dropped_index_rows": dropped,
            "strategies_finished": sorted((resume_state or {}).get("completed", {})),
        },
    )
    log(f"[INTERRUPTED] state flushed; {dropped} in-flight row(s) dropped; exiting {SIGTERM_EXIT_CODE}")
    raise SystemExit(SIGTERM_EXIT_CODE)


if __name__ == "__main__":
    sys.exit(main())
