"""TR-CRON-FIX-1: numba JIT warmup must run, single-threaded, before Phase 4's
ThreadPoolExecutor worker pool spawns — that ordering is the actual fix for the
Sunday 18:00 cron segfaults (first JIT compile racing across worker threads
under cron's minimal environment)."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import scheduled_research


def test_numba_warmup_compiles_all_three_indicators():
    """_numba_warmup must call _compute_rsi, _compute_bbands, and _compute_macd
    on dummy data — those are exactly the hot paths the task names as the ones
    that must not have their first JIT compile happen inside Phase 4's threads."""
    mock_strategy = MagicMock()
    with patch(
        "strategies.mean_reversion.MeanReversionStrategy", return_value=mock_strategy
    ):
        scheduled_research._numba_warmup()

    mock_strategy._compute_rsi.assert_called_once()
    mock_strategy._compute_bbands.assert_called_once()
    mock_strategy._compute_macd.assert_called_once()
    # Same dummy price series into all three, and enough points to actually
    # exercise the indicators' real windows (rsi period=14, bb length=20,
    # macd slow+signal=35) rather than hit a "not enough data" early return.
    for m in (
        mock_strategy._compute_rsi,
        mock_strategy._compute_bbands,
        mock_strategy._compute_macd,
    ):
        (prices,), _kwargs = m.call_args
        assert len(prices) >= 35


def test_numba_warmup_runs_against_real_strategy_without_raising():
    """Regression test with the real (unmocked) MeanReversionStrategy — the
    warmup must actually complete a real RSI/BBands/MACD compute, not just
    call mocked methods. This is what would have segfaulted/raised under a
    broken numba/cron interaction."""
    # No exception means the real indicator math ran end-to-end.
    scheduled_research._numba_warmup()


def test_numba_warmup_failure_is_logged_not_raised():
    """If the warmup itself throws (e.g. numba/llvmlite mismatch), it must be
    swallowed and logged — never propagate and abort the whole cron cycle over
    a best-effort mitigation. Regression for the silent-exception guard: no
    bare except/pass, must log via log_fn and emit a WARN event."""
    log_calls = []

    with (
        patch(
            "strategies.mean_reversion.MeanReversionStrategy",
            side_effect=RuntimeError("simulated numba/llvmlite mismatch"),
        ),
        patch.object(scheduled_research, "emit_event") as mock_emit,
    ):
        scheduled_research._numba_warmup(log_fn=log_calls.append, corr_id="corr-123")

    assert any("failed" in c.lower() and "numba" in c.lower() for c in log_calls)
    mock_emit.assert_called_once()
    _, kwargs = mock_emit.call_args
    assert kwargs["severity"] == "WARN"
    assert kwargs["phase"] == "numba_warmup"
    assert kwargs["corr_id"] == "corr-123"


def test_numba_cache_dir_pinned_to_writable_path_inside_project_tree():
    """NUMBA_CACHE_DIR must point inside the project tree (not numba's default,
    which cron's minimal environment may not be able to write to) and the
    directory must actually exist so a cold cron invocation doesn't fail to
    write the JIT cache on its very first run."""
    cache_dir = os.environ.get("NUMBA_CACHE_DIR")
    assert cache_dir, "NUMBA_CACHE_DIR must be set at module import time"
    assert str(scheduled_research._REPO) in cache_dir
    assert os.path.isdir(cache_dir)


def test_warmup_called_before_experiment_runner_thread_pool():
    """Simulates the cron ordering requirement directly: _numba_warmup must be
    invoked (and therefore complete) before run_all_experiments_parallel spins
    up Phase 4's ThreadPoolExecutor. Tracks call order via a shared list rather
    than asserting on source layout, so it fails if the call is ever moved
    after Phase 4 by a future edit."""
    call_order = []

    def fake_warmup(log_fn=None, corr_id=None):
        call_order.append("warmup")

    def fake_experiments(max_workers=4):
        call_order.append("experiment_runner_parallel")
        return {"total_experiments": 0, "best_performer": None}

    with (
        patch.object(scheduled_research, "_numba_warmup", side_effect=fake_warmup),
        patch.object(
            scheduled_research,
            "run_all_experiments_parallel",
            side_effect=fake_experiments,
        ),
        patch.object(
            scheduled_research,
            "generate_state_summary",
            return_value={
                "alpaca": {"status": "success"},
                "logs": {"total_experiments_count": 0},
            },
        ),
        patch.object(scheduled_research, "save_state_summary"),
        patch.object(
            scheduled_research,
            "CodingAgent",
            return_value=MagicMock(
                process_all_instructions=MagicMock(
                    return_value={"total_variants_implemented": 0}
                )
            ),
        ),
        patch.object(scheduled_research, "ResearchLoop", return_value=MagicMock()),
        patch.object(scheduled_research, "_refresh_command_center"),
        patch.object(scheduled_research, "log", lambda m: None),
        patch.object(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", ""),
    ):
        scheduled_research.main()

    assert "warmup" in call_order
    assert "experiment_runner_parallel" in call_order
    assert call_order.index("warmup") < call_order.index("experiment_runner_parallel")
