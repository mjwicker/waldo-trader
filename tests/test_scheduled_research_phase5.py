"""Phase 5 must call ResearchLoop for promotion — never ResearchDirector / exp_*."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import scheduled_research


def test_phase5_calls_research_loop_not_research_director(tmp_path, monkeypatch):
    """scheduled_research Phase 5 invokes ResearchLoop.run and never ResearchDirector."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    champion = {
        "version": "v-old",
        "strategy": "momentum",
        "composite_score": 10.0,
        "run_id": "old_run",
        "last_updated": "2026-06-26T00:00:00",
        "params": {},
    }
    (results_dir / "current_champion.json").write_text(json.dumps(champion))

    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(scheduled_research, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 2)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum")

    mock_summary = {
        "strategy": "momentum",
        "total_runs": 2,
        "keep_count": 1,
        "discard_count": 1,
        "crash_count": 0,
        "all_results": [
            {"status": "keep", "sharpe": 1.1, "composite_score": 2.0},
            {"status": "discard", "sharpe": 0.2, "composite_score": 0.1},
        ],
    }
    mock_loop = MagicMock()
    mock_loop.run.return_value = mock_summary

    with (
        patch.object(
            scheduled_research,
            "generate_state_summary",
            return_value={
                "alpaca": {"status": "success"},
                "logs": {"total_experiments_count": 0},
            },
        ),
        patch.object(
            scheduled_research,
            "save_state_summary",
            return_value=logs_dir / "state.json",
        ),
        patch.object(
            scheduled_research,
            "CodingAgent",
            return_value=MagicMock(
                process_all_instructions=MagicMock(
                    return_value={"total_variants_implemented": 0}
                )
            ),
        ),
        patch.object(
            scheduled_research,
            "run_all_experiments_parallel",
            return_value={"total_experiments": 0, "best_performer": None},
        ),
        patch.object(scheduled_research, "ResearchLoop", return_value=mock_loop) as RL,
        patch.object(scheduled_research, "_refresh_command_center"),
        patch.object(scheduled_research, "log", lambda m: None),
    ):
        # Ensure ResearchDirector is not imported/used
        assert not hasattr(scheduled_research, "ResearchDirector")
        rc = scheduled_research.main()
        assert rc == 0
        RL.assert_called()
        # strategy_name=momentum, runs=2
        call_kwargs = RL.call_args.kwargs
        assert call_kwargs.get("strategy_name") == "momentum" or (
            RL.call_args.args and RL.call_args.args[0] == "momentum"
        ) or call_kwargs.get("strategy_name", "momentum") == "momentum"
        # Prefer kwargs form used in implementation
        assert mock_loop.run.called

    # Cycle summary written with research_loop phase
    cycle_files = list(logs_dir.glob("cycle_*.json"))
    assert cycle_files, "expected cycle summary json"
    data = json.loads(cycle_files[0].read_text())
    phases = {p["phase"]: p for p in data["phases"]}
    assert "research_loop" in phases
    assert phases["research_loop"]["promotion"] in ("promoted", "no_promote")
    assert "rebalancer" not in phases
    exp = phases.get("experiment_runner", {})
    assert "diagnostics" in (exp.get("notes") or "").lower() or exp.get("notes")


def test_phase5_records_no_promote_when_champion_unchanged(tmp_path, monkeypatch):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    champion = {
        "version": "v-old",
        "strategy": "momentum",
        "composite_score": 10.0,
        "run_id": "old_run",
        "last_updated": "2026-06-26T00:00:00",
        "params": {},
    }
    (results_dir / "current_champion.json").write_text(json.dumps(champion))

    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(scheduled_research, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 1)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum")

    mock_loop = MagicMock()
    mock_loop.run.return_value = {
        "strategy": "momentum",
        "total_runs": 1,
        "keep_count": 0,
        "discard_count": 1,
        "crash_count": 0,
        "all_results": [{"status": "discard", "sharpe": 0.1, "composite_score": 0.05}],
    }

    with (
        patch.object(
            scheduled_research,
            "generate_state_summary",
            return_value={
                "alpaca": {"status": "success"},
                "logs": {"total_experiments_count": 0},
            },
        ),
        patch.object(
            scheduled_research,
            "save_state_summary",
            return_value=logs_dir / "state.json",
        ),
        patch.object(
            scheduled_research,
            "CodingAgent",
            return_value=MagicMock(
                process_all_instructions=MagicMock(
                    return_value={"total_variants_implemented": 0}
                )
            ),
        ),
        patch.object(
            scheduled_research,
            "run_all_experiments_parallel",
            return_value={"total_experiments": 0, "best_performer": None},
        ),
        patch.object(scheduled_research, "ResearchLoop", return_value=mock_loop),
        patch.object(scheduled_research, "_refresh_command_center"),
        patch.object(scheduled_research, "log", lambda m: None),
    ):
        assert scheduled_research.main() == 0

    data = json.loads(next(logs_dir.glob("cycle_*.json")).read_text())
    assert data.get("champion_promoted") is False
    rl = next(p for p in data["phases"] if p["phase"] == "research_loop")
    assert rl["promotion"] == "no_promote"


def test_default_strategies_include_all_three_families():
    """Default WALDO_TRADER_RESEARCH_STRATEGIES covers momentum, mean_reversion, and
    meta — not just momentum — so the automated weekly cycle no longer excludes the
    other two strategy families from champion competition."""
    import importlib

    import scheduled_research as sr

    importlib.reload(sr)
    try:
        assert sr._DEFAULT_RESEARCH_STRATEGIES == "momentum,mean_reversion,meta"
    finally:
        importlib.reload(sr)


def test_phase5_routes_meta_to_run_meta_not_run(tmp_path, monkeypatch):
    """A "meta" entry in WALDO_TRADER_RESEARCH_STRATEGIES calls loop.run_meta(),
    never loop.run() — run_meta() is TR-4's meta-config evolution path and has no
    leaf strategy_name to select variants with."""
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()

    champion = {
        "version": "v-old",
        "strategy": "meta",
        "composite_score": 10.0,
        "run_id": "old_run",
        "last_updated": "2026-06-26T00:00:00",
        "params": {},
    }
    (results_dir / "current_champion.json").write_text(json.dumps(champion))

    monkeypatch.setattr(scheduled_research, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(scheduled_research, "LOGS_DIR", logs_dir)
    monkeypatch.setattr(scheduled_research, "_DEFAULT_RESEARCH_RUNS", 1)
    monkeypatch.setattr(
        scheduled_research, "_DEFAULT_RESEARCH_STRATEGIES", "momentum,mean_reversion,meta"
    )

    mock_summary = {
        "strategy": "meta",
        "total_runs": 1,
        "keep_count": 1,
        "discard_count": 0,
        "crash_count": 0,
        "all_results": [{"status": "keep", "sharpe": 1.2, "composite_score": 3.0}],
    }
    mock_loop = MagicMock()
    mock_loop.run.return_value = mock_summary
    mock_loop.run_meta.return_value = mock_summary

    with (
        patch.object(
            scheduled_research,
            "generate_state_summary",
            return_value={
                "alpaca": {"status": "success"},
                "logs": {"total_experiments_count": 0},
            },
        ),
        patch.object(
            scheduled_research,
            "save_state_summary",
            return_value=logs_dir / "state.json",
        ),
        patch.object(
            scheduled_research,
            "CodingAgent",
            return_value=MagicMock(
                process_all_instructions=MagicMock(
                    return_value={"total_variants_implemented": 0}
                )
            ),
        ),
        patch.object(
            scheduled_research,
            "run_all_experiments_parallel",
            return_value={"total_experiments": 0, "best_performer": None},
        ),
        patch.object(scheduled_research, "ResearchLoop", return_value=mock_loop) as RL,
        patch.object(scheduled_research, "_refresh_command_center"),
        patch.object(scheduled_research, "log", lambda m: None),
    ):
        assert scheduled_research.main() == 0

        # Called once per strategy: momentum, mean_reversion, meta
        assert RL.call_count == 3
        strategy_names_passed = [
            c.kwargs.get("strategy_name") for c in RL.call_args_list
        ]
        # meta entry passes strategy_name="momentum" (inert for run_meta) not "meta"
        assert strategy_names_passed == ["momentum", "mean_reversion", "momentum"]

        # run_meta() called exactly once (for the "meta" entry); run() called for
        # the two leaf-strategy entries.
        assert mock_loop.run_meta.call_count == 1
        assert mock_loop.run.call_count == 2

    data = json.loads(next(logs_dir.glob("cycle_*.json")).read_text())
    rl_phase = next(p for p in data["phases"] if p["phase"] == "research_loop")
    assert rl_phase["strategies"] == ["momentum", "mean_reversion", "meta"]
    detail_by_strategy = {d["strategy"]: d for d in rl_phase["details"]}
    assert detail_by_strategy["meta"]["status"] == "completed"
