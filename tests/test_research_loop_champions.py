"""T-TRADER-LIVE-ELECT-1: the live champion is the highest-scoring intra champion.

Replaces the two-bar gate ("beat the incumbent") with an election over
current_champion_{momentum,mean_reversion,meta}.json.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

import research_loop
from research_loop import ResearchLoop, elect_live_champion
from strategies.champion_generation import FAMILY_GENERATION


def _write(results: Path, name: str, **fields) -> Path:
    path = results / name
    path.write_text(json.dumps(fields))
    return path


def _intra(results: Path, family: str, score: float, run_id: str, generation=None) -> None:
    fields = {"strategy": family, "composite_score": score, "run_id": run_id,
              "version": f"v-{run_id}", "last_updated": "2026-10-01T00:00:00"}
    fields["champion_generation"] = (
        FAMILY_GENERATION[family] if generation is None else generation
    )
    _write(results, f"current_champion_{family}.json", **fields)


@pytest.fixture
def results(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    return d


@pytest.fixture
def events(monkeypatch):
    captured: list[tuple[str, dict]] = []

    def fake_emit(name, **kw):
        captured.append((name, kw))

    monkeypatch.setattr(research_loop, "emit_event", fake_emit)
    # The lifecycle seal writes outside tmp_path; stub it out.
    import security.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "try_append_lifecycle", lambda *a, **k: None)
    return captured


def test_election_picks_meta_over_momentum_with_2026_10_12_scores(results, events):
    """Done-when item 3: meta 2.667 beats live momentum 1.478."""
    _intra(results, "momentum", 1.478106425447842, "mom_run")
    _intra(results, "meta", 2.667187087500737, "meta_run")
    _write(results, "current_champion.json", strategy="momentum", run_id="mom_run",
           composite_score=1.478106425447842)

    outcome = elect_live_champion(results)

    assert outcome["promoted"] is True
    assert outcome["winner"]["family"] == "meta"
    live = json.loads((results / "current_champion.json").read_text())
    assert live["run_id"] == "meta_run"
    assert live["strategy"] == "meta"
    assert live["composite_score"] == pytest.approx(2.667187087500737)
    assert [n for n, _ in events] == ["PROMOTE_OK"]
    assert events[0][1]["run_id"] == "meta_run"


def test_generation_mismatch_is_excluded_even_with_highest_score(results, events):
    _intra(results, "momentum", 1.5, "mom_run")
    # Pre-split-cash meta (unstamped = generation 1, code is 2): incomparable.
    _write(results, "current_champion_meta.json", strategy="meta",
           composite_score=8.97, run_id="old_meta")
    _write(results, "current_champion.json", strategy="momentum", run_id="mom_run",
           composite_score=1.5)

    outcome = elect_live_champion(results)

    assert outcome["promoted"] is False
    assert outcome["winner"]["family"] == "momentum"
    assert [c["family"] for c in outcome["candidates"]] == ["momentum"]
    meta_excluded = [e for e in outcome["excluded"] if e["family"] == "meta"]
    assert len(meta_excluded) == 1
    assert "champion_generation 1" in meta_excluded[0]["reason"]
    assert json.loads((results / "current_champion.json").read_text())["run_id"] == "mom_run"


def test_tie_prefers_incumbent_then_family_order(results, events):
    _intra(results, "momentum", 2.0, "mom_run")
    _intra(results, "meta", 2.0, "meta_run")
    _write(results, "current_champion.json", strategy="momentum", run_id="mom_run",
           composite_score=2.0)

    incumbent_wins = elect_live_champion(results)
    assert incumbent_wins["winner"]["family"] == "momentum"
    assert incumbent_wins["promoted"] is False

    # Neither tied champion is live: ELECTION_FAMILIES order (meta first) decides.
    _write(results, "current_champion.json", strategy="mean_reversion", run_id="other",
           composite_score=0.5)
    fresh = elect_live_champion(results)
    assert fresh["winner"]["family"] == "meta"
    assert fresh["promoted"] is True
    assert json.loads((results / "current_champion.json").read_text())["run_id"] == "meta_run"


def test_no_change_does_not_rewrite_live_file_and_emits_promote_skip(results, events):
    _intra(results, "meta", 2.667, "meta_run")
    live_path = _write(results, "current_champion.json", strategy="meta",
                       run_id="meta_run", composite_score=2.667,
                       last_updated="2026-10-10T00:00:00")
    before_bytes = live_path.read_bytes()
    before_mtime = os.stat(live_path).st_mtime_ns

    outcome = elect_live_champion(results, job="scheduled_research")

    assert outcome["promoted"] is False
    assert live_path.read_bytes() == before_bytes
    assert os.stat(live_path).st_mtime_ns == before_mtime
    assert [n for n, _ in events] == ["PROMOTE_SKIP"]
    assert events[0][1]["job"] == "scheduled_research"
    assert events[0][1]["run_id"] == "meta_run"


def test_no_eligible_champions_leaves_live_file_alone(results, events):
    _write(results, "current_champion_meta.json", strategy="meta",
           composite_score=9.0, run_id="old_meta")  # generation 1 vs code 2
    live_path = _write(results, "current_champion.json", strategy="momentum",
                       run_id="live", composite_score=1.0)
    before = live_path.read_bytes()

    outcome = elect_live_champion(results)

    assert outcome == {
        "promoted": False,
        "winner": None,
        "candidates": [],
        "excluded": [
            {"family": "meta", "reason": "champion_generation 1 != code 2"},
            {"family": "momentum", "reason": "no intra champion file"},
            {"family": "mean_reversion", "reason": "no intra champion file"},
        ],
    }
    assert live_path.read_bytes() == before
    assert [n for n, _ in events] == ["PROMOTE_SKIP"]


def test_missing_live_file_is_created_by_election(results, events):
    _intra(results, "mean_reversion", 2.099, "mr_run")
    outcome = elect_live_champion(results)
    assert outcome["promoted"] is True
    live = json.loads((results / "current_champion.json").read_text())
    assert live["run_id"] == "mr_run"
    assert [n for n, _ in events] == ["PROMOTE_OK"]


def test_unstamped_mean_reversion_file_counts_as_generation_1(results, events):
    """mean_reversion's stored file has no champion_generation; code is 1, so it competes."""
    _write(results, "current_champion_mean_reversion.json", strategy="mean_reversion",
           composite_score=2.099, run_id="mr_run")
    _intra(results, "momentum", 1.478, "mom_run")
    outcome = elect_live_champion(results)
    assert outcome["winner"]["family"] == "mean_reversion"
    assert outcome["winner"]["score"] == pytest.approx(2.099)


def test_non_numeric_score_is_excluded_without_crashing(results, events):
    _write(results, "current_champion_momentum.json", strategy="momentum",
           champion_generation=1, composite_score=None, run_id="bad")
    _intra(results, "meta", 1.1, "meta_run")
    outcome = elect_live_champion(results)
    assert outcome["winner"]["family"] == "meta"
    assert {"family": "momentum", "reason": "no numeric composite_score"} in outcome["excluded"]


def test_promote_only_env_pin_restricts_election(results, events, monkeypatch):
    _intra(results, "momentum", 5.0, "mom_run")
    _intra(results, "meta", 1.0, "meta_run")
    monkeypatch.setenv("WALDO_TRADER_PROMOTE_ONLY", "meta")
    outcome = elect_live_champion(results)
    assert outcome["winner"]["family"] == "meta"
    live = json.loads((results / "current_champion.json").read_text())
    assert live["run_id"] == "meta_run"


def test_run_loop_no_longer_has_two_bar_live_gate():
    assert not hasattr(ResearchLoop, "_live_bar_for_family")
    assert not hasattr(ResearchLoop, "_maybe_update_live_champion")


def test_intra_improvement_in_run_meta_does_not_touch_live_file(results, events):
    """Meta keep updates only current_champion_meta.json; the election decides live."""
    _write(results, "current_champion.json", strategy="momentum", run_id="mom_run",
           composite_score=0.1)
    loop = ResearchLoop(strategy_name="momentum", output_dir=results)
    loop._update_intra_champion(
        {"strategy": "meta", "sharpe": 1.0, "composite_score": 9.0, "run_id": "meta_new",
         "meta_config": {"mr_min_ticket_frac": 0.05},
         "variant_config": {"changes": {}}},
        strategy="meta",
    )
    assert json.loads((results / "current_champion_meta.json").read_text())["run_id"] == "meta_new"
    assert json.loads((results / "current_champion.json").read_text())["run_id"] == "mom_run"


def test_elect_cli_entry_promotes_and_exits_zero(results, events, monkeypatch, capsys):
    _intra(results, "momentum", 1.478, "mom_run")
    _intra(results, "meta", 2.667, "meta_run")
    _write(results, "current_champion.json", strategy="momentum", run_id="mom_run",
           composite_score=1.478)
    monkeypatch.setattr(sys, "argv", ["research_loop.py", "--elect", "--output-dir", str(results)])

    assert research_loop.main() == 0

    assert "Election: promoted (winner: meta meta_run)" in capsys.readouterr().out
    assert json.loads((results / "current_champion.json").read_text())["run_id"] == "meta_run"
    assert [n for n, _ in events] == ["PROMOTE_OK"]
