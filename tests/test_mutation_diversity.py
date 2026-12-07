"""Tests for the pairwise candidate-diversity guard (T-TRADER-MUTATION-DIVERSITY-1).

Covers: distance metric edge, reroll exhaustion (accept best-effort + log),
guard-off equivalence with the unguarded mutation stream, and the reroll_count
field in the per-run index row.
"""

import json

import pytest

from research_loop import ResearchLoop

BASE = {
    "name": "mr_seed",
    "strategy": "mean_reversion",
    "changes": {"rsi_oversold": 30, "bb_std": 2.0, "stop_loss_percent": 5.0},
}
CHAMP = {"rsi_oversold": 30, "bb_std": 2.0, "stop_loss_percent": 5.0}


def _loop(tmp_path, bounds=None) -> ResearchLoop:
    if bounds is not None:
        (tmp_path / "mutation_bounds.json").write_text(json.dumps(bounds))
    return ResearchLoop(strategy_name="mean_reversion", runs=2, output_dir=tmp_path)


def test_distance_is_mean_symmetric_relative_over_shared_numeric_keys():
    d = ResearchLoop._candidate_distance
    # |1.0-1.1|/1.1 and |10-10|/10 -> mean of 0.0909.. and 0
    got = d({"a": 1.0, "b": 10, "s": "x", "f": True}, {"a": 1.1, "b": 10, "s": "y", "f": False})
    assert got == pytest.approx((0.1 / 1.1) / 2)
    assert d({"a": 1.0}, {"b": 1.0}) is None  # nothing shared: not comparable
    assert d({"a": 0.0}, {"a": 0.0}) == 0.0


def _scripted(loop, monkeypatch, values):
    """Make _mutate_once emit scripted rsi_oversold-free single-param candidates."""
    it = iter(values)

    def fake(self, variant, iteration, variant_idx, champion_params, mode, rng=None):
        return {"name": f"{variant['name']}_{iteration}", "strategy": variant["strategy"],
                "changes": {"x": next(it)}}

    monkeypatch.setattr(ResearchLoop, "_mutate_once", fake)


@pytest.mark.parametrize("second,expected_rerolls", [
    (110.0, 0),    # distance 10/110 = 0.0909 >= 0.05: accepted first try
    (105.0, 1),    # distance 5/105 = 0.0476 < 0.05: rerolled once, then 200 accepted
])
def test_threshold_edge(tmp_path, monkeypatch, second, expected_rerolls):
    loop = _loop(tmp_path)
    threshold = loop._effective_candidate_threshold(loop.exploit_scale)
    assert threshold == pytest.approx(0.05)
    # Script: first accepted candidate 100, then `second`, then a clearly far fallback.
    _scripted(loop, monkeypatch, [100.0, second, 200.0])
    first = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit")
    loop._commit_candidate(first)  # propose/commit: the sweep commits in order
    out = loop._mutate_variant(BASE, 2, 0, CHAMP, "exploit")
    assert loop._reroll_counts[out["name"]] == expected_rerolls


def test_distance_exactly_at_threshold_is_accepted(tmp_path, monkeypatch):
    loop = _loop(tmp_path)
    # |100-x|/max = 0.05 exactly when x = 100/0.95 (floating point safe via threshold stub)
    monkeypatch.setattr(ResearchLoop, "_effective_candidate_threshold",
                        lambda self, scale: 0.5)
    _scripted(loop, monkeypatch, [100.0, 200.0])  # |100-200|/200 == 0.5 exactly
    loop._commit_candidate(loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit"))
    out = loop._mutate_variant(BASE, 2, 0, CHAMP, "exploit")
    assert loop._reroll_counts[out["name"]] == 0


def test_scale_relative_fallback_and_disable(tmp_path):
    loop = _loop(tmp_path)
    assert loop._effective_candidate_threshold(0.05) == pytest.approx(0.05 / 3)
    d = tmp_path / "off"
    d.mkdir()
    loop0 = _loop(d, bounds={"exploit_scale": 0.15, "explore_scale": 0.5,
                             "candidate_min_distance": 0})
    assert loop0._effective_candidate_threshold(0.15) == 0.0


def test_close_candidate_is_rerolled_and_count_recorded(tmp_path):
    loop = _loop(tmp_path)
    first = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit")
    loop._commit_candidate(first)
    # Force the second candidate's first draw to coincide with the first:
    # same seed (same name/iteration/idx) gives an identical attempt-0 draw.
    loop._sweep_candidates[0]["changes"] = dict(first["changes"])
    second = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit")
    assert loop._reroll_counts[second["name"]] >= 1
    assert second["changes"] != first["changes"]


def test_reroll_exhaust_accepts_best_effort_and_logs(tmp_path, monkeypatch):
    loop = _loop(tmp_path)
    logged = []
    monkeypatch.setattr("research_loop._logger.warning",
                        lambda msg, *a: logged.append(msg % a))
    # Pool candidate sits at infinite closeness for every draw: make the
    # distance function always report 0 so every attempt is "too close".
    loop._sweep_candidates.append({"strategy": "mean_reversion", "changes": dict(CHAMP)})
    monkeypatch.setattr(ResearchLoop, "_candidate_distance",
                        staticmethod(lambda a, b: 0.0))
    out = loop._mutate_variant(BASE, 2, 0, CHAMP, "exploit")
    assert out["changes"]  # slot not dropped
    assert loop._reroll_counts[out["name"]] == loop._CANDIDATE_REROLL_BUDGET
    assert len(logged) == 1 and "budget exhausted" in logged[0]
    loop._commit_candidate(out)
    assert len(loop._sweep_candidates) == 2  # accepted into the pool once committed


def test_guard_off_matches_unguarded_stream(tmp_path):
    d = tmp_path / "off"
    d.mkdir()
    off = _loop(d, bounds={"exploit_scale": 0.15, "explore_scale": 0.5,
                           "candidate_min_distance": 0})
    plain = _loop(tmp_path)
    for it in range(1, 8):
        for mode in ("exploit", "explore"):
            got = off._mutate_variant(BASE, it, 0, CHAMP, mode)
            want = plain._mutate_once(BASE, it, 0, CHAMP, mode)
            assert got == want
    assert all(v == 0 for v in off._reroll_counts.values())


def test_preserve_returns_base_and_is_not_pooled(tmp_path):
    loop = _loop(tmp_path)
    out = loop._mutate_variant(BASE, 0, 0, CHAMP, "preserve")
    assert out["changes"] == BASE["changes"]
    assert loop._sweep_candidates == []


def test_save_bounds_keeps_candidate_min_distance(tmp_path):
    loop = _loop(tmp_path, bounds={"exploit_scale": 0.15, "explore_scale": 0.5,
                                   "candidate_min_distance": 0.07})
    loop._save_mutation_bounds(new_champion=False)
    saved = json.loads((tmp_path / "mutation_bounds.json").read_text())
    assert saved["candidate_min_distance"] == 0.07


def test_index_row_carries_reroll_count(tmp_path):
    loop = _loop(tmp_path)
    loop._append_index_row({"run_id": "r1", "status": "keep", "reroll_count": 3})
    loop._append_index_row({"run_id": "r2", "status": "keep"})
    rows = [json.loads(line) for line in
            (tmp_path / f"index_{loop.session_id}.jsonl").read_text().splitlines()]
    assert rows[0]["reroll_count"] == 3
    assert rows[1]["reroll_count"] == 0


# -- T-TRADER-MUTATION-POOL-FIX-1: propose is pure, commit is explicit ---------

def test_propose_is_pure_and_repeatable_with_same_pool_view(tmp_path):
    loop = _loop(tmp_path)
    loop._commit_candidate(loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit"))
    pool_before = [dict(c["changes"]) for c in loop._sweep_candidates]
    a = loop._mutate_variant(BASE, 2, 0, CHAMP, "exploit")
    rerolls_a = loop._reroll_counts[a["name"]]
    b = loop._mutate_variant(BASE, 2, 0, CHAMP, "exploit")
    assert a == b
    assert loop._reroll_counts[b["name"]] == rerolls_a
    assert [c["changes"] for c in loop._sweep_candidates] == pool_before  # nothing appended
    # An explicit pool view is honoured and equally repeatable.
    view = [dict(CHAMP)]
    assert (loop._mutate_variant(BASE, 3, 0, CHAMP, "exploit", pool=view)
            == loop._mutate_variant(BASE, 3, 0, CHAMP, "exploit", pool=view))


def test_commit_skips_preserve_candidates(tmp_path):
    loop = _loop(tmp_path)
    loop._commit_candidate(loop._mutate_variant(BASE, 0, 0, CHAMP, "preserve"))
    assert loop._sweep_candidates == []


def test_candidate_within_distance_is_still_rerolled_deterministically(tmp_path):
    loop = _loop(tmp_path)
    first = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit")
    # Pool already holds exactly this candidate: attempt 0 is distance 0, so reroll.
    view = [dict(first["changes"])]
    second = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit", pool=view)
    count = loop._reroll_counts[second["name"]]
    assert count >= 1
    assert second["changes"] != first["changes"]
    again = loop._mutate_variant(BASE, 1, 0, CHAMP, "exploit", pool=view)
    assert again == second and loop._reroll_counts[again["name"]] == count
    d = loop._candidate_distance(second["changes"], first["changes"])
    assert d is None or d >= loop._effective_candidate_threshold(loop.exploit_scale)
