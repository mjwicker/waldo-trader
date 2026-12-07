"""TR-WALKFWD-SELECTIVE-1: opt-in top-N walk-forward, default still off."""

from __future__ import annotations

import inspect
from typing import Any

from research_loop import (
    ResearchLoop,
    _run_real_backtest,
    apply_selective_walk_forward,
)


def _result(
    name: str, score: float, status: str = "keep", with_config: bool = True
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "run_id": f"{name}_1",
        "status": status,
        "composite_score": score,
        "is_sharpe": None,
        "oos_sharpe": None,
        "is_oos_ratio": None,
    }
    if with_config:
        row["variant_config"] = {
            "name": name,
            "strategy": "mean_reversion",
            "changes": {},
        }
    return row


def test_run_real_backtest_walk_forward_default_is_false():
    default = inspect.signature(_run_real_backtest).parameters["walk_forward"].default
    assert default is False


def test_research_loop_walk_forward_keep_n_defaults_to_zero(tmp_path):
    loop = ResearchLoop(strategy_name="mean_reversion", output_dir=tmp_path / "results")
    assert loop.walk_forward_keep_n == 0


def test_keep_n_zero_does_not_call_split():
    called: list[str] = []

    def fake_split(
        variant_config: dict[str, Any], _hist_data: dict[str, Any]
    ) -> dict[str, Any]:
        called.append(str(variant_config["name"]))
        return {"is_sharpe": 1.0, "oos_sharpe": 0.5, "is_oos_ratio": 0.5}

    results = [_result("top", 5.0)]
    n = apply_selective_walk_forward(results, {}, keep_n=0, split_fn=fake_split)
    assert n == 0
    assert called == []
    assert results[0]["oos_sharpe"] is None


def test_selective_path_calls_walk_forward_only_for_top_n_keep():
    called: list[str] = []

    def fake_split(
        variant_config: dict[str, Any], _hist_data: dict[str, Any]
    ) -> dict[str, Any]:
        called.append(str(variant_config["name"]))
        return {"is_sharpe": 1.1, "oos_sharpe": 0.4, "is_oos_ratio": 0.4 / 1.1}

    results = [
        _result("top", 5.0),
        _result("second", 4.0),
        _result("third", 3.0),
        _result("discard-high", 9.0, status="discard"),
        _result("crash-high", 8.0, status="crash"),
        _result("no-config", 6.0, with_config=False),
    ]
    scores_before = [r["composite_score"] for r in results]
    statuses_before = [r["status"] for r in results]

    n = apply_selective_walk_forward(results, {"SPY": {}}, keep_n=2, split_fn=fake_split)

    assert n == 2
    assert called == ["top", "second"]
    assert results[0]["oos_sharpe"] == 0.4
    assert results[1]["oos_sharpe"] == 0.4
    assert results[2]["oos_sharpe"] is None
    assert results[3]["oos_sharpe"] is None
    assert [r["composite_score"] for r in results] == scores_before
    assert [r["status"] for r in results] == statuses_before


def test_keep_n_larger_than_keep_set_only_walks_keeps():
    called: list[str] = []

    def fake_split(
        variant_config: dict[str, Any], _hist_data: dict[str, Any]
    ) -> dict[str, Any]:
        called.append(str(variant_config["name"]))
        return {"is_sharpe": 0.0, "oos_sharpe": 0.0, "is_oos_ratio": None}

    results = [
        _result("only-keep", 2.0),
        _result("discard", 9.0, status="discard"),
    ]
    n = apply_selective_walk_forward(results, {}, keep_n=5, split_fn=fake_split)
    assert n == 1
    assert called == ["only-keep"]


def test_split_exception_skips_row_without_changing_status():
    def boom(
        _variant_config: dict[str, Any], _hist_data: dict[str, Any]
    ) -> dict[str, Any]:
        raise RuntimeError("split failed")

    results = [_result("bad", 3.0)]
    n = apply_selective_walk_forward(results, {}, keep_n=1, split_fn=boom)
    assert n == 0
    assert results[0]["status"] == "keep"
    assert results[0]["composite_score"] == 3.0
    assert results[0]["oos_sharpe"] is None
