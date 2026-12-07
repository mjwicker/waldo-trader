"""T-TRADER-BT-PARALLEL-1: Phase 5 backtests run in a process pool.

Covers the four Done-when items:
  (1) per-variant backtests go through a ProcessPoolExecutor sized by
      WALDO_TRADER_BT_WORKERS (default 5; 1 keeps the serial in-process path);
      market data reaches workers through the pool initializer, not task args.
  (2) every file the sweep writes comes out the same for workers=1 and
      workers=3 (run_id / timestamp / elapsed are wall-clock or uuid noise and
      are normalized away).
  (4) the per-backtest ThreadPoolExecutor timeout wrapper still fires inside
      a worker process.
Item (3) is a wall-time measurement on the live universe, recorded in the
cycle report and changelog, not a unit test.

The backtest itself is replaced by a deterministic pure function so these
tests exercise the scheduling, ordering, and speculation-invalidation logic
(not the engine).  Workers are forked, so a monkeypatched module attribute is
inherited by the worker processes.
"""

import json
import multiprocessing
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

import research_loop
from research_loop import (
    BT_WORKERS_ENV,
    ResearchLoop,
    _bt_worker_init,
    _bt_worker_run,
    get_bt_workers,
)

# The fake engine is microseconds per call, so the production 24-iteration schedule
# (conftest shrinks it by default) is affordable and is what makes the exploit
# speculation path reachable.
pytestmark = pytest.mark.full_schedule

# An unmutated "preserve" run of the first synthetic variant has exactly this
# changes dict; the worker-death test uses it as the trigger.
_KILL_CHANGES = {"fast_ma": 10, "slow_ma": 50, "momentum_period": 10, "min_momentum": 1.02}


def _synthetic_variants():
    return [
        {
            "name": "synth_a",
            "strategy": "momentum",
            "changes": dict(_KILL_CHANGES),
        },
        {
            "name": "synth_b",
            "strategy": "momentum",
            "changes": {"fast_ma": 12, "slow_ma": 60, "momentum_period": 14, "min_momentum": 1.05},
        },
        {
            "name": "synth_c",
            "strategy": "momentum",
            "changes": {"fast_ma": 8, "slow_ma": 40, "momentum_period": 12, "min_momentum": 1.03},
        },
    ]


def _numeric_sum(obj) -> float:
    if isinstance(obj, bool):
        return 0.0
    if isinstance(obj, (int, float)):
        return float(obj)
    if isinstance(obj, dict):
        return sum(_numeric_sum(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_numeric_sum(v) for v in obj)
    return 0.0


def _fake_backtest(variant_config, market_data, run_id, walk_forward=False):
    """Deterministic stand-in for research_loop._run_real_backtest."""
    payload = variant_config.get("meta_config") or variant_config.get("changes", {})
    blob = json.dumps(payload, sort_keys=True, default=str)
    crc = zlib.crc32(blob.encode())
    # A drift term (bigger numeric params score higher) lets exploit mutations
    # keep beating the in-run champion, so later mutations are built from a
    # champion that moves while earlier backtests are still in flight.
    sharpe = 0.5 + (crc % 1000) / 4000.0 + _numeric_sum(payload) / 150.0
    return {
        "run_id": run_id,
        "strategy": variant_config.get("strategy", "unknown"),
        "params_hash": research_loop._hash_params(payload),
        "timestamp": "2026-10-12T00:00:00",
        "capital": 100000,
        "final_value": 100000 + crc % 5000,
        "total_return": (crc % 700) / 10000.0,
        "sharpe": sharpe,
        "max_drawdown": 5.0,
        "profit_factor": 1.5,
        "win_rate": 0.5,
        "num_trades": 20 + crc % 30,
        "trades": [],
        "equity_curve": [100000.0],
        "equity_timestamps": [],
        "variant_config": variant_config,
        "status": "completed",
        "symbols_seen": sorted(market_data),
    }


def _market_data():
    dates = pd.date_range("2024-01-01", periods=30, freq="D")
    prices = [100.0 + i * 0.3 for i in range(30)]
    df = pd.DataFrame(
        {"Open": prices, "High": prices, "Low": prices, "Close": prices,
         "Volume": [1_000_000] * 30, "Adj Close": prices},
        index=dates,
    )
    return {"SPY": df, "QQQ": df.copy()}


def _make_loop(tmp_path: Path, name: str, strategy="momentum"):
    loop = ResearchLoop(strategy_name=strategy, runs=1, output_dir=tmp_path / name)
    loop.session_id = "20261012"
    loop.market_data = _market_data()
    loop.trade_count_threshold = 10_000
    return loop


_NOISE_KEYS = {"run_id", "timestamp", "elapsed_seconds", "last_updated"}


def _normalize(obj):
    """Drop wall-clock / uuid fields so serial and pooled outputs can be compared."""
    if isinstance(obj, dict):
        return {k: _normalize(v) for k, v in obj.items() if k not in _NOISE_KEYS}
    if isinstance(obj, list):
        return [_normalize(v) for v in obj]
    return obj


def _snapshot(out_dir: Path) -> dict:
    """Normalized content of every file a sweep leaves in output_dir."""
    snap: dict = {}
    for f in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        text = f.read_text()
        rel = f.relative_to(out_dir)
        if rel.parent != Path("."):
            # Archive copies (champion_archive/...) are named after run ids /
            # timestamps; compare them as a bag of normalized bodies.
            body = (
                [_normalize(json.loads(line)) for line in text.splitlines()]
                if f.suffix == ".jsonl"
                else _normalize(json.loads(text))
            )
            snap.setdefault(f"{rel.parent}/*", []).append(body)
        elif f.suffix == ".jsonl":
            snap[f.name] = [_normalize(json.loads(line)) for line in text.splitlines()]
        elif f.suffix == ".tsv":
            snap[f.name] = _normalize_tsv(text)
        elif f.name.startswith("backtest_"):
            # Per-keep result files are named after the (uuid-bearing) run_id;
            # compare them as a bag of normalized bodies.
            snap.setdefault("backtest_*.json", []).append(_normalize(json.loads(text)))
        else:
            snap[f.name] = _normalize(json.loads(text))
    return snap


def _normalize_tsv(text: str) -> list:
    lines = text.splitlines()
    header = lines[0].split("\t")
    drop = {i for i, col in enumerate(header) if col in _NOISE_KEYS}
    return [
        [cell for i, cell in enumerate(line.split("\t")) if i not in drop]
        for line in lines
    ]


def _sorted_json_lists(snap: dict) -> dict:
    """Key-collapsed backtest_*.json entries are a bag; order them canonically."""
    return {
        k: sorted(v, key=lambda d: json.dumps(d, sort_keys=True, default=str))
        if k.endswith("*.json") or k.endswith("/*") else v
        for k, v in snap.items()
    }


@pytest.fixture(autouse=True)
def _fake_engine(monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _fake_backtest)
    # Keep the sweep self-contained: no live logs / wiki writes from the tests.
    monkeypatch.setattr(ResearchLoop, "_log_to_wiki", lambda self, summary: None)


# ---------------------------------------------------------------------------
# (1) worker-count configuration
# ---------------------------------------------------------------------------


def test_get_bt_workers_default_override_and_bad_values(monkeypatch):
    monkeypatch.delenv(BT_WORKERS_ENV, raising=False)
    assert get_bt_workers() == 5
    monkeypatch.setenv(BT_WORKERS_ENV, "1")
    assert get_bt_workers() == 1
    monkeypatch.setenv(BT_WORKERS_ENV, "3")
    assert get_bt_workers() == 3
    for bad in ("0", "-2", "many", ""):
        monkeypatch.setenv(BT_WORKERS_ENV, bad)
        assert get_bt_workers() == 5, f"{bad!r} should fall back to the default"


def test_workers_one_never_builds_a_pool(tmp_path, monkeypatch):
    monkeypatch.setenv(BT_WORKERS_ENV, "1")

    def _boom(*a, **k):
        raise AssertionError("ProcessPoolExecutor must not be constructed when workers=1")

    monkeypatch.setattr(research_loop, "ProcessPoolExecutor", _boom)
    loop = _make_loop(tmp_path, "serial")
    monkeypatch.setattr(loop, "_load_variants", _synthetic_variants)
    summary = loop.run()
    assert summary["total_runs"] == 24
    assert len(summary["all_results"]) == 24 * 3


def test_workers_n_builds_pool_of_that_size_with_parent_market_data(tmp_path, monkeypatch):
    monkeypatch.setenv(BT_WORKERS_ENV, "3")
    created: list[dict] = []
    real_pool = research_loop.ProcessPoolExecutor

    class SpyPool(real_pool):
        def __init__(self, *args, **kwargs):
            created.append(kwargs)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(research_loop, "ProcessPoolExecutor", SpyPool)
    loop = _make_loop(tmp_path, "pooled")
    monkeypatch.setattr(loop, "_load_variants", _synthetic_variants)
    summary = loop.run()

    assert len(created) == 1, "one pool per sweep, market data loaded once in the parent"
    assert created[0]["max_workers"] == 3
    assert created[0]["initializer"] is _bt_worker_init
    assert created[0]["initargs"][0] is loop.market_data
    # Workers saw the parent's market data (delivered via the initializer).
    assert all(
        r.get("symbols_seen") == ["QQQ", "SPY"]
        for r in summary["all_results"]
        if r["status"] != "crash"
    )
    assert len(summary["all_results"]) == 24 * 3


# ---------------------------------------------------------------------------
# (2) outputs identical between workers=1 and workers>1
# ---------------------------------------------------------------------------


def _run_pair(tmp_path, monkeypatch, runner):
    monkeypatch.setenv(BT_WORKERS_ENV, "1")
    serial_loop = _make_loop(tmp_path, "serial")
    serial_summary = runner(serial_loop, monkeypatch)
    monkeypatch.setenv(BT_WORKERS_ENV, "3")
    pooled_loop = _make_loop(tmp_path, "pooled")
    pooled_summary = runner(pooled_loop, monkeypatch)
    return serial_loop, serial_summary, pooled_loop, pooled_summary


def _run_sweep(loop, monkeypatch):
    monkeypatch.setattr(loop, "_load_variants", _synthetic_variants)
    return loop.run()


def _run_meta_sweep(loop, monkeypatch):
    return loop.run_meta()


def test_run_outputs_identical_for_workers_1_and_3(tmp_path, monkeypatch):
    # The fake engine rewards bigger params, so exploit mutations keep moving
    # the in-run champion while later positions are already in flight.
    dispatches = {"serial": 0, "pooled": 0}
    real_reject = ResearchLoop._pre_dispatch_rejection

    def counting_reject(self, variant, run_id):
        dispatches["pooled" if os.environ.get(BT_WORKERS_ENV) == "3" else "serial"] += 1
        return real_reject(self, variant, run_id)

    monkeypatch.setattr(ResearchLoop, "_pre_dispatch_rejection", counting_reject)
    s_loop, s_sum, p_loop, p_sum = _run_pair(tmp_path, monkeypatch, _run_sweep)

    n_tasks = 24 * 3
    assert dispatches["serial"] == n_tasks
    # Speculative dispatch can only add (never drop) backtests versus serial.
    assert dispatches["pooled"] >= n_tasks

    def rows(summary):
        return [_normalize({k: v for k, v in r.items()}) for r in summary["all_results"]]

    assert rows(p_sum) == rows(s_sum), "result rows differ or are out of order"
    for key in ("keep_count", "discard_count", "crash_count", "total_runs", "champion_score"):
        assert p_sum[key] == s_sum[key], key
    assert s_sum["keep_count"] >= 1, "fixture must produce at least one keep"

    s_snap = _sorted_json_lists(_snapshot(s_loop.output_dir))
    p_snap = _sorted_json_lists(_snapshot(p_loop.output_dir))
    assert any(k.startswith("index_") for k in s_snap), "per-day results jsonl missing"
    assert "mutation_bounds.json" in s_snap
    assert p_snap == s_snap, "files written by the parent differ between serial and pooled"


def test_parallel_sweep_redispatches_positions_built_from_stale_state(tmp_path, monkeypatch):
    """A position dispatched ahead of an in-order state change is re-run with fresh state."""
    loop = _make_loop(tmp_path, "stale")
    state = {"gen": 0}
    seen: list[tuple[int, float]] = []
    dispatched: list[int] = []

    def build(pos):
        return {
            "variant": {
                "name": "s", "strategy": "momentum",
                "changes": {"x": state["gen"] * 100 + pos},
            }
        }

    def run_id_for(spec, pos):
        dispatched.append(pos)
        return f"r{pos}_{len(dispatched)}"

    def on_result(pos, spec, run_id, result, completed, elapsed, rejected):
        assert completed and not rejected
        seen.append((pos, result["variant_config"]["changes"]["x"]))
        if pos == 1:
            state["gen"] = 1  # later positions must now be built from gen 1

    loop._parallel_sweep(
        6, build, run_id_for, lambda spec, run_id: None, on_result, workers=3
    )

    assert [p for p, _ in seen] == [0, 1, 2, 3, 4, 5], "results must be consumed in order"
    assert [x for _, x in seen] == [0, 1, 102, 103, 104, 105]
    assert len(dispatched) > 6, "positions 2 and 3 were dispatched stale and re-dispatched"


def test_run_meta_outputs_identical_for_workers_1_and_3(tmp_path, monkeypatch):
    s_loop, s_sum, p_loop, p_sum = _run_pair(tmp_path, monkeypatch, _run_meta_sweep)

    assert s_sum["total_runs"] == 24
    assert p_sum["total_runs"] == 24
    assert [_normalize(r) for r in p_sum["all_results"]] == [
        _normalize(r) for r in s_sum["all_results"]
    ]
    assert p_sum["final_meta_config"] == s_sum["final_meta_config"]
    assert p_sum["champion_score"] == s_sum["champion_score"]
    assert s_sum["keep_count"] >= 1

    s_snap = _sorted_json_lists(_snapshot(s_loop.output_dir))
    p_snap = _sorted_json_lists(_snapshot(p_loop.output_dir))
    assert any(k.startswith("index_") for k in s_snap)
    assert p_snap == s_snap


# ---------------------------------------------------------------------------
# (4) the timeout wrapper still works inside a worker
# ---------------------------------------------------------------------------


def _slow_backtest(variant_config, market_data, run_id, walk_forward=False):
    import time

    time.sleep(1.0)
    return _fake_backtest(variant_config, market_data, run_id)


def test_timeout_wrapper_fires_inside_worker(monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _slow_backtest)
    ctx = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=ctx,
        initializer=_bt_worker_init,
        initargs=({"SPY": object()},),
    ) as pool:
        result, completed, elapsed = pool.submit(
            _bt_worker_run, _synthetic_variants()[0], "run_x", 0.2
        ).result(timeout=30)
    assert completed is False
    assert result["status"] == "timeout"
    assert "0.2s timeout" in result["error"]
    assert result["run_id"] == "run_x"
    assert elapsed >= 0.2

    # And the same wrapper returns a normal result when the budget is ample.
    monkeypatch.setattr(research_loop, "_run_real_backtest", _fake_backtest)
    with ProcessPoolExecutor(
        max_workers=1,
        mp_context=ctx,
        initializer=_bt_worker_init,
        initargs=({"SPY": object()},),
    ) as pool:
        ok, completed, _ = pool.submit(
            _bt_worker_run, _synthetic_variants()[0], "run_y", 30
        ).result(timeout=30)
    assert completed is True and ok["status"] == "completed"


# ---------------------------------------------------------------------------
# resilience: a dying worker costs one run, not the sweep
# ---------------------------------------------------------------------------


def _killing_backtest(variant_config, market_data, run_id, walk_forward=False):
    if (
        multiprocessing.parent_process() is not None
        and variant_config.get("changes") == _KILL_CHANGES
    ):
        os._exit(13)  # simulates a native-code segfault inside the worker
    return _fake_backtest(variant_config, market_data, run_id)


def test_worker_death_is_recorded_as_crash_and_sweep_continues(tmp_path, monkeypatch):
    monkeypatch.setattr(research_loop, "_run_real_backtest", _killing_backtest)
    monkeypatch.setenv(BT_WORKERS_ENV, "3")
    loop = _make_loop(tmp_path, "dying")
    monkeypatch.setattr(loop, "_load_variants", _synthetic_variants)
    summary = loop.run()

    assert len(summary["all_results"]) == 24 * 3
    assert summary["crash_count"] >= 1
    errors = [r.get("error", "") for r in summary["all_results"] if r["status"] == "crash"]
    assert any("worker" in e for e in errors)
    survivors = [r for r in summary["all_results"] if r["status"] != "crash"]
    assert len(survivors) >= 24 * 3 - 2 - summary["crash_count"]


def test_candidate_pool_and_rerolls_identical_for_workers_1_and_3(tmp_path, monkeypatch):
    """T-TRADER-MUTATION-POOL-FIX-1: speculative build() must not move the pool.

    Serial and pooled sweeps must accept the same candidates in the same order,
    end with the same committed pool, and record the same reroll_count values.
    """
    s_loop, s_sum, p_loop, p_sum = _run_pair(tmp_path, monkeypatch, _run_sweep)

    def order(summary):
        return [(r["strategy"], r.get("reroll_count"), json.dumps(r.get("params", r.get("changes")),
                 sort_keys=True, default=str)) for r in summary["all_results"]]

    assert order(p_sum) == order(s_sum)
    assert [r["reroll_count"] for r in p_sum["all_results"]] == \
        [r["reroll_count"] for r in s_sum["all_results"]]
    assert p_loop._sweep_candidates == s_loop._sweep_candidates
    assert len(s_loop._sweep_candidates) == 24 * 3 - 3  # one commit per position except the 3 preserve slots
    assert any(r["reroll_count"] for r in s_sum["all_results"]), "fixture must exercise rerolls"
