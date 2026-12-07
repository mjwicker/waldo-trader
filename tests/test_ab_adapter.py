"""T-TRADER-AB-HARNESS-1: A/B adapter (arm configs, split, held-out year, summary).

Everything runs on a small synthetic price fixture. The real five-year run goes
through Wiki/scripts/ab/ab_run.py (T-TRADER-AB-RUN-1) and is not part of the suite.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import ab_adapter
from strategies.mean_reversion import MeanReversionStrategy

REPO = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------
# Synthetic fixture
# --------------------------------------------------------------------------

def _weekdays(start: date, count: int) -> list[str]:
    days: list[str] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur.isoformat())
        cur += timedelta(days=1)
    return days


def _closes(count: int, phase: float = 0.0, tail_from: int | None = None, tail_shift: float = 0.0) -> list[float]:
    """Deterministic oscillation with a drift; `tail_shift` rewrites bars >= tail_from."""
    out = [100.0 + 12.0 * math.sin(i / 11.0 + phase) + 0.01 * i for i in range(count)]
    if tail_from is not None:
        out = [v + (tail_shift * (i - tail_from) if i >= tail_from else 0.0) for i, v in enumerate(out)]
    return out


N_BARS = 1305  # about five years of weekdays
DATES = _weekdays(date(2021, 10, 18), N_BARS)
HOLDOUT_START = (datetime.strptime(DATES[-1], "%Y-%m-%d") - timedelta(days=365)).strftime("%Y-%m-%d")
HOLDOUT_FIRST_INDEX = next(i for i, d in enumerate(DATES) if d >= HOLDOUT_START)


def _data(tail_shift: float = 0.0, skipped: list[dict[str, str]] | None = None) -> dict[str, Any]:
    series = {
        "AAA": {"dates": DATES, "close": _closes(N_BARS, 0.0, HOLDOUT_FIRST_INDEX, tail_shift)},
        "BBB": {"dates": DATES, "close": _closes(N_BARS, 1.3, HOLDOUT_FIRST_INDEX, tail_shift)},
    }
    return {
        "split": ab_adapter.SPLIT_NAME,
        "holdout_start": HOLDOUT_START,
        "universe": ["AAA", "BBB"],
        "skipped": skipped or [],
        "series": series,
    }


@pytest.fixture
def tiny_grid(monkeypatch: pytest.MonkeyPatch) -> int:
    """Shrink the grid to two points so selection stays fast; returns its size."""
    monkeypatch.setattr(
        ab_adapter,
        "GRID",
        {"recovery_pct": (10.0, 20.0), "recovery_bars": (5,), "stop_buffer_pct": (3.0,)},
    )
    return 2


# --------------------------------------------------------------------------
# Arm config builder
# --------------------------------------------------------------------------

def test_baseline_arm_config_is_exactly_the_shipped_defaults() -> None:
    assert ab_adapter.build_arm_config({"arm": "fixed_entry"}) == {
        "scale_in_mode": "fixed",
        "max_position_slots": 2.0,
        "stop_mode": "entry",
    }


def test_trough_arm_config_carries_selected_rhx() -> None:
    config = ab_adapter.build_arm_config(
        {"arm": "percentile_trough_lowest"}, recovery_pct=20, recovery_bars=5, stop_buffer_pct=3
    )
    assert config == {
        "scale_in_mode": "percentile",
        "max_position_slots": 2.0,
        "stop_mode": "trough",
        "trough_anchor": "lowest",
        "trough_recovery_pct": 20.0,
        "trough_recovery_bars": 5,
        "trough_stop_buffer_pct": 3.0,
    }


def test_six_distinct_arms_and_cap_is_on_every_arm() -> None:
    assert len(ab_adapter.ARMS) == 6
    configs = []
    for name in ab_adapter.ARMS:
        trough = ab_adapter.resolve_arm({"arm": name})["stop_mode"] == "trough"
        extra = {"recovery_pct": 20.0, "recovery_bars": 5, "stop_buffer_pct": 3.0} if trough else {}
        config = ab_adapter.build_arm_config({"arm": name}, **extra)
        assert config["max_position_slots"] == 2.0
        configs.append(json.dumps(config, sort_keys=True))
    assert len(set(configs)) == 6


def test_pinned_cap_equals_the_strategy_default_and_defaults_are_untouched() -> None:
    strategy = MeanReversionStrategy({})
    assert ab_adapter.MAX_POSITION_SLOTS == strategy.max_position_slots == 2.0
    assert (strategy.scale_in_mode, strategy.stop_mode) == ("fixed", "entry")


def test_arm_config_reaches_mean_reversion_through_the_backtest_path() -> None:
    from experiment_runner import _strategy_from_variant

    config = ab_adapter.build_arm_config(
        {"arm": "percentile_trough_recent"}, recovery_pct=30, recovery_bars=10, stop_buffer_pct=5
    )
    strategy = _strategy_from_variant({"strategy": "mean_reversion", "changes": config})
    assert isinstance(strategy, MeanReversionStrategy)
    assert (strategy.scale_in_mode, strategy.stop_mode, strategy.trough_anchor) == (
        "percentile", "trough", "recent",
    )
    assert (strategy.trough_recovery_pct, strategy.trough_recovery_bars, strategy.trough_stop_buffer_pct) == (
        30.0, 10, 5.0,
    )
    assert strategy.max_position_slots == 2.0


@pytest.mark.parametrize(
    "arm, kwargs",
    [
        ({"arm": "nonsense"}, {}),
        ({"arm": "fixed_entry", "colour": "red"}, {}),
        ({"arm": "fixed_entry"}, {"recovery_pct": 20.0}),
        ({"arm": "fixed_trough_recent"}, {}),
        ({"arm": "fixed_trough_recent"}, {"recovery_pct": 20.0, "recovery_bars": 5}),
    ],
)
def test_arm_config_rejects_bad_input(arm: dict[str, Any], kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ab_adapter.build_arm_config(arm, **kwargs)


def test_grid_contains_the_cycle_91_placeholders_and_is_small() -> None:
    points = ab_adapter.grid_points()
    assert {"recovery_pct": 20.0, "recovery_bars": 5, "stop_buffer_pct": 3.0} in points
    assert len(points) == 18


# --------------------------------------------------------------------------
# Split boundaries and data loading
# --------------------------------------------------------------------------

def test_train_series_stops_strictly_before_the_holdout_boundary() -> None:
    data = _data()
    train = ab_adapter.train_series(data["series"], HOLDOUT_START)
    for rows in train.values():
        assert len(rows["dates"]) == len(rows["close"]) == HOLDOUT_FIRST_INDEX
        assert rows["dates"][-1] < HOLDOUT_START
    # The boundary date itself belongs to the held-out year.
    assert DATES[HOLDOUT_FIRST_INDEX] >= HOLDOUT_START


def _write_cache(root: Path, symbol: str, dates: list[str]) -> None:
    (root / "data").mkdir(exist_ok=True)
    lines = ["Date,Close,High,Low,Open,Volume"]
    lines += [f"{d},{100 + i * 0.01},0,0,0,0" for i, d in enumerate(dates)]
    (root / "data" / f"{symbol}_5y.csv").write_text("\n".join(lines) + "\n")


def _write_universe(root: Path, symbols: list[str]) -> None:
    (root / "waldotrader_data").mkdir(exist_ok=True)
    payload = {"generated_at": "x", "stocks": [{"symbol": s} for s in symbols]}
    (root / "waldotrader_data" / "stable_candidates.json").write_text(json.dumps(payload))


def test_load_data_skips_symbols_without_a_5y_cache_and_sets_the_boundary(tmp_path: Path) -> None:
    _write_universe(tmp_path, ["AAA", "NOCACHE", "SHORT"])
    _write_cache(tmp_path, "AAA", DATES)
    _write_cache(tmp_path, "SHORT", DATES[-400:])
    data = ab_adapter.load_data(ab_adapter.SPLIT_NAME, repo_dir=tmp_path)
    assert list(data["series"]) == ["AAA"]
    assert data["universe"] == ["AAA", "NOCACHE", "SHORT"]
    assert data["skipped"] == [
        {"symbol": "NOCACHE", "reason": "no 5-year cache"},
        {"symbol": "SHORT", "reason": "5-year cache is shorter than 5 years"},
    ]
    assert data["holdout_start"] == HOLDOUT_START
    json.dumps(data)  # the launcher serializes it


def test_load_data_uses_the_screened_universe_not_the_fallback(tmp_path: Path) -> None:
    _write_universe(tmp_path, ["ZZZ1"])
    _write_cache(tmp_path, "ZZZ1", DATES)
    assert list(ab_adapter.load_data(ab_adapter.SPLIT_NAME, repo_dir=tmp_path)["series"]) == ["ZZZ1"]


def test_load_data_refuses_an_empty_or_missing_universe(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ab_adapter.load_data(ab_adapter.SPLIT_NAME, repo_dir=tmp_path)
    _write_universe(tmp_path, [])
    with pytest.raises(ValueError, match="no symbols"):
        ab_adapter.load_data(ab_adapter.SPLIT_NAME, repo_dir=tmp_path)


def test_load_data_rejects_an_unknown_split(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown split"):
        ab_adapter.load_data("2024-holdout", repo_dir=tmp_path)


# --------------------------------------------------------------------------
# Window scoring (hand-computed)
# --------------------------------------------------------------------------

def _result() -> dict[str, Any]:
    return {
        "equity_curve": [100.0, 110.0, 99.0, 121.0],  # before bar 0, after bars 0..2
        "timestamps": ["2026-01-01T00:00:00", "2026-01-02T00:00:00", "2026-01-05T00:00:00"],
        "trades": [
            {"action": "buy", "timestamp": "2026-01-01T00:00:00", "exit_kind": ""},
            {"action": "sell", "timestamp": "2026-01-02T00:00:00", "exit_kind": "stop"},
            {"action": "sell", "timestamp": "2026-01-05T00:00:00", "exit_kind": "signal"},
        ],
    }


def test_window_metrics_whole_run() -> None:
    m = ab_adapter.window_metrics(_result())
    assert m["total_return"] == pytest.approx(21.0)
    assert m["max_drawdown"] == pytest.approx(10.0)  # 110 -> 99
    assert (m["trades"], m["stop_exits"]) == (2, 1)


def test_window_metrics_slice_starts_at_the_boundary_bar() -> None:
    m = ab_adapter.window_metrics(_result(), start="2026-01-02")
    # Window equity is [110, 99, 121]: return +10 percent, one 10 percent drawdown.
    assert m["total_return"] == pytest.approx(10.0)
    assert m["max_drawdown"] == pytest.approx(10.0)
    # Returns -0.1 and +0.2222; (r1 + r2) / (r2 - r1) = 0.37931.
    assert m["sharpe"] == pytest.approx(0.37931 * math.sqrt(252), rel=1e-4)
    assert (m["trades"], m["stop_exits"]) == (2, 1)


def test_window_metrics_counts_only_sells_inside_the_window() -> None:
    m = ab_adapter.window_metrics(_result(), start="2026-01-05")
    assert (m["trades"], m["stop_exits"]) == (1, 0)


def test_window_metrics_empty_window_is_all_zero() -> None:
    m = ab_adapter.window_metrics(_result(), start="2027-01-01")
    assert m == {"total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0, "trades": 0, "stop_exits": 0}


# --------------------------------------------------------------------------
# The held-out year is not read during selection
# --------------------------------------------------------------------------

def _recording_backtest(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, str]]:
    calls: list[tuple[int, str]] = []

    def fake(config: dict[str, Any], dates: list[str], closes: list[float]) -> dict[str, Any]:
        calls.append((len(dates), dates[-1]))
        n = len(dates)
        return {
            "equity_curve": [10_000.0 + i for i in range(n + 1)],
            "timestamps": [f"{d}T00:00:00" for d in dates],
            "trades": [],
        }

    monkeypatch.setattr(ab_adapter, "_run_backtest", fake)
    return calls


def test_selection_only_sees_years_1_to_4_then_year_5_is_scored_once_per_symbol(
    monkeypatch: pytest.MonkeyPatch, tiny_grid: int
) -> None:
    calls = _recording_backtest(monkeypatch)
    records = list(ab_adapter.run_arm({"arm": "fixed_trough_recent"}, 0, _data()))
    n_symbols = 2
    selection, scoring = calls[: tiny_grid * n_symbols], calls[tiny_grid * n_symbols :]
    assert len(calls) == tiny_grid * n_symbols + n_symbols
    # Every selection call got exactly the pre-boundary bars and nothing after.
    assert all(n == HOLDOUT_FIRST_INDEX and last < HOLDOUT_START for n, last in selection)
    # Year 5 is touched only by the scoring runs: one per symbol, full series.
    assert scoring == [(N_BARS, DATES[-1])] * n_symbols
    assert [r["unit"] for r in records] == ["AAA", "BBB"]


def test_entry_stop_arm_runs_no_selection(monkeypatch: pytest.MonkeyPatch, tiny_grid: int) -> None:
    calls = _recording_backtest(monkeypatch)
    records = list(ab_adapter.run_arm({"arm": "percentile_entry"}, 0, _data()))
    assert len(calls) == 2  # scoring only
    assert all(r["selected"] is None for r in records)


def test_changing_only_year_5_does_not_change_the_selected_parameters(tiny_grid: int) -> None:
    """Real backtester. Two datasets agree through year 4 and differ in year 5."""
    arm = {"arm": "percentile_trough_recent"}
    base = list(ab_adapter.run_arm(arm, 0, _data(tail_shift=0.0)))
    shifted = list(ab_adapter.run_arm(arm, 0, _data(tail_shift=-0.35)))
    assert base[0]["selected"] == shifted[0]["selected"]
    assert base[0]["train_mean_total_return"] == shifted[0]["train_mean_total_return"]
    # Year 5 was scored, and it differs, so the equality above is not vacuous.
    assert [r["total_return"] for r in base] != [r["total_return"] for r in shifted]


# --------------------------------------------------------------------------
# run_arm records and summarize
# --------------------------------------------------------------------------

def test_run_arm_records_are_json_serializable_and_carry_the_skipped_list(tiny_grid: int) -> None:
    skipped = [{"symbol": "GONE", "reason": "no 5-year cache"}]
    records = list(ab_adapter.run_arm({"arm": "fixed_entry", "name": "base"}, 0, _data(skipped=skipped)))
    json.dumps(records)
    assert [r["unit"] for r in records] == ["AAA", "BBB"]
    assert all(r["skipped_symbols"] == ["GONE"] and r["arm"] == "base" for r in records)
    assert all(set(ab_adapter.SPEC["metrics"]) <= set(r) for r in records)


def test_run_arm_is_deterministic_across_seeds(tiny_grid: int) -> None:
    a = list(ab_adapter.run_arm({"arm": "fixed_entry"}, 0, _data()))
    b = list(ab_adapter.run_arm({"arm": "fixed_entry"}, 99, _data()))
    assert a == b


def test_run_arm_with_no_symbols_fails_loudly() -> None:
    empty = {"split": ab_adapter.SPLIT_NAME, "holdout_start": HOLDOUT_START, "skipped": [], "series": {}}
    with pytest.raises(ValueError, match="no symbols"):
        list(ab_adapter.run_arm({"arm": "fixed_entry"}, 0, empty))


def test_summarize_means_sums_and_reports_skipped_and_selection() -> None:
    selected = {"recovery_pct": 20.0, "recovery_bars": 5, "stop_buffer_pct": 3.0}
    common = {"skipped_symbols": ["GONE", "SHORT"], "selected": selected}
    records = [
        {"unit": "A", "total_return": 4.0, "sharpe": 1.0, "max_drawdown": 2.0, "trades": 3, "stop_exits": 1, **common},
        {"unit": "B", "total_return": 8.0, "sharpe": 3.0, "max_drawdown": 6.0, "trades": 5, "stop_exits": 2, **common},
    ]
    assert ab_adapter.summarize(records) == {
        "total_return": 6.0,
        "sharpe": 2.0,
        "max_drawdown": 4.0,
        "trades": 8,
        "stop_exits": 3,
        "symbols_scored": 2,
        "symbols_skipped": 2,
        "skipped_symbols": "GONE,SHORT",
        "selected_rhx": "R=20 H=5 x=3",
    }


def test_summarize_covers_every_preregistered_metric_and_handles_no_records() -> None:
    record = {
        "unit": "A", "total_return": 1.0, "sharpe": 1.0, "max_drawdown": 1.0, "trades": 1,
        "stop_exits": 0, "skipped_symbols": [], "selected": None,
    }
    summary = ab_adapter.summarize([record])
    assert set(ab_adapter.SPEC["metrics"]) <= set(summary)
    assert (summary["skipped_symbols"], summary["selected_rhx"]) == ("none", "n/a")
    assert ab_adapter.summarize([]) == {"symbols_scored": 0}


def test_primary_metric_is_total_return_and_first() -> None:
    assert ab_adapter.SPEC["metrics"][0] == "total_return"
    assert ab_adapter.BASELINE_ARM == "fixed_entry"


# --------------------------------------------------------------------------
# Launcher import contract
# --------------------------------------------------------------------------

def test_module_import_pulls_in_no_project_code() -> None:
    """The launcher imports the adapter where the repo is not on sys.path."""
    code = (
        "import importlib.util, sys;"
        f"s = importlib.util.spec_from_file_location('ab_adapter_loaded', {str(REPO / 'ab_adapter.py')!r});"
        "m = importlib.util.module_from_spec(s); s.loader.exec_module(m);"
        "assert 'backtest' not in sys.modules and 'experiment_runner' not in sys.modules;"
        "assert callable(m.run_arm) and callable(m.summarize) and callable(m.load_data)"
    )
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
