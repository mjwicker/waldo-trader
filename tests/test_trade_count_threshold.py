"""Tests for adaptive trade count threshold computation."""

import json
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock

from research_loop import ResearchLoop


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


def _make_tsv_with_win_rate(temp_results: Path, filename: str, num_rows: int = 5):
    """Create a TSV file with win_rate column and run_id."""
    temp_results.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "run_id": range(num_rows),
        "win_rate": [0.55 + i * 0.01 for i in range(num_rows)],
        "strategy": ["momentum"] * num_rows
    })
    df.to_csv(temp_results / filename, sep="\t", index=False)


def _make_json_result(temp_results: Path, filename: str, num_trades: int, status: str = "completed"):
    """Create a JSON result file with num_trades field."""
    temp_results.mkdir(parents=True, exist_ok=True)
    result = {
        "num_trades": num_trades,
        "status": status,
        "sharpe": 1.5,
        "run_id": "test_run"
    }
    with open(temp_results / filename, "w") as f:
        json.dump(result, f)


def test_compute_threshold_defaults_to_200_when_no_priors(temp_results):
    """When fewer than 3 TSV files exist, threshold should default to 200."""
    temp_results.mkdir(parents=True, exist_ok=True)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    assert threshold == 200, "Should default to 200 when no prior runs exist"


def test_compute_threshold_defaults_to_200_when_tsv_no_win_rate(temp_results):
    """When TSV files lack win_rate column, threshold should default to 200."""
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create TSV files without win_rate column
    df = pd.DataFrame({
        "run_id": [1, 2, 3],
        "strategy": ["momentum", "momentum", "momentum"]
    })
    (temp_results / "backtest_001.tsv").write_text(df.to_csv(sep="\t", index=False))
    (temp_results / "backtest_002.tsv").write_text(df.to_csv(sep="\t", index=False))
    (temp_results / "backtest_003.tsv").write_text(df.to_csv(sep="\t", index=False))

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    assert threshold == 200, "Should default to 200 when TSV lacks win_rate column"


def test_compute_threshold_adapts_from_json_when_3_plus_priors_exist(temp_results):
    """
    When >=3 TSV files with win_rate exist, should extract trade counts from JSON
    and compute adaptive threshold as mean(trade_counts) * 2, capped at 200.
    """
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create 3+ TSV files with win_rate column
    for i in range(3):
        _make_tsv_with_win_rate(temp_results, f"backtest_{i:03d}.tsv", num_rows=5)

    # Create corresponding JSON result files with varied num_trades
    # We'll use trade counts: 50, 75, 100 -> mean = 75 -> threshold = 75 * 2 = 150
    _make_json_result(temp_results, "backtest_001.json", num_trades=50)
    _make_json_result(temp_results, "backtest_002.json", num_trades=75)
    _make_json_result(temp_results, "backtest_003.json", num_trades=100)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    # mean([50, 75, 100]) = 75; 75 * 2 = 150; min(150, 200) = 150
    assert threshold == 150, (
        f"Expected threshold 150 (mean of [50, 75, 100] * 2), got {threshold}"
    )


def test_compute_threshold_caps_at_200(temp_results):
    """When adaptive threshold exceeds 200, should cap at 200."""
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create 3+ TSV files with win_rate column
    for i in range(3):
        _make_tsv_with_win_rate(temp_results, f"backtest_{i:03d}.tsv", num_rows=5)

    # Create JSON files with high trade counts
    # Trade counts: 80, 90, 100 -> mean = 90 -> threshold = 90 * 2 = 180
    _make_json_result(temp_results, "backtest_001.json", num_trades=80)
    _make_json_result(temp_results, "backtest_002.json", num_trades=90)
    _make_json_result(temp_results, "backtest_003.json", num_trades=100)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    assert threshold <= 200, "Threshold should never exceed 200"
    assert threshold == 180, "Expected 180 (mean of [80, 90, 100] * 2)"


def test_compute_threshold_capped_high_values(temp_results):
    """When mean * 2 would exceed 200, cap at 200."""
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create 3+ TSV files
    for i in range(3):
        _make_tsv_with_win_rate(temp_results, f"backtest_{i:03d}.tsv", num_rows=5)

    # Trade counts: 120, 130, 140 -> mean = 130 -> threshold = 130 * 2 = 260
    # Should cap to 200
    _make_json_result(temp_results, "backtest_001.json", num_trades=120)
    _make_json_result(temp_results, "backtest_002.json", num_trades=130)
    _make_json_result(temp_results, "backtest_003.json", num_trades=140)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    assert threshold == 200, (
        f"Expected cap at 200 for high trade counts, got {threshold}"
    )


def test_extract_trade_counts_from_json_collects_valid_runs(temp_results):
    """_extract_trade_counts_from_json should collect trade counts from completed runs."""
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create JSON files with various states
    _make_json_result(temp_results, "backtest_001.json", num_trades=50, status="completed")
    _make_json_result(temp_results, "backtest_002.json", num_trades=75, status="completed")
    _make_json_result(temp_results, "backtest_003.json", num_trades=100, status="timeout")  # Should be skipped
    _make_json_result(temp_results, "backtest_004.json", num_trades=120, status="completed")

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    trade_counts = loop._extract_trade_counts_from_json()

    # Should only include completed runs with num_trades field
    assert len(trade_counts) == 3, f"Expected 3 valid trade counts, got {len(trade_counts)}"
    assert sorted(trade_counts) == [50, 75, 120], (
        f"Expected [50, 75, 120], got {sorted(trade_counts)}"
    )


def test_extract_trade_counts_ignores_missing_num_trades(temp_results):
    """_extract_trade_counts_from_json should skip files missing num_trades field."""
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create JSON with num_trades
    _make_json_result(temp_results, "backtest_001.json", num_trades=50)

    # Create JSON without num_trades
    no_trades_result = {
        "status": "completed",
        "sharpe": 1.5,
        "run_id": "test_run"
        # No num_trades field
    }
    with open(temp_results / "backtest_002.json", "w") as f:
        json.dump(no_trades_result, f)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    trade_counts = loop._extract_trade_counts_from_json()

    assert len(trade_counts) == 1, f"Expected 1 trade count, got {len(trade_counts)}"
    assert trade_counts[0] == 50


def test_compute_threshold_fallback_when_json_extraction_fails(temp_results):
    """
    When TSV files exist but JSON extraction yields < 3 results,
    should fall back to 200.
    """
    temp_results.mkdir(parents=True, exist_ok=True)

    # Create 3+ TSV files with win_rate
    for i in range(3):
        _make_tsv_with_win_rate(temp_results, f"backtest_{i:03d}.tsv", num_rows=5)

    # Create only 1 JSON file (< 3 needed)
    _make_json_result(temp_results, "backtest_001.json", num_trades=50)

    loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)
    threshold = loop._compute_trade_count_threshold()

    assert threshold == 200, (
        "Should fall back to 200 when JSON extraction yields < 3 results"
    )
