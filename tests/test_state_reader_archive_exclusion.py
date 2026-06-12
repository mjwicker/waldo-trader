"""
Integration tests for state_reader.py archive exclusion and clean data filtering.

Validates that:
1. state_reader.py reads only non-archived results
2. Archive directory (_archive_pre_fix/) is properly excluded from live stats
3. Champion selection uses clean post-fix data only (excludes pre-fix polluted results)
4. Metadata files (SCHEMA.json, current_champion.json) are skipped without breaking
"""

import json
import pytest
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any

from state_reader import read_python_logs, generate_state_summary


def test_state_reader_excludes_archive_directory(tmp_path: Path, monkeypatch):
    """
    Verify that read_python_logs() ignores results in _archive_pre_fix/ directory.
    The archive dir exists but should not be scanned by glob("*.json").
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True, parents=True)
    archive_dir = results_dir / "_archive_pre_fix"
    archive_dir.mkdir(exist_ok=True, parents=True)

    # Create 5 clean results in results/
    now = datetime.now()
    for i in range(5):
        clean = {
            "experiment_id": f"exp_clean_{i:03d}",
            "strategy": "momentum" if i % 2 == 0 else "mean_reversion",
            "level": "base",
            "timestamp": (now - timedelta(days=i)).isoformat(),
            "total_return": 5.0 + i,
            "composite_score": 0.8 + (0.05 * i),
            "sharpe": 1.2,
            "final_value": 105_000.0 + (i * 1000)
        }
        with open(results_dir / f"{clean['experiment_id']}.json", 'w') as f:
            json.dump(clean, f)

    # Create 3 archived results in _archive_pre_fix/ (these should be ignored)
    for i in range(3):
        archived = {
            "experiment_id": f"exp_archived_{i:03d}",
            "strategy": "momentum" if i % 2 == 0 else "mean_reversion",
            "level": "variant_x",
            "timestamp": (now - timedelta(days=30 + i)).isoformat(),
            "total_return": -99.0,
            "composite_score": -0.5,
            "sharpe": -2.0,
            "final_value": 500.0
        }
        with open(archive_dir / f"{archived['experiment_id']}.json", 'w') as f:
            json.dump(archived, f)

    # Monkeypatch RESULTS_DIR
    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    log_summary = read_python_logs(days_back=30)

    # Should have exactly 5 clean results, no archived ones
    # (archived files are in _archive_pre_fix/ so glob("*.json") won't find them)
    assert log_summary["total_experiments_count"] == 5, (
        f"Expected 5 clean results, got {log_summary['total_experiments_count']}"
    )

    # Verify archived results are NOT in recent_experiments
    archived_ids = {f"exp_archived_{i:03d}" for i in range(3)}
    recent_ids = {r["experiment_id"] for r in log_summary["recent_experiments"]}

    for archived_id in archived_ids:
        assert archived_id not in recent_ids, (
            f"Archived result {archived_id} should not appear in recent_experiments"
        )


def test_state_reader_skips_metadata_files(tmp_path: Path, monkeypatch):
    """
    Verify that metadata files (SCHEMA.json, current_champion.json) are skipped
    without raising KeyError or TypeError due to missing required fields.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True, parents=True)

    # Create metadata files (missing required fields)
    schema_file = results_dir / "SCHEMA.json"
    with open(schema_file, 'w') as f:
        json.dump({"type": "schema", "fields": ["experiment_id", "strategy"]}, f)

    champion_file = results_dir / "current_champion.json"
    with open(champion_file, 'w') as f:
        json.dump({"champion": "exp_clean_004"}, f)

    # Create one valid result
    now = datetime.now()
    valid = {
        "experiment_id": "exp_valid_001",
        "strategy": "momentum",
        "level": "base",
        "timestamp": (now - timedelta(days=1)).isoformat(),
        "total_return": 5.0,
        "composite_score": 0.85,
        "sharpe": 1.2,
        "final_value": 105_000.0
    }
    with open(results_dir / "exp_valid_001.json", 'w') as f:
        json.dump(valid, f)

    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    # This should not raise an exception
    log_summary = read_python_logs(days_back=7)

    # Count should be 1 (only the valid result)
    assert log_summary["total_experiments_count"] == 1, (
        f"Expected 1 valid result, got {log_summary['total_experiments_count']}"
    )

    # Valid result should be in the summary
    assert log_summary["recent_experiments"][0]["experiment_id"] == "exp_valid_001"


def test_state_reader_champion_selection_uses_clean_data(tmp_path: Path, monkeypatch):
    """
    Verify that best_performers (champion selection) only considers
    clean post-fix results.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True, parents=True)

    now = datetime.now()

    # Create clean results for two levels
    clean_results = [
        {
            "experiment_id": "exp_clean_001",
            "strategy": "mean_reversion",
            "level": "base",
            "timestamp": (now - timedelta(days=1)).isoformat(),
            "total_return": 5.25,
            "composite_score": 0.82,
            "sharpe": 1.2,
            "final_value": 105_250.0
        },
        {
            "experiment_id": "exp_clean_002",
            "strategy": "momentum",
            "level": "variant_a",
            "timestamp": (now - timedelta(days=2)).isoformat(),
            "total_return": 8.75,
            "composite_score": 0.91,
            "sharpe": 1.5,
            "final_value": 108_750.0
        },
        {
            "experiment_id": "exp_clean_003",
            "strategy": "mean_reversion",
            "level": "base",
            "timestamp": (now - timedelta(days=3)).isoformat(),
            "total_return": 3.50,
            "composite_score": 0.75,
            "sharpe": 0.95,
            "final_value": 103_500.0
        },
    ]

    for result in clean_results:
        with open(results_dir / f"{result['experiment_id']}.json", 'w') as f:
            json.dump(result, f)

    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    log_summary = read_python_logs(days_back=7)
    best_performers = log_summary["best_performers"]

    # base level: exp_clean_001 (0.82) vs exp_clean_003 (0.75)
    # Should pick exp_clean_001 (higher score)
    assert "base" in best_performers
    base_best = best_performers["base"]
    assert base_best["experiment_id"] == "exp_clean_001"
    assert base_best["score"] == 0.82

    # variant_a level: exp_clean_002 (0.91)
    assert "variant_a" in best_performers
    va_best = best_performers["variant_a"]
    assert va_best["experiment_id"] == "exp_clean_002"
    assert va_best["score"] == 0.91


def test_state_reader_handles_empty_archive(tmp_path: Path, monkeypatch):
    """
    Verify that an empty archive directory (with no archived files)
    doesn't break the reader.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    archive_dir = results_dir / "_archive_pre_fix"
    archive_dir.mkdir(exist_ok=True)

    # Create one clean result
    now = datetime.now()
    clean = {
        "experiment_id": "exp_001",
        "strategy": "momentum",
        "level": "base",
        "timestamp": (now - timedelta(days=1)).isoformat(),
        "total_return": 10.0,
        "composite_score": 0.9,
        "sharpe": 1.5,
        "final_value": 110_000.0
    }

    with open(results_dir / "exp_001.json", 'w') as f:
        json.dump(clean, f)

    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    log_summary = read_python_logs(days_back=7)

    assert log_summary["total_experiments_count"] == 1
    assert log_summary["recent_experiments"][0]["experiment_id"] == "exp_001"


def test_state_reader_timestamp_cutoff(tmp_path: Path, monkeypatch):
    """
    Verify that read_python_logs respects the days_back cutoff correctly,
    filtering by timestamp.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)

    now = datetime.now()
    cutoff = now - timedelta(days=7)

    # Create results at different times
    old_result = {
        "experiment_id": "exp_old",
        "strategy": "momentum",
        "level": "base",
        "timestamp": (cutoff - timedelta(days=1)).isoformat(),
        "total_return": 5.0,
        "composite_score": 0.8,
        "sharpe": 1.2,
        "final_value": 105_000.0
    }

    recent_result = {
        "experiment_id": "exp_recent",
        "strategy": "momentum",
        "level": "variant_a",
        "timestamp": (now - timedelta(days=2)).isoformat(),
        "total_return": 8.0,
        "composite_score": 0.85,
        "sharpe": 1.4,
        "final_value": 108_000.0
    }

    # Write both
    with open(results_dir / "exp_old.json", 'w') as f:
        json.dump(old_result, f)

    with open(results_dir / "exp_recent.json", 'w') as f:
        json.dump(recent_result, f)

    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    log_summary = read_python_logs(days_back=7)

    # Should only include exp_recent (older than 7 days should be excluded)
    assert log_summary["total_experiments_count"] == 1
    assert log_summary["recent_experiments"][0]["experiment_id"] == "exp_recent"


def test_archive_exclusion_prevents_champion_bias(tmp_path: Path, monkeypatch):
    """
    End-to-end test: verify that archive exclusion prevents pre-fix polluted
    results from biasing champion selection.
    """
    results_dir = tmp_path / "results"
    results_dir.mkdir(exist_ok=True)
    archive_dir = results_dir / "_archive_pre_fix"
    archive_dir.mkdir(exist_ok=True)

    now = datetime.now()

    # Create 3 clean post-fix results
    clean_results = [
        {
            "experiment_id": "exp_clean_001",
            "strategy": "momentum",
            "level": "base",
            "timestamp": (now - timedelta(days=1)).isoformat(),
            "total_return": 5.0,
            "composite_score": 0.85,
            "sharpe": 1.3,
            "final_value": 105_000.0
        },
        {
            "experiment_id": "exp_clean_002",
            "strategy": "momentum",
            "level": "base",
            "timestamp": (now - timedelta(days=2)).isoformat(),
            "total_return": 8.0,
            "composite_score": 0.90,
            "sharpe": 1.5,
            "final_value": 108_000.0
        },
        {
            "experiment_id": "exp_clean_003",
            "strategy": "momentum",
            "level": "base",
            "timestamp": (now - timedelta(days=3)).isoformat(),
            "total_return": 3.0,
            "composite_score": 0.75,
            "sharpe": 1.0,
            "final_value": 103_000.0
        }
    ]

    for result in clean_results:
        with open(results_dir / f"{result['experiment_id']}.json", 'w') as f:
            json.dump(result, f)

    # Create archived pre-fix results (should not affect champion selection)
    archived_results = [
        {
            "experiment_id": "exp_archived_001",
            "strategy": "momentum",
            "level": "base",
            "timestamp": (now - timedelta(days=30)).isoformat(),
            "total_return": -99.5,
            "composite_score": -0.5,
            "sharpe": -2.0,
            "final_value": 500.0
        }
    ]

    for result in archived_results:
        with open(archive_dir / f"{result['experiment_id']}.json", 'w') as f:
            json.dump(result, f)

    import state_reader
    monkeypatch.setattr(state_reader, "RESULTS_DIR", results_dir)

    log_summary = read_python_logs(days_back=30)

    # Should count only 3 clean results
    assert log_summary["total_experiments_count"] == 3

    # Champion should be exp_clean_002 (highest score: 0.90)
    base_champion = log_summary["best_performers"]["base"]
    assert base_champion["experiment_id"] == "exp_clean_002"
    assert base_champion["score"] == 0.90

    # Verify archived result is not in best_performers
    all_champion_ids = {b["experiment_id"] for b in log_summary["best_performers"].values()}
    assert "exp_archived_001" not in all_champion_ids
