"""Tests for result hygiene improvements: champion-only JSON writes and JSONL index."""

import json
import os
import pytest
from pathlib import Path
from datetime import datetime, timedelta
from unittest.mock import patch

from research_loop import ResearchLoop
from scripts.archive_prefixed_results import prune_old_results


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


class TestSaveJsonResultHygiene:
    """Tests for _save_json_result champion-only write behavior."""

    def test_save_json_result_writes_full_json_for_keep_status(self, temp_results):
        """_save_json_result writes full JSON only when status == 'keep'."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        result = {
            "run_id": "test_run_123",
            "strategy": "mean_reversion",
            "status": "keep",
            "sharpe": 2.5,
            "max_drawdown": -0.1,
            "total_return": 0.25,
            "win_rate": 0.65,
            "profit_factor": 1.8,
            "num_trades": 45,
            "variant_config": {"changes": {"rsi_period": 14}},
            "timestamp": datetime.now().isoformat(),
            "params_hash": "abc123",
            "elapsed_seconds": 5.0,
        }

        filepath = loop._save_json_result(result)

        # For "keep" status, should write actual JSON file
        assert filepath.exists(), f"Expected JSON file at {filepath}"
        assert filepath.name.endswith(".json")
        assert "test_run_123" in filepath.name

        # Verify JSON is valid and contains the result
        with open(filepath) as f:
            saved = json.load(f)
        assert saved["run_id"] == "test_run_123"
        assert saved["sharpe"] == 2.5

    def test_save_json_result_skips_json_for_discard_status(self, temp_results):
        """_save_json_result skips JSON write for status == 'discard'."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        result = {
            "run_id": "test_discard_456",
            "strategy": "mean_reversion",
            "status": "discard",
            "sharpe": 0.5,
            "max_drawdown": -0.2,
            "total_return": -0.05,
            "win_rate": 0.4,
            "profit_factor": 0.9,
            "num_trades": 20,
            "timestamp": datetime.now().isoformat(),
            "params_hash": "xyz789",
        }

        filepath = loop._save_json_result(result)

        # For "discard" status, should return virtual path (no actual JSON file)
        assert "(index only)" in filepath.name
        # The returned path should not exist
        actual_json_files = list(temp_results.glob("backtest_*.json"))
        assert len(actual_json_files) == 0, "Expected no JSON files written for 'discard' status"

    def test_save_json_result_skips_json_for_crash_status(self, temp_results):
        """_save_json_result skips JSON write for status == 'crash'."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        result = {
            "run_id": "test_crash_789",
            "strategy": "mean_reversion",
            "status": "crash",
            "error": "Timeout exceeded",
            "timestamp": datetime.now().isoformat(),
            "params_hash": "def456",
        }

        filepath = loop._save_json_result(result)

        # For "crash" status, should return virtual path (no actual JSON file)
        assert "(index only)" in filepath.name
        actual_json_files = list(temp_results.glob("backtest_*.json"))
        assert len(actual_json_files) == 0, "Expected no JSON files written for 'crash' status"

    def test_save_json_result_writes_jsonl_index_for_all_statuses(self, temp_results):
        """_save_json_result appends JSONL index row for ALL statuses (keep/discard/crash)."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        # Test with "keep" status
        result_keep = {
            "run_id": "run_keep_001",
            "strategy": "mean_reversion",
            "status": "keep",
            "sharpe": 2.0,
            "max_drawdown": -0.1,
            "total_return": 0.2,
            "win_rate": 0.6,
            "profit_factor": 1.5,
            "num_trades": 30,
            "timestamp": datetime.now().isoformat(),
            "params_hash": "hash1",
            "elapsed_seconds": 3.0,
        }
        loop._save_json_result(result_keep)

        # Test with "discard" status
        result_discard = {
            "run_id": "run_discard_002",
            "strategy": "mean_reversion",
            "status": "discard",
            "sharpe": 0.8,
            "max_drawdown": -0.3,
            "total_return": -0.1,
            "win_rate": 0.4,
            "profit_factor": 0.8,
            "num_trades": 25,
            "timestamp": datetime.now().isoformat(),
            "params_hash": "hash2",
            "elapsed_seconds": 2.5,
        }
        loop._save_json_result(result_discard)

        # Test with "crash" status
        result_crash = {
            "run_id": "run_crash_003",
            "strategy": "mean_reversion",
            "status": "crash",
            "error": "Timeout",
            "timestamp": datetime.now().isoformat(),
            "params_hash": "hash3",
        }
        loop._save_json_result(result_crash)

        # Check that JSONL index exists
        index_files = list(temp_results.glob("index_*.jsonl"))
        assert len(index_files) == 1, "Expected exactly one JSONL index file"

        # Verify all three runs are in the index
        with open(index_files[0]) as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 3, f"Expected 3 index rows, got {len(lines)}"

        # Verify each row is valid JSON
        rows = [json.loads(line) for line in lines]
        run_ids = [row["run_id"] for row in rows]
        assert "run_keep_001" in run_ids
        assert "run_discard_002" in run_ids
        assert "run_crash_003" in run_ids


class TestAppendIndexRow:
    """Tests for _append_index_row JSONL index writing."""

    def test_append_index_row_writes_valid_jsonl(self, temp_results):
        """_append_index_row writes a valid JSON object per line."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        result = {
            "run_id": "test_row_001",
            "strategy": "mean_reversion",
            "params_hash": "abc123",
            "timestamp": "2026-06-15T10:00:00",
            "sharpe": 1.5,
            "max_drawdown": -0.12,
            "win_rate": 0.55,
            "profit_factor": 1.3,
            "total_return": 0.15,
            "num_trades": 40,
            "elapsed_seconds": 4.2,
            "status": "keep",
        }

        loop._append_index_row(result)

        # Check index file exists
        index_files = list(temp_results.glob("index_*.jsonl"))
        assert len(index_files) == 1

        # Verify the row is valid JSON and contains expected fields
        with open(index_files[0]) as f:
            line = f.readline().strip()

        assert line, "Expected at least one line in JSONL file"
        row = json.loads(line)

        assert row["run_id"] == "test_row_001"
        assert row["sharpe"] == 1.5
        assert row["status"] == "keep"
        assert row["num_trades"] == 40

    def test_append_index_row_multiple_calls_append(self, temp_results):
        """_append_index_row appends additional rows without overwriting."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        # First call
        result1 = {
            "run_id": "row1",
            "strategy": "mean_reversion",
            "params_hash": "h1",
            "timestamp": "2026-06-15T10:00:00",
            "sharpe": 1.0,
            "max_drawdown": -0.1,
            "win_rate": 0.5,
            "profit_factor": 1.0,
            "total_return": 0.0,
            "num_trades": 30,
            "elapsed_seconds": 3.0,
            "status": "keep",
        }
        loop._append_index_row(result1)

        # Second call
        result2 = {
            "run_id": "row2",
            "strategy": "mean_reversion",
            "params_hash": "h2",
            "timestamp": "2026-06-15T10:01:00",
            "sharpe": 2.0,
            "max_drawdown": -0.05,
            "win_rate": 0.7,
            "profit_factor": 2.0,
            "total_return": 0.5,
            "num_trades": 50,
            "elapsed_seconds": 5.0,
            "status": "keep",
        }
        loop._append_index_row(result2)

        # Verify both rows exist
        index_files = list(temp_results.glob("index_*.jsonl"))
        assert len(index_files) == 1

        with open(index_files[0]) as f:
            lines = [line.strip() for line in f if line.strip()]

        assert len(lines) == 2, f"Expected 2 rows, got {len(lines)}"

        row1 = json.loads(lines[0])
        row2 = json.loads(lines[1])
        assert row1["run_id"] == "row1"
        assert row2["run_id"] == "row2"

    def test_append_index_row_handles_missing_fields(self, temp_results):
        """_append_index_row provides defaults for missing fields."""
        temp_results.mkdir(parents=True, exist_ok=True)
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        # Sparse result with minimal fields
        result = {
            "run_id": "sparse_001",
            "status": "crash",
            # Missing many fields that _append_index_row should default
        }

        loop._append_index_row(result)

        index_files = list(temp_results.glob("index_*.jsonl"))
        with open(index_files[0]) as f:
            line = f.readline().strip()

        row = json.loads(line)
        assert row["run_id"] == "sparse_001"
        assert row["status"] == "crash"
        # Check defaults
        assert row["sharpe"] == 0.0
        assert row["num_trades"] == 0
        assert row["elapsed_seconds"] == 0.0


class TestPruneOldResults:
    """Tests for prune_old_results function."""

    def test_prune_old_results_dry_run_no_deletion(self, temp_results):
        """prune_old_results in dry-run mode lists files but doesn't delete."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create test files with various mtimes
        old_file = temp_results / "backtest_old_result.json"
        old_file.write_text(json.dumps({"run_id": "old", "status": "completed"}))
        # Set mtime to 10 days ago
        old_mtime = (datetime.now() - timedelta(days=10)).timestamp()
        os.utime(old_file, (old_mtime, old_mtime))

        recent_file = temp_results / "backtest_recent_result.json"
        recent_file.write_text(json.dumps({"run_id": "recent", "status": "completed"}))
        # mtime is current (recent file)

        # Run dry-run
        deleted = prune_old_results(results_dir=temp_results, keep_days=7, dry_run=True)

        # Should report 1 file would be deleted
        assert deleted == 1

        # But files should still exist
        assert old_file.exists(), "Old file should still exist in dry-run mode"
        assert recent_file.exists(), "Recent file should still exist"

    def test_prune_old_results_deletes_old_files(self, temp_results):
        """prune_old_results deletes JSON files older than keep_days."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create old file (15 days old)
        old_file = temp_results / "backtest_very_old.json"
        old_file.write_text(json.dumps({"run_id": "old", "status": "completed"}))
        old_mtime = (datetime.now() - timedelta(days=15)).timestamp()
        os.utime(old_file, (old_mtime, old_mtime))

        # Create recent file (2 days old)
        recent_file = temp_results / "backtest_recent.json"
        recent_file.write_text(json.dumps({"run_id": "recent", "status": "completed"}))
        recent_mtime = (datetime.now() - timedelta(days=2)).timestamp()
        os.utime(recent_file, (recent_mtime, recent_mtime))

        # Run prune with keep_days=7
        deleted = prune_old_results(results_dir=temp_results, keep_days=7, dry_run=False)

        assert deleted == 1
        assert not old_file.exists(), "Old file should be deleted"
        assert recent_file.exists(), "Recent file should be preserved"

    def test_prune_old_results_skips_protected_files(self, temp_results):
        """prune_old_results skips current_champion.json and SCHEMA files."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create protected champion file (very old)
        champion_file = temp_results / "current_champion.json"
        champion_file.write_text(json.dumps({"strategy": "mean_reversion"}))
        old_mtime = (datetime.now() - timedelta(days=30)).timestamp()
        os.utime(champion_file, (old_mtime, old_mtime))

        # Create protected schema file (very old)
        schema_file = temp_results / "backtest_SCHEMA.json"
        schema_file.write_text(json.dumps({"schema": "v1"}))
        os.utime(schema_file, (old_mtime, old_mtime))

        # Create regular old file to delete
        old_regular = temp_results / "backtest_regular_old.json"
        old_regular.write_text(json.dumps({"run_id": "old"}))
        os.utime(old_regular, (old_mtime, old_mtime))

        deleted = prune_old_results(results_dir=temp_results, keep_days=7, dry_run=False)

        # Should delete only the regular file, not protected ones
        assert deleted == 1
        assert champion_file.exists(), "current_champion.json should be protected"
        assert schema_file.exists(), "backtest_SCHEMA.json should be protected"
        assert not old_regular.exists(), "Regular old file should be deleted"

    def test_prune_old_results_skips_tsv_and_jsonl(self, temp_results):
        """prune_old_results skips .tsv and .jsonl files."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create old TSV file
        old_tsv = temp_results / "backtest_old_results.tsv"
        old_tsv.write_text("run_id\tsharpe\ntest\t1.0\n")
        old_mtime = (datetime.now() - timedelta(days=30)).timestamp()
        os.utime(old_tsv, (old_mtime, old_mtime))

        # Create old JSONL index file
        old_jsonl = temp_results / "index_20260610.jsonl"
        old_jsonl.write_text('{"run_id": "test", "sharpe": 1.0}\n')
        os.utime(old_jsonl, (old_mtime, old_mtime))

        # Create old JSON file (not protected, should be deleted)
        old_json = temp_results / "backtest_old_result.json"
        old_json.write_text(json.dumps({"run_id": "test"}))
        os.utime(old_json, (old_mtime, old_mtime))

        deleted = prune_old_results(results_dir=temp_results, keep_days=7, dry_run=False)

        # Should delete only JSON, not TSV/JSONL
        assert deleted == 1
        assert old_tsv.exists(), ".tsv files should be preserved"
        assert old_jsonl.exists(), ".jsonl files should be preserved"
        assert not old_json.exists(), "Old JSON should be deleted"

    def test_prune_old_results_nonexistent_dir(self):
        """prune_old_results handles nonexistent directory gracefully."""
        nonexistent = Path("/tmp/nonexistent_waldo_results_dir_12345")

        deleted = prune_old_results(results_dir=nonexistent, keep_days=7, dry_run=False)

        assert deleted == 0, "Should return 0 for nonexistent directory"

    def test_prune_old_results_returns_count(self, temp_results):
        """prune_old_results returns correct deletion count."""
        temp_results.mkdir(parents=True, exist_ok=True)

        # Create 3 old files
        for i in range(3):
            old_file = temp_results / f"backtest_old_{i}.json"
            old_file.write_text(json.dumps({"run_id": f"old_{i}"}))
            old_mtime = (datetime.now() - timedelta(days=15)).timestamp()
            os.utime(old_file, (old_mtime, old_mtime))

        # Create 2 recent files
        for i in range(2):
            recent_file = temp_results / f"backtest_recent_{i}.json"
            recent_file.write_text(json.dumps({"run_id": f"recent_{i}"}))

        deleted = prune_old_results(results_dir=temp_results, keep_days=7, dry_run=False)

        assert deleted == 3, f"Expected 3 files deleted, got {deleted}"
        remaining = list(temp_results.glob("backtest_*.json"))
        assert len(remaining) == 2, f"Expected 2 files remaining, got {len(remaining)}"
