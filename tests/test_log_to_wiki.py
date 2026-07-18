"""Tests for _log_to_wiki() method in ResearchLoop.

Validates that backtest results are logged to the project activity log
(logs/activity.md; path overridable via WIKI_LOG_PATH) in the correct format.
Tests cover:
  - Log line format matches spec exactly
  - Zero completed results (should not crash)
  - Mixed success/crash statuses (should show ALERT)
  - File write permission handling when log path doesn't exist
"""

import json
import pytest
from pathlib import Path
from datetime import datetime
from unittest.mock import patch, MagicMock

from research_loop import ResearchLoop


@pytest.fixture
def temp_results(tmp_path: Path):
    """Isolated results dir per test."""
    return tmp_path / "results"


@pytest.fixture
def temp_wiki_log(tmp_path: Path):
    """Temporary project activity log for testing (historical fixture name)."""
    log_dir = tmp_path / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "activity.md"
    return log_file


class TestLogToWiki:
    """Tests for _log_to_wiki() method."""

    def test_log_format_matches_spec(self, temp_results, temp_wiki_log):
        """Log line format matches spec: ## [YYYY-MM-DD] waldo-trader | backtest | sweep — strategy: X, runs: N, best_sharpe: Y.YY, avg_trades: Z, status: OK/ALERT"""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        # Mock the WIKI_LOG_PATH to use temp_wiki_log
        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
                {"status": "completed", "sharpe": 0.85, "num_trades": 35},
            ],
            "strategy": "mean_reversion",
            "total_runs": 2,
            # Include new fields for augmented wiki line format
            "variants_tested": 5,
            "variant_sources": {"json": 2, "grid": 3},
            "timing": {"total_elapsed": 12.34, "avg_elapsed": 2.468, "max_elapsed": 5.0, "p95_elapsed": 4.5, "variants_json": 2, "variants_grid": 3},
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        # Read written log
        assert temp_wiki_log.exists(), "Wiki log file was not created"
        content = temp_wiki_log.read_text()
        lines = content.strip().split("\n")

        # First line should be the log entry
        log_line = lines[0]

        # Verify format: ## [YYYY-MM-DD] waldo-trader | backtest | sweep — ...
        assert log_line.startswith("## ["), "Log line must start with '## ['"
        assert "] waldo-trader | backtest | sweep —" in log_line, "Log line must contain category and separator"

        # Verify all required fields are present (original + new sweep cost fields)
        assert "strategy: mean_reversion" in log_line, "Strategy field missing"
        assert "runs: 2" in log_line, "Runs field missing"
        assert "best_sharpe:" in log_line, "best_sharpe field missing"
        assert "avg_trades:" in log_line, "avg_trades field missing"
        assert "status:" in log_line, "status field missing"
        # New fields per spec
        assert "variants: 5 (grid:3)" in log_line, "variants/grid field missing from wiki log"
        assert "avg_elapsed:" in log_line and "s" in log_line.split("avg_elapsed:")[1][:10], "avg_elapsed field missing"
        assert "total_elapsed:" in log_line and "s" in log_line.split("total_elapsed:")[1][:10], "total_elapsed field missing"

        # Extract and verify date format
        date_match = log_line[3:13]  # Extract [YYYY-MM-DD]
        assert len(date_match) == 10, "Date must be YYYY-MM-DD format"
        assert date_match.count("-") == 2, "Date must have exactly 2 hyphens"

    def test_zero_completed_results_no_crash(self, temp_results, temp_wiki_log):
        """With zero completed results, _log_to_wiki should not crash."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "crash", "sharpe": 0.0, "num_trades": 0},
                {"status": "timeout", "sharpe": 0.0, "num_trades": 0},
            ],
            "strategy": "mean_reversion",
            "total_runs": 2,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            # Should not raise
            loop._log_to_wiki(summary)

        assert temp_wiki_log.exists(), "Wiki log file should be created even with zero completed results"
        content = temp_wiki_log.read_text()

        # Should have log entry with best_sharpe: 0.00
        assert "best_sharpe: 0.00" in content or "best_sharpe: 0" in content, \
            "Zero completed results should produce best_sharpe of 0"
        assert "avg_trades: 0" in content, "Zero trades should be logged"

    def test_empty_results_list_returns_early(self, temp_results, temp_wiki_log):
        """With empty all_results, _log_to_wiki should return early without writing."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [],
            "strategy": "mean_reversion",
            "total_runs": 1,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        # File should not be created or should remain empty
        if temp_wiki_log.exists():
            content = temp_wiki_log.read_text()
            assert content == "", "Empty results should not write to log"

    def test_mixed_success_crash_shows_alert(self, temp_results, temp_wiki_log):
        """With mixed success and crash statuses, status should be ALERT."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
                {"status": "crash", "error": "timeout", "num_trades": 0},
                {"status": "completed", "sharpe": 0.95, "num_trades": 30},
            ],
            "strategy": "mean_reversion",
            "total_runs": 3,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        assert "status: ALERT" in content, "Mixed success/crash should show ALERT status"

    def test_all_success_shows_ok(self, temp_results, temp_wiki_log):
        """With all successful results, status should be OK."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
                {"status": "completed", "sharpe": 0.95, "num_trades": 30},
            ],
            "strategy": "mean_reversion",
            "total_runs": 2,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        assert "status: OK" in content, "All successful results should show OK status"

    def test_best_sharpe_calculation(self, temp_results, temp_wiki_log):
        """best_sharpe should be max of completed results (excluding crashes)."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 0.5, "num_trades": 10},
                {"status": "completed", "sharpe": 2.15, "num_trades": 42},  # Best
                {"status": "crash", "sharpe": 99.0, "num_trades": 0},  # Should be ignored
                {"status": "completed", "sharpe": 1.5, "num_trades": 20},
            ],
            "strategy": "mean_reversion",
            "total_runs": 3,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        # Best should be 2.15, not the crash's 99.0
        assert "best_sharpe: 2.15" in content, \
            "best_sharpe should use only completed results (exclude crash with sharpe 99.0)"

    def test_avg_trades_calculation(self, temp_results, temp_wiki_log):
        """avg_trades should be mean of trades from non-crash/timeout/error results."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 40},
                {"status": "completed", "sharpe": 0.95, "num_trades": 50},
                {"status": "crash", "num_trades": 0},
                {"status": "timeout", "num_trades": 0},
            ],
            "strategy": "mean_reversion",
            "total_runs": 3,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        # avg_trades filters out crash/timeout/error, so only considers completed
        # (40 + 50) / 2 = 45
        assert "avg_trades: 45" in content, \
            "avg_trades should be 45 (average of 40 and 50)"

    def test_wiki_path_not_existing_handled_gracefully(self, temp_results):
        """If Wiki path doesn't exist, should handle gracefully (create parent dirs or warn)."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
            ],
            "strategy": "mean_reversion",
            "total_runs": 1,
        }

        # Use a non-existent path
        nonexistent_wiki_log = Path("/nonexistent/path/that/does/not/exist/log.md")

        with patch("research_loop.WIKI_LOG_PATH", nonexistent_wiki_log):
            # Should not crash, but may log a warning
            loop._log_to_wiki(summary)
            # If it crashes, the test fails; if it handles gracefully, it passes

    def test_prepends_new_entry_to_existing_file(self, temp_results, temp_wiki_log):
        """New log entry should be prepended to existing file (not appended)."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        # Create existing log with one entry
        existing_entry = "## [2026-05-29] waldo-trader | backtest | sweep — strategy: momentum, runs: 5, best_sharpe: 1.50, avg_trades: 25, status: OK\n"
        temp_wiki_log.write_text(existing_entry)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 2.0, "num_trades": 50},
            ],
            "strategy": "mean_reversion",
            "total_runs": 1,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        lines = content.strip().split("\n")

        # New entry should be first
        assert "mean_reversion" in lines[0], "New entry should be first line"
        # Old entry should still exist
        assert "momentum" in content, "Existing entry should be preserved"

    def test_date_in_log_line_is_today(self, temp_results, temp_wiki_log):
        """Log line date should be today's date."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
            ],
            "strategy": "mean_reversion",
            "total_runs": 1,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        today = datetime.now().strftime("%Y-%m-%d")

        assert f"## [{today}]" in content, f"Log line should contain today's date: {today}"

    def test_per_candidate_mode_logging(self, temp_results, temp_wiki_log):
        """Per-candidate mode should log with strategy='per_candidate_sweep'."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
            ],
            "strategy": "per_candidate_sweep",  # Per-candidate mode
            "total_runs": 1,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        assert "strategy: per_candidate_sweep" in content, \
            "Per-candidate mode should log with correct strategy name"

    def test_degenerate_status_counts_as_crash(self, temp_results, temp_wiki_log):
        """Degenerate status should be counted as crash for determining ALERT."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=1, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.15, "num_trades": 42},
                {"status": "degenerate", "sharpe": 0.0, "num_trades": 100},
            ],
            "strategy": "mean_reversion",
            "total_runs": 2,
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        assert "status: ALERT" in content, "Degenerate results should trigger ALERT status"


    def test_log_line_includes_sweep_cost_fields(self, temp_results, temp_wiki_log):
        """Wiki log line must include the new variants/grid/elapsed fields (graceful when timing absent)."""
        loop = ResearchLoop(strategy_name="mean_reversion", runs=3, output_dir=temp_results)

        summary = {
            "all_results": [
                {"status": "completed", "sharpe": 1.0, "num_trades": 10, "elapsed_seconds": 1.5},
                {"status": "completed", "sharpe": 1.2, "num_trades": 20, "elapsed_seconds": 2.5},
            ],
            "strategy": "momentum",
            "total_runs": 3,
            "variants_tested": 4,
            "variant_sources": {"json": 1, "grid": 3},
            "timing": {"total_elapsed": 4.0, "avg_elapsed": 2.0, "variants_json": 1, "variants_grid": 3},
        }

        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary)

        content = temp_wiki_log.read_text()
        # per extended format in _log_to_wiki
        assert "variants: 4 (grid:3)" in content
        assert "avg_elapsed: 2.0s" in content
        assert "total_elapsed: 4.0s" in content
        assert "status: OK" in content

        # Also verify graceful fallback when fields absent (should not crash, defaults applied)
        summary2 = {
            "all_results": [{"status": "completed", "sharpe": 0.5, "num_trades": 5}],
            "strategy": "mean_reversion",
            "total_runs": 1,
            # deliberately no variants/timing
        }
        temp_wiki_log.write_text("")  # reset
        with patch("research_loop.WIKI_LOG_PATH", temp_wiki_log):
            loop._log_to_wiki(summary2)
        content2 = temp_wiki_log.read_text()
        assert "variants: 0 (grid:0)" in content2
        assert "avg_elapsed: 0.0s" in content2
        assert "total_elapsed: 0.0s" in content2
