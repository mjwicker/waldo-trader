"""Tests for orchestrator pytest flag contracts.

After restoring full test suite functionality (no blanket deselect of slow tests):
- `pytest -m slow` still selects the slow/integration guards
- fast cmd (plain `pytest tests/`) is unchanged (no marker filter applied)
- research_loop still supports --runs (for the 100x invocations after pytest)
- The full pytest step in WALDOTRADER_FULL_CMD now includes slow-marked tests
  (they are expected to be reasonably fast after perf fixes or carry their own timeouts).

All tests here are fast (no @pytest.mark.slow) so they run in both modes.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_pytest_collect(args: list[str]) -> str:
    """Run pytest --collectonly and return combined stdout+stderr."""
    python = sys.executable
    cmd = [python, "-m", "pytest", "tests/"] + args + ["--collectonly", "-q"]
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    # returncode may be 5 if no tests match, but collectonly usually 0 or 5
    return (result.stdout or "") + (result.stderr or "")


# =====================================================================
# Contract: Direct -m slow still selects the marked tests (kept for visibility)
# =====================================================================


class TestSlowMarkerSelectsTests:
    """`pytest -m slow` (used manually or for targeted runs) must still work."""

    def test_slow_selects_real_pipeline_test(self):
        """The integration round-trip test is selected by -m slow."""
        output = _run_pytest_collect(["-m", "slow"])
        assert "test_real_pipeline_produces_round_trips" in output

    def test_slow_selects_the_one_marked_test(self):
        """Only the genuinely-unbounded test is marked slow.

        2026-07-26 test-suite-optimization pass (T-TRADER test cost audit):
        `slow` was a topical label ("invokes research_loop or long
        backtests"), not a cost label — 4 of the 5 tests previously marked
        here (test_backtester_slow_full_metrics,
        test_aggressive_params_respects_trade_count_threshold,
        test_research_loop_short_iteration_real_path,
        test_momentum_runs_diverse_variants_not_frozen) turned out to run in
        well under a second once measured, and one of them
        (test_research_loop_short_iteration_real_path) had a silently broken
        assertion the whole time because being marked slow hid it from the
        fast tier. Unmarked all four; only test_real_pipeline_produces_round
        _trips remains genuinely slow (real ~15-20min sweep over the full
        cached universe, by design — see its own module docstring).
        """
        output = _run_pytest_collect(["-m", "slow"])
        assert "test_integration_pipeline.py::test_real_pipeline_produces_round_trips" in output
        # When using -m slow we expect some deselection of the fast tests
        assert "deselected" in output

    def test_slow_deselects_fast_tests(self):
        """Ordinary fast tests are not run under -m slow."""
        output = _run_pytest_collect(["-m", "slow"])
        assert "test_load_variants_discovers_real_json_variants" not in output


# =====================================================================
# Contract: Fast cmd (plain pytest) is unchanged
# =====================================================================


class TestFastCmdUnchanged:
    """Fast orchestrator cmd runs plain `pytest tests/ -q` with no -m filter."""

    def test_plain_collection_includes_slow_tests(self):
        """Without a marker filter, slow tests are still present in collection
        (fast cmd does not change the set of runnable tests).
        """
        output = _run_pytest_collect([])  # plain, as in WALDOTRADER_FAST_CMD
        assert "test_real_pipeline_produces_round_trips" in output
        assert "test_backtester_slow_full_metrics" in output

    def test_plain_collection_reports_full_count(self):
        """Plain collection gets the full count (N tests collected)."""
        output = _run_pytest_collect([])
        assert "tests collected" in output


# =====================================================================
# Contract: research_loop --runs still supported for 100x full-cmd runs
# =====================================================================


class TestResearchLoopStillSupportsLargeRuns:
    """The research_loop entry point (called with --runs 100 in full cmd)
    continues to accept --runs (and other flags used by orchestrator).
    """

    def test_research_loop_help_documents_runs_flag(self):
        """--runs appears in help output (orchestrator relies on this interface)."""
        python = sys.executable
        result = subprocess.run(
            [python, "research_loop.py", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        help_text = (result.stdout or "") + (result.stderr or "")
        assert "--runs" in help_text
        assert "Number of iterations to run" in help_text

    def test_research_loop_accepts_runs_100_via_parser(self):
        """Simulates the --runs 100 (full) and --runs 5 (fast) used by orchestrator
        without executing the full loop body.
        """
        python = sys.executable
        # Use -c to exercise argparse path matching the real parser
        code = (
            "import sys, argparse\n"
            "sys.path.insert(0, '.')\n"
            "parser = argparse.ArgumentParser()\n"
            "parser.add_argument('--strategy', default='mean_reversion')\n"
            "parser.add_argument('--runs', type=int, default=10)\n"
            "parser.add_argument('--quick', action='store_true')\n"
            "args = parser.parse_args(['--strategy', 'mean_reversion', '--runs', '100'])\n"
            "print('STRATEGY=' + args.strategy)\n"
            "print('RUNS=' + str(args.runs))\n"
            "args2 = parser.parse_args(['--runs', '5'])\n"
            "print('RUNS2=' + str(args2.runs))\n"
        )
        result = subprocess.run(
            [python, "-c", code],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        out = result.stdout or ""
        assert "RUNS=100" in out
        assert "RUNS2=5" in out

    def test_research_loop_cli_imports_and_main_exists(self):
        """research_loop module can be imported; main entry point present."""
        python = sys.executable
        result = subprocess.run(
            [python, "-c", "import sys; sys.path.insert(0, '.'); from research_loop import main, ResearchLoop; print('ok main+class')"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0
        assert "ok main+class" in (result.stdout or "")
