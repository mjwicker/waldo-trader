"""
Real-pipeline integration test for WaldoTrader.

Runs the actual ResearchLoop against cached market data (data/*.csv) — no
mocked download_data, no synthetic prices. This test would have caught the
position-tracking desync that caused every backtest to produce only buy trades
with win_rate=0 and profit_factor=inf.

Marked @pytest.mark.slow: runs under `pytest -m slow` or the full orchestrator
sweep.  Runtime: ~20–60s depending on hardware.
"""

import math
from pathlib import Path

import pytest

from research_loop import ResearchLoop


@pytest.fixture
def isolated_results(tmp_path: Path):
    """Results dir redirected to tmp so the test doesn't pollute results/."""
    return tmp_path / "results"


@pytest.mark.slow
def test_real_pipeline_produces_round_trips(isolated_results):
    """
    At least one variant must produce a completed sell trade when run against
    real cached market data.  win_rate > 0 and finite profit_factor are the
    minimum bar for a non-degenerate backtest.
    """
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        champion_threshold=0.0,
        output_dir=isolated_results,
    )

    summary = loop.run()

    all_results = summary["all_results"]
    assert all_results, "ResearchLoop produced no results at all"

    # Degenerate = all buys, no sells, win_rate=0, profit_factor=inf.
    # After the position-sync fix, none of the completed runs should hit this.
    degenerate = [
        r for r in all_results
        if r.get("status") == "degenerate"
    ]
    assert not degenerate, (
        f"{len(degenerate)} run(s) are structurally degenerate (buy-only, no sells): "
        + ", ".join(r.get("run_id", "?") for r in degenerate)
    )

    # At least one completed result must have real round-trips: a sell trade,
    # positive win_rate, and finite profit_factor.
    completed = [r for r in all_results if r.get("status") in ("keep", "discard")]
    assert completed, "No completed (non-crash) results — all runs failed or timed out"

    has_sells = any(
        any(t.get("action") == "sell" for t in r.get("trades", []))
        for r in completed
    )
    assert has_sells, (
        "No sell trades in any completed run — position tracking is broken "
        "(strategy never sees position > 0)"
    )

    has_round_trips = any(r.get("win_rate", 0.0) > 0.0 for r in completed)
    assert has_round_trips, (
        "win_rate is 0 in every completed run — no closed positions recorded"
    )

    finite_pf = any(
        math.isfinite(r.get("profit_factor", float("inf")))
        for r in completed
    )
    assert finite_pf, (
        "profit_factor is inf in every completed run — no realized P&L recorded"
    )
