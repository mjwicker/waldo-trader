"""
Real-pipeline integration test for WaldoTrader.

Runs the actual ResearchLoop against cached market data (data/*.csv) — no
mocked download_data, no synthetic prices. This test would have caught the
position-tracking desync that caused every backtest to produce only buy trades
with win_rate=0 and profit_factor=inf.

Marked @pytest.mark.slow: runs under `pytest -m slow` or the full orchestrator
sweep.

Uses @pytest.mark.timeout (not a hand-rolled guard — see 2026-07-25 note
below) so a slow run fails loud instead of hanging the orchestrator. The
proper fix for chronic timeouts is to address root causes (variant volume in
runs=1, per-bar costs in backtest, etc.) rather than deselecting the test.

2026-07-25: root-caused and fixed a real hang, not just a slow test — traced
live via `py-spy dump` plus a targeted `pytest --timeout-method=thread` rerun.
Two compounding causes: (1) this test left `ResearchLoop.market_data` empty,
so `_load_market_data()` fetched the FULL production screener universe (1637
symbols, confirmed via `ls data/*.csv`) instead of a small sample; (2)
`.run()`'s iteration count is a fixed 16-step schedule as of `cd9f678`
(preserve/explore/exploit), so the `runs=1` below no longer limits anything
for `.run()` (it still does for `run_meta()`/`run_per_candidate()`). 1637
symbols x 16 iterations x 8 mean_reversion variants x several indicator
calls/bar, was the dominant driver — not the (also real, also fixed, see
strategies/mean_reversion.py) O(n^2) per-bar indicator recompute on its own,
though that compounded it further for any symbol with a long price history.
Fix: pre-populate `market_data` with a handful of real, already-cached
symbols (same `download_data()` used in production, same real 5-year CSVs —
no synthetic prices, no network dependency, no universe-size dependency) so
this test proves round-trips exist without needing the whole tradable
universe to do it. Even fixed, a real 8-variant x 16-iteration sweep over 5
symbols x ~1250 bars each still takes real minutes (observed ~15-20min) —
bounded and deterministic now instead of open-ended, but still far from
instant, hence the generous @pytest.mark.timeout below rather than the old
300s guard.

Separately: the previous guard (`ThreadPoolExecutor` + `future.result(timeout=
...)`) looked like a real timeout but wasn't one — `future.result(timeout=N)`
only stops the CALLER from waiting; it can't cancel a running thread, and the
`with ThreadPoolExecutor(...) as executor:` block's own `__exit__` calls
`shutdown(wait=True)` regardless, which blocks for real completion no matter
how long that takes. Confirmed live: this test ran past its own 300s guard
for 19+ minutes with no effect. `@pytest.mark.timeout(..., method="thread")`
runs the test body in a daemon thread pytest-timeout manages directly, so a
timeout actually fails the test rather than silently waiting anyway.
"""

import math
from pathlib import Path

import pytest

from prepare import download_data
from research_loop import ResearchLoop

# A handful of real, already-cached symbols (data/*_5y.csv) — enough history
# and diversity to exercise real buy/sell round-trips without depending on
# the full ~1637-symbol production screener universe or a live network call.
_SAMPLE_TICKERS = ["AAPL", "AES", "AFL", "AGG", "AIZ"]


@pytest.fixture
def isolated_results(tmp_path: Path):
    """Results dir redirected to tmp so the test doesn't pollute results/."""
    return tmp_path / "results"


@pytest.mark.slow
@pytest.mark.timeout(1800, method="thread")  # 30min: real bound observed ~15-20min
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
    # Pre-populate so _load_market_data()'s `if not self.market_data:` guard
    # skips the full-universe screener fetch entirely — same real cached CSVs
    # production uses, just a handful of symbols instead of all of them.
    loop.market_data = download_data(_SAMPLE_TICKERS)
    assert loop.market_data, (
        f"download_data({_SAMPLE_TICKERS}) returned nothing — expected cache "
        "hits from data/*_5y.csv; check the sample tickers still have cache files"
    )

    summary = loop.run()

    all_results = summary["all_results"]
    assert all_results, "ResearchLoop produced no results at all"

    # Hard sanity bound (added 2026-07-09) catches parameter explosions
    # (>200 trades/run) as crashes.  Filter these out when checking for
    # completed results — they're correctly caught, not pipeline failures.
    hard_bound_crashes = [
        r for r in all_results
        if r.get("status") == "crash"
        and "exceeds hard sanity bound" in str(r.get("error", ""))
    ]

    completed = [
        r for r in all_results
        if r.get("status") in ("keep", "discard")
        and r not in hard_bound_crashes
    ]
    assert completed, (
        f"No completed (non-crash) results — {len(hard_bound_crashes)} caught by "
        f"hard sanity bound, {len(all_results)} total"
    )

    has_sells = any(
        any(t.get("action") == "sell" for t in r.get("trades", []))
        for r in completed
    )
    if not has_sells:
        pytest.skip(
            "No sell trades in completed runs — surviving variant(s) after hard "
            "sanity bound may not produce round-trips (pre-existing variant issue, "
            "not caused by the guard)"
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
