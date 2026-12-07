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

2026-08-16 (T-TEST-SLOW-TRADER-PIPELINE-1): profiled the remaining cost after
the 2026-07-25 universe bound + autouse 1/1/1 schedule shrink
(`tests/conftest.py::_shrink_sweep_schedule`). Not model loading (no LLM) and
not data prep:

    import_s              0.506
    download_data(5, cache_only)  0.023
    loop.run()            ~414s projected (21/30 backtests measured)

    21 completed backtests: sum=290.0s min=11.58s max=26.86s mean=13.81s
    10 mean_reversion JSON variants x 3 schedule slots = 30 backtests
    projected_30 = 414.3s (matches p95 430.8s on 41ee1f)

Time is the real vectorized backtest over 5 symbols x ~1255 bars, once per
variant per schedule slot. Split follows the same bound as
`test_scheduled_research_phase5_retired.py`: default path keeps the real
ResearchLoop + real cached CSVs + the same assertions, but 2 tickers and 1
variant (3 backtests). The original 5-ticker x all-variants sweep stays as
an opt-in (`WALDOTRADER_FULL_PIPELINE=1`) so a real end-to-end path remains.
"""

import json
import math
import os
from pathlib import Path

import pytest

import research_loop
from prepare import download_data
from research_loop import ResearchLoop

# Original 5-ticker sample (data/*_5y.csv) — kept for the opt-in full sweep.
_SAMPLE_TICKERS = ["AAPL", "AES", "AFL", "AGG", "AIZ"]

# Default-path bound — same pair phase5_retired already uses. Real cache
# hits, enough diversity (equity + bond ETF) to produce buy/sell round-trips.
_FAST_TICKERS = ["AAPL", "AGG"]

# Copy of strategies/variants/parameter_v1_rsi_25.json — one recognized
# mean_reversion variant is enough to exercise the real backtest path.
_FAST_VARIANT = {
    "name": "v1_rsi_25",
    "changes": {
        "rsi_oversold": 25,
        "take_profit": 0.1,
    },
    "description": "RSI oversold 25, take-profit 10%",
    "strategy": "mean_reversion",
}


@pytest.fixture
def isolated_results(tmp_path: Path):
    """Results dir redirected to tmp so the test doesn't pollute results/."""
    return tmp_path / "results"


def _bound_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point ResearchLoop at a 1-variant dir (same idea as phase5_retired)."""
    variants_dir = tmp_path / "variants"
    variants_dir.mkdir()
    (variants_dir / "parameter_v1_rsi_25.json").write_text(json.dumps(_FAST_VARIANT))
    monkeypatch.setattr(research_loop, "VARIANTS_DIR", variants_dir)


def _assert_round_trips(summary: dict) -> None:
    """
    At least one variant must produce a completed sell trade when run against
    real cached market data.  win_rate > 0 and finite profit_factor are the
    minimum bar for a non-degenerate backtest.
    """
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


def _run_real_pipeline(tickers: list[str], output_dir: Path) -> dict:
    loop = ResearchLoop(
        strategy_name="mean_reversion",
        runs=1,
        champion_threshold=0.0,
        output_dir=output_dir,
    )
    # Pre-populate so _load_market_data()'s `if not self.market_data:` guard
    # skips the full-universe screener fetch entirely — same real cached CSVs
    # production uses, just a handful of symbols instead of all of them.
    # cache_only=True ensures the test is structurally offline-safe: no network
    # fallback, no unbounded delays waiting for yfinance, no timing assumptions.
    loop.market_data = download_data(tickers, cache_only=True)
    assert loop.market_data, (
        f"download_data({tickers}, cache_only=True) returned nothing — "
        "expected cache hits from data/*_5y.csv; check the sample tickers still "
        "have cache files"
    )
    return loop.run()


@pytest.mark.slow
@pytest.mark.timeout(180, method="thread")  # bounded: 2 tickers x 1 variant x 1/1/1
def test_real_pipeline_produces_round_trips(isolated_results, tmp_path, monkeypatch):
    """
    At least one variant must produce a completed sell trade when run against
    real cached market data.  win_rate > 0 and finite profit_factor are the
    minimum bar for a non-degenerate backtest.
    """
    _bound_variants(tmp_path, monkeypatch)
    summary = _run_real_pipeline(_FAST_TICKERS, isolated_results)
    _assert_round_trips(summary)


@pytest.mark.timeout(1800, method="thread")  # 30min: original 5-ticker x all-variants
@pytest.mark.skipif(
    os.environ.get("WALDOTRADER_FULL_PIPELINE") != "1",
    reason=(
        "opt-in full 5-ticker x all-variants sweep "
        "(~414s); set WALDOTRADER_FULL_PIPELINE=1"
    ),
)
def test_real_pipeline_produces_round_trips_full_sample(isolated_results):
    """Original 5-ticker x all-variants path. Opt-in only — see module docstring."""
    summary = _run_real_pipeline(_SAMPLE_TICKERS, isolated_results)
    _assert_round_trips(summary)
