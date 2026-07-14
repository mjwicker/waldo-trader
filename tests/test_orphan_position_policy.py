"""Orphan position exit policy: held symbols always join the download universe."""

from __future__ import annotations

from live_executor import held_symbols_missing_from_universe


def test_held_extra_empty_when_all_in_screener():
    held = {"AAPL": 1.0, "MSFT": 2.0}
    extra = held_symbols_missing_from_universe(
        held, growth_tickers=["AAPL"], stable_tickers=["MSFT"]
    )
    assert extra == []


def test_held_extra_lists_out_of_universe_positions():
    # AXON/HOOD/MRNA pattern: live positions whose symbols left both families
    held = {"AXON": 10.0, "HOOD": 5.0, "MRNA": 3.0, "AAPL": 1.0}
    extra = held_symbols_missing_from_universe(
        held,
        growth_tickers=["AAPL", "NVDA"],
        stable_tickers=["JNJ"],
    )
    assert extra == ["AXON", "HOOD", "MRNA"]


def test_held_extra_accepts_list_of_symbols():
    extra = held_symbols_missing_from_universe(
        ["ZZZ", "AAA"],
        growth_tickers=["AAA"],
        stable_tickers=[],
    )
    assert extra == ["ZZZ"]


def test_union_download_list_includes_held_and_screened():
    """Document the executor contract: download = screened ∪ held_extra."""
    growth = ["NVDA"]
    stable = ["JNJ"]
    held = {"AXON": 1.0, "NVDA": 2.0}
    extra = held_symbols_missing_from_universe(held, growth, stable)
    download_set = set(growth) | set(stable) | set(extra)
    assert "AXON" in download_set
    assert "NVDA" in download_set
    assert "JNJ" in download_set
