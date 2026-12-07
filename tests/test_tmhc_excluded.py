"""T-TRADER-TMHC-1: screener, trend, and the BlackRock rebuild omit TMHC (Yahoo: delisted)."""

from __future__ import annotations

import json
from pathlib import Path

import blackrock_universe
import screener
import trend_finder


def test_tmhc_and_gtls_both_excluded_with_reason() -> None:
    """TMHC joins the exclusion set with a reason; GTLS stays."""
    assert screener._EXCLUDED_SYMBOLS["TMHC"]
    assert "GTLS" in screener._EXCLUDED_SYMBOLS
    assert "TMHC" in blackrock_universe._excluded_symbols()
    assert "GTLS" in blackrock_universe._excluded_symbols()


def test_screener_and_trend_query_lists_omit_tmhc(tmp_path: Path, monkeypatch) -> None:
    """A fresh member cache that still names TMHC is not what either job downloads."""
    cache = tmp_path / "index_members_cache.json"
    cache.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "sector": "Information Technology"},
                {"symbol": "TMHC", "sector": "Consumer Discretionary"},
                {"symbol": "MSFT", "sector": "Information Technology"},
            ]
        )
    )
    monkeypatch.setattr(screener, "_MEMBER_CACHE", cache)
    monkeypatch.setattr(trend_finder, "_MEMBER_CACHE", cache)

    assert [r["symbol"] for r in screener.load_or_refresh_members()] == ["AAPL", "MSFT"]
    assert [r["symbol"] for r in trend_finder.load_members()] == ["AAPL", "MSFT"]


def test_builder_drops_tmhc_without_replacement(tmp_path: Path, monkeypatch) -> None:
    """Rebuild removes TMHC, emits no TMHC row, and does not promote or look up another name."""
    holdings = tmp_path / "holdings.csv"
    holdings.write_text(
        "name,symbol,portfolio_pct\n"
        "Alpha,AAA,1.00\n"
        "Taylor Morrison,TMHC,0.50\n"
        "Beta,BBB,0.40\n"
    )
    cache = tmp_path / "blackrock_sector_cache.json"
    cache.write_text(
        json.dumps(
            {
                "AAA": {"sector": "X", "portfolio_pct": "1.00"},
                "TMHC": {"sector": "Consumer Discretionary", "portfolio_pct": "0.50"},
            }
        )
    )
    monkeypatch.setattr(blackrock_universe, "_HOLDINGS_CSV", holdings)
    monkeypatch.setattr(blackrock_universe, "_SECTOR_CACHE", cache)
    looked: list[str] = []

    def _fake_lookup(symbol: str) -> str:
        looked.append(symbol)
        return "Unknown"

    monkeypatch.setattr(blackrock_universe, "_lookup_sector", _fake_lookup)

    blackrock_universe.build(limit=2)
    saved = json.loads(cache.read_text())

    assert set(saved) == {"AAA"}
    assert looked == []
