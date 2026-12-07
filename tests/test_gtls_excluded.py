"""T-TRADER-GTLS-1: screener, trend, and the BlackRock rebuild omit delisted GTLS."""

from __future__ import annotations

import json
from pathlib import Path

import blackrock_universe
import screener
import trend_finder


def _write_members(path: Path) -> None:
    path.write_text(
        json.dumps(
            [
                {"symbol": "AAPL", "sector": "Information Technology"},
                {"symbol": "GTLS", "sector": "Industrials"},
                {"symbol": "MSFT", "sector": "Information Technology"},
            ]
        )
    )


def test_screener_query_list_omits_gtls(tmp_path: Path, monkeypatch) -> None:
    """A fresh member cache that still names GTLS is not what the screener downloads."""
    cache = tmp_path / "index_members_cache.json"
    _write_members(cache)
    monkeypatch.setattr(screener, "_MEMBER_CACHE", cache)

    symbols = [row["symbol"] for row in screener.load_or_refresh_members()]

    assert "GTLS" not in symbols
    assert symbols == ["AAPL", "MSFT"]


def test_trend_query_list_omits_gtls(tmp_path: Path, monkeypatch) -> None:
    """A fresh member cache that still names GTLS is not what the trend job downloads."""
    cache = tmp_path / "index_members_cache.json"
    _write_members(cache)
    monkeypatch.setattr(trend_finder, "_MEMBER_CACHE", cache)

    symbols = [row["symbol"] for row in trend_finder.load_members()]

    assert "GTLS" not in symbols
    assert symbols == ["AAPL", "MSFT"]


def test_blackrock_cache_read_omits_gtls(tmp_path: Path, monkeypatch) -> None:
    """The screener's BlackRock fetch drops GTLS even when the sector cache still has the row."""
    data_dir = tmp_path / "waldotrader_data"
    data_dir.mkdir()
    (data_dir / "blackrock_sector_cache.json").write_text(
        json.dumps(
            {
                "AAPL": {"sector": "Technology", "portfolio_pct": "1.0"},
                "GTLS": {"sector": "Industrials", "portfolio_pct": "0.02"},
            }
        )
    )
    monkeypatch.setattr(screener, "_DATA_DIR", data_dir)

    symbols = [row["symbol"] for row in screener._fetch_blackrock_universe()]

    assert symbols == ["AAPL"]


def test_builder_drops_gtls_without_replacement(tmp_path: Path, monkeypatch) -> None:
    """Top-N rebuild removes GTLS and does not promote the next holding or look it up."""
    holdings = tmp_path / "holdings.csv"
    holdings.write_text(
        "name,symbol,portfolio_pct\n"
        "Alpha,AAA,1.00\n"
        "Chart Industries,GTLS,0.50\n"
        "Beta,BBB,0.40\n"
    )
    cache = tmp_path / "blackrock_sector_cache.json"
    cache.write_text(
        json.dumps(
            {
                "AAA": {"sector": "X", "portfolio_pct": "1.00"},
                "GTLS": {"sector": "Industrials", "portfolio_pct": "0.50"},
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

    top = [row["symbol"] for row in blackrock_universe._load_top_symbols(2)]
    assert top == ["AAA"]

    blackrock_universe.build(limit=2)
    saved = json.loads(cache.read_text())

    assert "GTLS" not in saved
    assert "BBB" not in saved
    assert set(saved) == {"AAA"}
    assert looked == []
