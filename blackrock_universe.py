#!/usr/bin/env python3
"""
WaldoTrader BlackRock universe builder.

Reads waldotrader_data/blackrock_holdings.csv (BlackRock's aggregate 13F equity
holdings, parsed from a slickcharts.com/blackrock copy-paste — 5,348 companies
ranked by portfolio weight) and enriches the top N by weight with GICS sector
via yfinance's per-ticker .info lookup, so the resulting list can slot into
screener.py's member format (symbol + sector) alongside the Wikipedia sources.

This is a slow, one-off/periodic build step (one yfinance .info call per
symbol — much slower than the batched OHLCV download in prepare.py) and is
intentionally NOT part of the weekly screener.py refresh path. Run this
separately when the universe needs rebuilding; screener.py just reads its
cached output.

Resumable: writes the cache after every symbol, so an interrupted run picks
up where it left off on the next invocation.

Usage:
  python3 blackrock_universe.py [--limit 1000]
"""

import csv
import json
import logging
import sys
import time
from pathlib import Path

import yfinance as yf

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

_REPO = Path(__file__).resolve().parent
_DATA_DIR = _REPO / "waldotrader_data"
_HOLDINGS_CSV = _DATA_DIR / "blackrock_holdings.csv"
_SECTOR_CACHE = _DATA_DIR / "blackrock_sector_cache.json"

DEFAULT_LIMIT = 1000
LOOKUP_BACKOFF_BASE_S = 2.0
LOOKUP_MAX_ATTEMPTS = 3
LOOKUP_SLEEP_S = 0.3  # between successful calls, to stay polite to Yahoo's endpoint


def _load_top_symbols(limit: int) -> list[dict[str, str]]:
    """Read blackrock_holdings.csv and return the top `limit` rows by portfolio weight."""
    with _HOLDINGS_CSV.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    rows.sort(key=lambda r: float(r["portfolio_pct"]), reverse=True)
    return rows[:limit]


def _load_cache() -> dict[str, dict[str, str]]:
    if _SECTOR_CACHE.exists():
        with _SECTOR_CACHE.open() as fh:
            return json.load(fh)
    return {}


def _save_cache(cache: dict[str, dict[str, str]]) -> None:
    with _SECTOR_CACHE.open("w") as fh:
        json.dump(cache, fh, indent=2)


def _lookup_sector(symbol: str) -> str:
    """
    Fetch sector via yfinance .info. Equities carry a `sector` field (GICS-style);
    ETFs/funds don't — fall back to `category` (e.g. "Large Blend"), then "ETF/Fund"
    if even that is missing, so ETF rows are tagged distinctly rather than dropped
    into a generic "Unknown" bucket that would misrepresent them as an equity sector.
    """
    for attempt in range(1, LOOKUP_MAX_ATTEMPTS + 1):
        try:
            info = yf.Ticker(symbol).info
            sector = info.get("sector")
            if sector:
                return str(sector)
            category = info.get("category")
            if category:
                return f"ETF/Fund: {category}"
            if info.get("quoteType") in ("ETF", "MUTUALFUND"):
                return "ETF/Fund"
            return "Unknown"
        except Exception:
            if attempt == LOOKUP_MAX_ATTEMPTS:
                log.exception("Sector lookup failed for %s after %d attempts", symbol, attempt)
                return "Unknown"
            time.sleep(LOOKUP_BACKOFF_BASE_S * (2 ** (attempt - 1)))
    return "Unknown"


def build(limit: int = DEFAULT_LIMIT) -> None:
    targets = _load_top_symbols(limit)
    cache = _load_cache()

    todo = [t for t in targets if t["symbol"] not in cache]
    log.info(
        "Top %d by weight: %d already cached, %d to fetch",
        len(targets), len(targets) - len(todo), len(todo),
    )

    for i, row in enumerate(todo, start=1):
        symbol = row["symbol"]
        sector = _lookup_sector(symbol)
        cache[symbol] = {"sector": sector, "portfolio_pct": row["portfolio_pct"]}
        _save_cache(cache)
        if i % 25 == 0 or i == len(todo):
            log.info("  [%d/%d] %s -> %s", i, len(todo), symbol, sector)
        time.sleep(LOOKUP_SLEEP_S)

    log.info("Done. %s now holds %d entries", _SECTOR_CACHE, len(cache))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build sector-enriched BlackRock universe")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Top N symbols by weight")
    args = parser.parse_args()
    build(limit=args.limit)
