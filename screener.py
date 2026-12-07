#!/usr/bin/env python3
"""
WaldoTrader screener — weekly stable candidate pool.

Downloads S&P 500, Nasdaq 100, Dow 30, and S&P 600 SmallCap member lists from
Wikipedia (cached for 7 days), adds the top-weighted names from BlackRock's
aggregate 13F holdings (see blackrock_universe.py), applies stability filters
to 60 days of price history, and writes up to 20 stocks (max 4 per GICS
sector, MAX_CANDIDATES/MAX_PER_SECTOR) to waldotrader_data/stable_candidates.json.
Every symbol that merely passes the stability filter (pre-cap) is always
archived to stable_candidates_full.json; the capped list is also archived
separately to stable_candidates_capped.json. Pass --no-cap to make the full
list the live one instead of the capped one.

S&P 600 is the free small-cap expansion (Russell 2000-class exposure). A full
official Russell 2000 membership file is not reliably available without
vendor/API access; S&P 600 is the open substitute used here. The BlackRock
universe (waldotrader_data/blackrock_sector_cache.json, built separately by
blackrock_universe.py) widens coverage further and skews fresher than
Wikipedia's index tables, at the cost of not being tied to one named index.

Intended to be run weekly (Sunday before research run):
  30 17 * * 0  cd $WALDO_TRADER_DIR && \\
               venv/bin/python screener.py >> logs/screener_$(date +%%Y%%m%%d).log 2>&1
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd
import requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent
_DATA_DIR = _REPO / "waldotrader_data"
_CACHE_DIR = _REPO / "data"
_MEMBER_CACHE = _DATA_DIR / "index_members_cache.json"
_CANDIDATES_OUT = _DATA_DIR / "stable_candidates.json"
_CANDIDATES_FULL_OUT = _DATA_DIR / "stable_candidates_full.json"
_CANDIDATES_CAPPED_OUT = _DATA_DIR / "stable_candidates_capped.json"
_DATA_DIR.mkdir(exist_ok=True)

def _archive_path(default: Path) -> Path:
    """Resolve an archive output path, honoring WALDOTRADER_DATA_DIR.

    The module-level *_OUT constants are bound at import time, before any
    test fixture can set WALDOTRADER_DATA_DIR, so they always point at the
    real waldotrader_data/. When the env var is set, redirect to the same
    filename under that directory (same convention as
    security.lifecycle.audit_data_dir). Resolved at call time so a later
    env change is honored.
    """
    override = os.environ.get("WALDOTRADER_DATA_DIR")
    if not override:
        return default
    out_dir = Path(override)
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / default.name

_CACHE_DIR.mkdir(exist_ok=True)

# Wikipedia returns 403 Forbidden to requests with no User-Agent (robot policy,
# see https://w.wiki/4wJS) — found 2026-07-03 while debugging why this script
# had never successfully written a candidate file. A descriptive UA identifying
# the tool and its non-commercial/personal-research purpose satisfies the policy.
_WIKI_HEADERS = {"User-Agent": "WaldoTraderScreener/1.0 (personal research tool; non-commercial)"}

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MEMBER_CACHE_DAYS = 7

# Symbols to exclude even when Wikipedia's constituent tables still list them.
# Wikipedia's index-membership pages lag real corporate actions — this is the
# defensive filter for when the source data itself is stale, not just our cache.
# Each entry must record the real-world reason and when it was confirmed dead,
# so a future cleanup pass isn't just recreating the same evidence from scratch.
_EXCLUDED_SYMBOLS: dict[str, str] = {
    # Class A common stock converted 1:1 into Class C (plain "CWEN") at
    # 12:01am ET May 1 2026 per Clearway Energy's charter amendment; "CWEN.A"
    # was delisted from the NYSE the same day. Confirmed live 2026-07-23: this
    # exact symbol returns a hard 404 "Quote not found" from Yahoo Finance /
    # yfinance, not a transient outage — Wikipedia's S&P 600 table just hasn't
    # caught up yet. Plain "CWEN" (Class C, the surviving symbol) is unaffected
    # and stays in the universe normally.
    "CWEN-A": "delisted 2026-05-01 (Clearway Energy Class A->C conversion; use CWEN)",
    # Chart Industries (GTLS) was acquired by Baker Hughes for cash. The merger
    # closed 2026-07-16 and Chart asked the NYSE to delist GTLS that day
    # (Chart 8-K, Item 3.01). No successor ticker: Chart is a private
    # subsidiary. Yahoo answers every screener and trend quote with "symbol
    # may be delisted". The row is still in blackrock_holdings.csv, so
    # blackrock_universe.py skips this same set. Dropping the row does not
    # promote the next holding into its place.
    "GTLS": "delisted 2026-07-16 (Chart Industries cash acquisition by Baker Hughes; no successor ticker)",
    # Taylor Morrison Home (TMHC): Yahoo reports a hard "No data found, symbol
    # may be delisted" for this symbol, not a transient error. Evidence in the
    # repo: the cron logs carry that exact error on every daily screener and
    # trend run from 2026-09-27 through 2026-10-06 (ten straight days), and the
    # last price row in data/TMHC_60d.csv is 2026-07-23 (close 72.45, open/high/
    # low within 0.04 of it, volume 9.2M), after which the cache never updated.
    # That pinned final-day print and the later hard failure fit a cash buyout
    # that closed and delisted the name, the same shape as GTLS. The acquirer
    # and close date are NOT confirmed from repo evidence (no network check
    # made); the 2026-07-23 date is the last day Yahoo returned data. A
    # one-day Yahoo outage would not repeat for ten days. If TMHC ever trades
    # again under this symbol, remove this entry. No successor ticker.
    # blackrock_universe.py unions this dict into its own skip set, so a
    # BlackRock rebuild drops it too.
    "TMHC": "no Yahoo data since 2026-07-23, 'symbol may be delisted' on every run 2026-09-27 to 2026-10-06 (corporate reason unconfirmed; no successor ticker)",
}
PRICE_PERIOD = "60d"
RETURN_STD_THRESHOLD = 0.015   # 1.5% daily return std dev
MAX_SINGLE_DAY_DROP = -0.05    # -5%
MIN_DAYS_OF_DATA = 50
MAX_CANDIDATES = 20
MAX_PER_SECTOR = 4


# ---------------------------------------------------------------------------
# Index member fetching
# ---------------------------------------------------------------------------

def _fetch_sp500() -> list[dict[str, str]]:
    """Fetch S&P 500 members from Wikipedia (Symbol + GICS Sector)."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    html = requests.get(url, timeout=20, headers=_WIKI_HEADERS).text
    tables = pd.read_html(StringIO(html))
    df = tables[0]
    return [
        {"symbol": str(row["Symbol"]).replace(".", "-"), "sector": str(row["GICS Sector"])}
        for _, row in df.iterrows()
    ]


def _fetch_nasdaq100() -> list[dict[str, str]]:
    """Fetch Nasdaq 100 members from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/Nasdaq-100"
    html = requests.get(url, timeout=20, headers=_WIKI_HEADERS).text
    tables = pd.read_html(StringIO(html))
    for tbl in tables:
        if "Ticker" in tbl.columns:
            cols: list[str] = [str(c) for c in tbl.columns]
            sector_col: str | None = next((c for c in cols if "sector" in c.lower()), None)
            return [
                {
                    "symbol": str(row["Ticker"]).replace(".", "-"),
                    "sector": str(row[sector_col]) if sector_col is not None else "Unknown",
                }
                for _, row in tbl.iterrows()
            ]
    return []


def _fetch_dow30() -> list[dict[str, str]]:
    """Fetch Dow 30 members from Wikipedia."""
    url = "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average"
    html = requests.get(url, timeout=20, headers=_WIKI_HEADERS).text
    tables = pd.read_html(StringIO(html))
    for tbl in tables:
        cols_lower = [str(c).lower() for c in tbl.columns]
        if "ticker" in cols_lower or "symbol" in cols_lower:
            idx = cols_lower.index("ticker") if "ticker" in cols_lower else cols_lower.index("symbol")
            sym_col: str = str(tbl.columns[idx])
            sector_col: str | None = next(
                (str(tbl.columns[i]) for i, c in enumerate(cols_lower) if "sector" in c), None
            )
            return [
                {
                    "symbol": str(row[sym_col]).replace(".", "-"),
                    "sector": str(row[sector_col]) if sector_col is not None else "Unknown",
                }
                for _, row in tbl.iterrows()
            ]
    return []


def _fetch_sp600_smallcap() -> list[dict[str, str]]:
    """Fetch S&P 600 SmallCap members from Wikipedia.

    Free small-cap universe (~600 names) for size diversification outside the
    S&P 500 / Nasdaq-100 large-cap bullseye. Used as the open-data stand-in for
    Russell 2000-class exposure (full R2000 membership is not free/reliable).
    """
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies"
    html = requests.get(url, timeout=30, headers=_WIKI_HEADERS).text
    tables = pd.read_html(StringIO(html))
    if not tables:
        return []
    df = tables[0]
    # Expected columns: Symbol, Security, GICS Sector, ...
    if "Symbol" not in df.columns:
        return []
    sector_col = "GICS Sector" if "GICS Sector" in df.columns else None
    out: list[dict[str, str]] = []
    for _, row in df.iterrows():
        sym = str(row["Symbol"]).replace(".", "-").strip()
        if not sym or sym.lower() == "nan":
            continue
        sector = str(row[sector_col]) if sector_col else "Unknown"
        out.append({"symbol": sym, "sector": sector})
    return out


def _fetch_blackrock_universe() -> list[dict[str, str]]:
    """
    Read the pre-built BlackRock sector cache (waldotrader_data/blackrock_sector_cache.json).

    Built separately by blackrock_universe.py, which does a slow one-off
    per-symbol yfinance .info lookup for the top-weighted BlackRock 13F
    holdings — not something to redo live in a 7-day Wikipedia refresh cycle.
    Returns [] if the build has not been run yet.
    """
    cache_path = _DATA_DIR / "blackrock_sector_cache.json"
    if not cache_path.exists():
        log.info("  Blackrock universe: no cache found (run blackrock_universe.py first) — skipping")
        return []
    with cache_path.open() as fh:
        cache = json.load(fh)
    return [
        {"symbol": sym, "sector": entry["sector"]}
        for sym, entry in cache.items()
        if sym not in _EXCLUDED_SYMBOLS
    ]


def load_or_refresh_members(*, force: bool = False) -> list[dict[str, str]]:
    """
    Return deduplicated member list (symbol + sector) for:
      S&P 500, Nasdaq 100, Dow 30, S&P 600 SmallCap.

    Uses the file cache at waldotrader_data/index_members_cache.json if it is younger
    than MEMBER_CACHE_DAYS; otherwise re-fetches from Wikipedia and updates the cache.
    Pass force=True to ignore cache age (e.g. after adding a new index).
    """
    cache_age_limit = MEMBER_CACHE_DAYS * 86400
    if not force and _MEMBER_CACHE.exists():
        age = time.time() - _MEMBER_CACHE.stat().st_mtime
        if age < cache_age_limit:
            log.info("Using cached index members (age %.1f days)", age / 86400)
            with _MEMBER_CACHE.open() as fh:
                cached = json.load(fh)
            return [m for m in cached if m["symbol"] not in _EXCLUDED_SYMBOLS]

    log.info("Fetching index member lists...")
    members: dict[str, str] = {}  # symbol → sector (dedup by symbol)

    fetchers = [
        (_fetch_sp500, "S&P 500"),
        (_fetch_nasdaq100, "Nasdaq 100"),
        (_fetch_dow30, "Dow 30"),
        (_fetch_sp600_smallcap, "S&P 600 SmallCap"),
        (_fetch_blackrock_universe, "Blackrock Universe"),
    ]
    for fetcher, name in fetchers:
        try:
            items = fetcher()
            log.info("  %s: %d symbols", name, len(items))
            for item in items:
                sym = item["symbol"]
                if sym in _EXCLUDED_SYMBOLS:
                    continue
                if sym not in members:
                    members[sym] = item["sector"]
        except Exception:
            log.exception("Failed to fetch %s members — skipping", name)

    result = [{"symbol": s, "sector": sec} for s, sec in members.items()]
    with _MEMBER_CACHE.open("w") as fh:
        json.dump(result, fh)
    log.info("Cached %d unique index members", len(result))
    return result


# ---------------------------------------------------------------------------
# Stability scoring
# ---------------------------------------------------------------------------

def _stability_score(df: pd.DataFrame) -> float | None:
    """
    Compute a stability score in [0, 1] for a single symbol's price DataFrame.
    Returns None if the symbol fails any disqualification criterion:
      - fewer than MIN_DAYS_OF_DATA rows with valid close prices
      - daily return standard deviation >= RETURN_STD_THRESHOLD (1.5%)
      - any single-day return <= MAX_SINGLE_DAY_DROP (-5%)
    """
    if df is None or df.empty:
        return None

    close_col = next((c for c in df.columns if c.lower() == "close"), None)
    if close_col is None:
        return None

    prices = df[close_col].dropna()
    if len(prices) < MIN_DAYS_OF_DATA:
        return None

    returns = prices.pct_change().dropna()
    std = float(returns.std())  # pyright: ignore[reportArgumentType]

    if std >= RETURN_STD_THRESHOLD:
        return None
    if float(returns.min()) <= MAX_SINGLE_DAY_DROP:  # pyright: ignore[reportArgumentType]
        return None

    # Score: lower std → higher score; normalised to [0, 1] within [0, threshold]
    score = 1.0 - (std / RETURN_STD_THRESHOLD)
    return round(score, 6)


# ---------------------------------------------------------------------------
# Review flag: held positions that no longer pass the filter
# ---------------------------------------------------------------------------

def _flag_review_positions(scored_set: set[str]) -> None:
    """
    Compare current Alpaca positions against the set of symbols that passed the
    stability filter.  Logs a WARNING for any held symbol not in the set.
    """
    config_path = _REPO / "config" / "alpaca.json"
    if not config_path.exists():
        log.debug("No Alpaca config found — skipping position review check")
        return
    try:
        sys.path.insert(0, str(_REPO))
        from alpaca_client import AlpacaPaperClient  # noqa: PLC0415
        client = AlpacaPaperClient()
        if client.client is None:
            log.debug("Alpaca client unavailable — skipping position review check")
            return
        ok, positions = client.try_get_positions()
        if not ok:
            log.warning("Could not fetch Alpaca positions for review check")
            return
        for p in positions:
            sym = p["symbol"]
            if sym not in scored_set:
                log.warning(
                    "REVIEW — held position %s no longer passes stability filter "
                    "(may exit next weekly run)",
                    sym,
                )
    except Exception:
        log.exception("Position review check failed (non-fatal)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_screener(*, force_members: bool = False, no_cap: bool = False) -> None:
    """Run the full weekly screening pass and write stable_candidates.json."""
    members = load_or_refresh_members(force=force_members)
    log.info("Screening %d candidates for stability...", len(members))

    sys.path.insert(0, str(_REPO))
    from prepare import download_data  # noqa: PLC0415

    scored: list[dict[str, Any]] = []
    BATCH = 50

    for i in range(0, len(members), BATCH):
        batch = members[i : i + BATCH]
        symbols = [m["symbol"] for m in batch]
        sector_map = {m["symbol"]: m["sector"] for m in batch}

        try:
            data = download_data(symbols, period=PRICE_PERIOD)
        except Exception:
            log.exception("download_data failed for batch starting at index %d — skipping", i)
            continue

        for sym in symbols:
            df = data.get(sym)
            if df is None or df.empty:
                continue
            score = _stability_score(df)
            if score is not None:
                scored.append({
                    "symbol": sym,
                    "score": score,
                    "sector": sector_map.get(sym, "Unknown"),
                })

    # Sort by score descending; apply sector concentration cap
    scored.sort(key=lambda x: x["score"], reverse=True)
    sector_counts: dict[str, int] = {}
    selected: list[dict[str, Any]] = []
    for entry in scored:
        sec = entry["sector"]
        if sector_counts.get(sec, 0) >= MAX_PER_SECTOR:
            continue
        sector_counts[sec] = sector_counts.get(sec, 0) + 1
        selected.append(entry)
        if len(selected) >= MAX_CANDIDATES:
            break

    log.info(
        "Selected %d stable candidates (from %d that passed filter, %d total screened)",
        len(selected),
        len(scored),
        len(members),
    )
    for entry in selected:
        log.info("  %s  score=%.4f  sector=%s", entry["symbol"], entry["score"], entry["sector"])

    _flag_review_positions(scored_set={e["symbol"] for e in scored})

    generated_at = datetime.now(tz=timezone.utc).isoformat()

    # Archive both views unconditionally so a --no-cap run never loses the
    # capped list, and a normal run never loses the full pre-cap list.
    with _archive_path(_CANDIDATES_FULL_OUT).open("w") as fh:
        json.dump({"generated_at": generated_at, "stocks": scored}, fh, indent=2)
    log.info("Wrote %s (%d, uncapped)", _archive_path(_CANDIDATES_FULL_OUT), len(scored))

    with _archive_path(_CANDIDATES_CAPPED_OUT).open("w") as fh:
        json.dump({"generated_at": generated_at, "stocks": selected}, fh, indent=2)
    log.info("Wrote %s (%d, capped)", _archive_path(_CANDIDATES_CAPPED_OUT), len(selected))

    # Live file — the one load_screened_tickers()/research_loop.py actually reads.
    live = scored if no_cap else selected
    payload = {"generated_at": generated_at, "stocks": live}
    with _CANDIDATES_OUT.open("w") as fh:
        json.dump(payload, fh, indent=2)
    log.info("Wrote %s (%d, %s) — this is the live file", _CANDIDATES_OUT, len(live), "uncapped" if no_cap else "capped")

    try:
        from logging_utils import emit_event
        emit_event(
            "UNIVERSE_SIZE",
            job="screener",
            severity="INFO",
            message=f"stable candidates={len(selected)} of {len(members)} screened (live={len(live)}, no_cap={no_cap})",
            metrics={
                "selected": len(selected),
                "passed_filter": len(scored),
                "total_screened": len(members),
                "live_count": len(live),
                "no_cap": no_cap,
            },
        )
    except Exception:
        pass


if __name__ == "__main__":
    import argparse

    from logging_utils import job_context

    parser = argparse.ArgumentParser(description="WaldoTrader weekly stability screener")
    parser.add_argument(
        "--force-members",
        action="store_true",
        help="Ignore index_members_cache age and re-fetch Wikipedia lists (e.g. after adding S&P 600)",
    )
    parser.add_argument(
        "--no-cap",
        action="store_true",
        help=(
            "Skip MAX_CANDIDATES/MAX_PER_SECTOR pruning — the live stable_candidates.json "
            "gets every symbol that passed the stability filter, not just the top "
            f"{MAX_CANDIDATES}. The capped list is still archived separately "
            "(stable_candidates_capped.json), and the full list is always archived too "
            "(stable_candidates_full.json) regardless of this flag."
        ),
    )
    args = parser.parse_args()
    with job_context("screener"):
        run_screener(force_members=args.force_members, no_cap=args.no_cap)
