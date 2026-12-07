#!/usr/bin/env python3
"""
WaldoTrader trend finder — daily momentum (directional price movement) scanner.

Scores each index member using a three-signal composite (20-day return, 5-day
return, volume ratio), applies a trend-consistency filter (price closes higher
on ≥ 3 of the last 5 trading days), excludes already-held positions, and writes
the top 3 candidates to waldotrader_data/trend_candidates.json.

Intended to be run daily (5 min after the close executor):
  55 16 * * 1-5  cd $WALDO_TRADER_DIR && \\
                 venv/bin/python trend_finder.py >> logs/trend_$(date +%%Y%%m%%d).log 2>&1
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from typing import Any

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
_MEMBER_CACHE = _DATA_DIR / "index_members_cache.json"
_TREND_OUT = _DATA_DIR / "trend_candidates.json"
_TREND_FULL_OUT = _DATA_DIR / "trend_candidates_full.json"
_TREND_CAPPED_OUT = _DATA_DIR / "trend_candidates_capped.json"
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


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MEMBER_CACHE_MAX_AGE_SECONDS = 86_400  # 24h — refresh via screener if older
PRICE_PERIOD = "60d"
TOP_N = 15  # growth shortlist for open ranking + multi-buy (was 3)
MIN_UPDAYS = 3   # price must close higher on at least this many of the last 5 days

# Scoring weights
W_20D = 0.4
W_5D  = 0.4
W_VOL = 0.2


# ---------------------------------------------------------------------------
# Index member list
# ---------------------------------------------------------------------------

def load_members() -> list[dict[str, str]]:
    """
    Return index member list (symbol + sector).  Uses the file cache written by
    screener.py if it is younger than 24h; otherwise triggers a fresh fetch via
    screener.load_or_refresh_members().
    """
    if _MEMBER_CACHE.exists():
        age = time.time() - _MEMBER_CACHE.stat().st_mtime
        if age < MEMBER_CACHE_MAX_AGE_SECONDS:
            log.info("Using cached index members (age %.1f h)", age / 3600)
            with _MEMBER_CACHE.open() as fh:
                members = json.load(fh)
            # Same delisted-symbol set as screener.load_or_refresh_members.
            # A fresh index_members_cache.json still names GTLS until the next
            # screener refresh; this read is the list the trend job downloads.
            from screener import _EXCLUDED_SYMBOLS  # noqa: PLC0415
            return [m for m in members if m["symbol"] not in _EXCLUDED_SYMBOLS]
        log.info("Member cache is %.1f h old — refreshing via screener", age / 3600)
    else:
        log.info("No member cache — fetching via screener")

    sys.path.insert(0, str(_REPO))
    from screener import load_or_refresh_members  # noqa: PLC0415
    return load_or_refresh_members()


# ---------------------------------------------------------------------------
# Trend scoring
# ---------------------------------------------------------------------------

def _compute_score(df: pd.DataFrame | None) -> dict[str, Any] | None:
    """
    Compute a trend score dict for one symbol's price DataFrame, or return None
    if the symbol fails the consistency filter or has insufficient data.

    Signals:
      a) 20-day price return  (weight 0.4)
      b)  5-day price return  (weight 0.4)
      c) Volume ratio: today's volume vs 20-day average volume  (weight 0.2)

    Score = (20d_return × 0.4) + (5d_return × 0.4) + (volume_ratio × 0.2)

    Trend-consistency gate: price must close higher on ≥ MIN_UPDAYS of the last
    5 trading days; removes choppy stocks with a single outsized spike.
    """
    if df is None or df.empty:
        return None

    close_col = next((c for c in df.columns if c.lower() == "close"), None)
    vol_col   = next((c for c in df.columns if c.lower() == "volume"), None)
    if close_col is None:
        return None

    prices = df[close_col].dropna()
    # Need ≥ 21 rows for 20-day return (base price at index -21 + 20 subsequent days)
    if len(prices) < 21:
        return None

    ret_20d = float((prices.iloc[-1] / prices.iloc[-21]) - 1.0)
    ret_5d  = float((prices.iloc[-1] / prices.iloc[-6]) - 1.0) if len(prices) >= 6 else 0.0

    # Trend consistency: last 5 daily returns
    last6 = prices.iloc[-6:]   # 6 points → 5 returns
    daily = last6.pct_change().dropna()
    up_days = int((daily > 0).sum())
    if up_days < MIN_UPDAYS:
        return None  # choppy or downtrend — skip

    vol_ratio = 0.0
    if vol_col is not None:
        volumes = df[vol_col].dropna()
        if len(volumes) >= 21:
            avg_20d_vol = float(volumes.iloc[-21:-1].mean())
            today_vol   = float(volumes.iloc[-1])
            if avg_20d_vol > 0:
                vol_ratio = today_vol / avg_20d_vol

    score = (ret_20d * W_20D) + (ret_5d * W_5D) + (vol_ratio * W_VOL)
    return {
        "20d_return":   round(ret_20d, 6),
        "5d_return":    round(ret_5d, 6),
        "volume_ratio": round(vol_ratio, 4),
        "score":        round(score, 6),
    }


# ---------------------------------------------------------------------------
# Portfolio exclusion
# ---------------------------------------------------------------------------

def _current_portfolio_symbols() -> set[str]:
    """
    Return the set of symbols currently held in the Alpaca paper account.
    Returns an empty set if the Alpaca client is unavailable (non-fatal).
    """
    try:
        sys.path.insert(0, str(_REPO))
        from alpaca_client import AlpacaPaperClient  # noqa: PLC0415
        client = AlpacaPaperClient()
        if client.client is None:
            log.debug("Alpaca client unavailable — portfolio exclusions not applied")
            return set()
        ok, positions = client.try_get_positions()
        if not ok:
            log.warning("Could not fetch Alpaca positions — portfolio exclusions not applied")
            return set()
        return {p["symbol"] for p in positions}
    except Exception:
        log.exception("Failed to fetch portfolio positions (non-fatal — no exclusions applied)")
        return set()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_trend_finder(*, no_cap: bool = False) -> None:
    """Run the daily trend scan and write trend_candidates.json."""
    members = load_members()
    log.info("Scanning %d candidates for trend signals...", len(members))

    portfolio = _current_portfolio_symbols()
    if portfolio:
        log.info("Excluding %d already-held symbols: %s", len(portfolio), sorted(portfolio))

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
            log.exception("download_data failed for batch %d — skipping", i // BATCH)
            continue

        for sym in symbols:
            if sym in portfolio:
                continue
            result = _compute_score(data.get(sym))
            if result is not None:
                scored.append({
                    "symbol": sym,
                    "sector": sector_map.get(sym, "Unknown"),
                    **result,
                })

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[:TOP_N]

    log.info("Top %d trend candidates:", len(top))
    for entry in top:
        log.info(
            "  %s  score=%.4f  20d=%.2f%%  5d=%.2f%%  vol_ratio=%.2f",
            entry["symbol"],
            entry["score"],
            entry["20d_return"] * 100,
            entry["5d_return"] * 100,
            entry["volume_ratio"],
        )

    generated_at = datetime.now(tz=timezone.utc).isoformat()

    # Archive both views unconditionally so a --no-cap run never loses the
    # capped list, and a normal run never loses the full pre-cap list.
    with _archive_path(_TREND_FULL_OUT).open("w") as fh:
        json.dump({"generated_at": generated_at, "candidates": scored}, fh, indent=2)
    log.info("Wrote %s (%d, uncapped)", _archive_path(_TREND_FULL_OUT), len(scored))

    with _archive_path(_TREND_CAPPED_OUT).open("w") as fh:
        json.dump({"generated_at": generated_at, "candidates": top}, fh, indent=2)
    log.info("Wrote %s (%d, capped)", _archive_path(_TREND_CAPPED_OUT), len(top))

    # Live file — the one load_screened_tickers()/research_loop.py actually reads.
    live = scored if no_cap else top
    payload = {"generated_at": generated_at, "candidates": live}
    with _TREND_OUT.open("w") as fh:
        json.dump(payload, fh, indent=2)
    log.info("Wrote %s (%d, %s) — this is the live file", _TREND_OUT, len(live), "uncapped" if no_cap else "capped")

    try:
        from logging_utils import emit_event
        emit_event(
            "UNIVERSE_SIZE",
            job="trend_finder",
            severity="INFO",
            message=f"trend candidates top={len(top)} of {len(scored)} scored (live={len(live)}, no_cap={no_cap})",
            metrics={"top_n": len(top), "scored": len(scored), "live_count": len(live), "no_cap": no_cap},
        )
    except Exception:
        pass


if __name__ == "__main__":
    import argparse

    from logging_utils import job_context

    parser = argparse.ArgumentParser(description="WaldoTrader daily trend finder")
    parser.add_argument(
        "--no-cap",
        action="store_true",
        help=(
            "Skip TOP_N pruning — the live trend_candidates.json gets every symbol "
            f"that passed the MIN_UPDAYS consistency gate, not just the top {TOP_N}. "
            "The capped list is still archived separately (trend_candidates_capped.json), "
            "and the full list is always archived too (trend_candidates_full.json) "
            "regardless of this flag."
        ),
    )
    args = parser.parse_args()
    with job_context("trend_finder"):
        run_trend_finder(no_cap=args.no_cap)
