#!/usr/bin/env python3
"""Resumable 5-year daily-bar backfill for the full screened universe.

Run once, by hand, before enabling WALDO_TRADER_UNIVERSE=full:

    nice -n 10 uv run python scripts/backfill_5y.py          # long; about 850 symbols
    uv run python scripts/backfill_5y.py --dry-run           # list work, no network
    uv run python scripts/backfill_5y.py --limit 25           # small trial batch

Policy is not reinvented here. Every fetch goes through prepare.download_data,
which owns the retry loop, the empty-frame guard and keep_stale (a non-empty
cache is never overwritten by an empty Yahoo response). This script adds only:
the symbol list (prepare.full_universe_symbols), skip-if-cached resumability,
a pause between symbols, progress logging and a coverage summary in logs/.

Never imported by the Sunday run; the research job itself never downloads.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import prepare  # noqa: E402
from logging_utils import WaldoTraderLogger, emit_event  # noqa: E402

PERIOD = "5y"
DEFAULT_PAUSE_SECONDS = 1.5

log = WaldoTraderLogger("backfill_5y")


def plan(symbols: list[str], cache_dir: Path, refresh: bool = False) -> tuple[list[str], list[str]]:
    """Split symbols into (to_fetch, already_cached). ``refresh`` refetches cached ones too."""
    cached = [s for s in symbols if prepare.has_usable_5y_cache(s, cache_dir)]
    if refresh:
        return list(symbols), cached
    cached_set = set(cached)
    return [s for s in symbols if s not in cached_set], cached


def run_backfill(
    symbols: list[str],
    *,
    cache_dir: Path,
    downloader: Callable[..., dict] | None = None,
    pause: float = DEFAULT_PAUSE_SECONDS,
    limit: int | None = None,
    refresh: bool = False,
    dry_run: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    """Fetch missing caches; return the coverage summary dict."""
    todo, cached_before = plan(symbols, cache_dir, refresh)
    if limit is not None:
        todo = todo[:limit]
    summary: dict = {
        "universe": len(symbols),
        "cached_before": len(cached_before),
        "planned": len(todo),
        "dry_run": dry_run,
        "fetched": 0,
        "failed": [],
    }
    if dry_run:
        for sym in todo:
            log.info(f"DRY-RUN would fetch {sym}")
        summary["cached_after"] = len(cached_before)
        summary["coverage"] = _frac(len(cached_before), len(symbols))
        return summary

    dl = downloader if downloader is not None else prepare.download_data
    for i, sym in enumerate(todo, 1):
        try:
            got = dl([sym], period=PERIOD)
        except Exception:
            log.error(f"{sym}: downloader raised", exc_info=True)
            got = {}
        # Usable means a cache file with rows exists afterwards (a keep_stale
        # symbol counts: its old file is still there).
        ok = sym in got or prepare.has_usable_5y_cache(sym, cache_dir)
        if ok:
            summary["fetched"] += 1
        else:
            summary["failed"].append(sym)
        log.info(f"[{i}/{len(todo)}] {sym} {'ok' if ok else 'FAILED'}")
        if i < len(todo):
            sleep(pause)

    after = sum(1 for s in symbols if prepare.has_usable_5y_cache(s, cache_dir))
    summary["cached_after"] = after
    summary["coverage"] = _frac(after, len(symbols))
    return summary


def _frac(n: int, d: int) -> float:
    return round(n / d, 4) if d else 0.0


def write_summary(summary: dict, logs_dir: Path) -> Path:
    logs_dir.mkdir(parents=True, exist_ok=True)
    out = logs_dir / f"backfill_5y_coverage_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="list what would be fetched; no network")
    ap.add_argument("--limit", type=int, default=None, help="fetch at most N symbols this run")
    ap.add_argument("--pause", type=float, default=DEFAULT_PAUSE_SECONDS, help="seconds between symbols")
    ap.add_argument("--refresh", action="store_true", help="refetch symbols that already have a cache")
    args = ap.parse_args(argv)

    cache_dir = REPO_ROOT / "data"
    prepare.DATA_CACHE_DIR = cache_dir
    prepare.DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    log.set_file(str(REPO_ROOT / "logs" / "backfill_5y.log"))
    symbols = prepare.full_universe_symbols(REPO_ROOT / "waldotrader_data")
    summary = run_backfill(
        symbols,
        cache_dir=cache_dir,
        pause=args.pause,
        limit=args.limit,
        refresh=args.refresh,
        dry_run=args.dry_run,
    )
    line = (
        f"backfill_5y universe={summary['universe']} cached_before={summary['cached_before']} "
        f"planned={summary['planned']} fetched={summary['fetched']} "
        f"failed={len(summary['failed'])} coverage={summary['coverage']:.1%}"
    )
    print(line)
    log.info(line)
    if not args.dry_run:
        out = write_summary(summary, REPO_ROOT / "logs")
        print(f"coverage summary: {out}")
        emit_event("BACKFILL_5Y_DONE", job="backfill_5y", message=line, metrics={
            "coverage": summary["coverage"], "failed": len(summary["failed"]),
        })
    return 0


if __name__ == "__main__":
    sys.exit(main())
