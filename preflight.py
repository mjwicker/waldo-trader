#!/usr/bin/env python3
"""
WaldoTrader Preflight — Auto-Arm Gate Checker

All 6 gates must pass before the live scheduled cycle is permitted to run.
Call `run_gates()` programmatically, or run this script directly.

Exit codes (when run as __main__):
    0  — all gates pass
    2  — one or more gates failed (descriptive message written to stderr)
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Paths (relative to this file's directory so it works from any cwd)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent
_RESULTS_DIR = _REPO / "results"
_CONFIG_PATH = _REPO / "config" / "alpaca.json"
_WIKI_LOG = _REPO.parent / "Wiki" / "log.md"

_ET = ZoneInfo("America/New_York")
_MARKET_OPEN = (9, 30)   # hour, minute  ET
_MARKET_CLOSE = (15, 55)  # hour, minute  ET

# Minimum prior runs before gates 1+2 can evaluate (not hard-coded minimum count
# for the gates themselves — that's handled inside each gate function).
_MIN_RUNS_FOR_GATES = 3

# Gate 1 threshold
_MIN_SHARPE = 0.5

# Gate 4 alert window in days
_ALERT_WINDOW_DAYS = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json_results() -> list[dict[str, object]]:
    """Return all backtest JSON result dicts from results/, sorted by timestamp."""
    results: list[dict[str, object]] = []
    if not _RESULTS_DIR.exists():
        return results
    for path in _RESULTS_DIR.glob("*.json"):
        try:
            with path.open() as fh:
                data: dict[str, object] = json.load(fh)
            # Normalize Infinity values that appear as JSON-invalid literals
            # json.load raises an error for bare Infinity, so catch parse issues
            results.append(data)
        except (json.JSONDecodeError, ValueError):
            # Skip malformed files
            continue
    # Sort by timestamp field; fall back to file mtime
    def _ts(d: dict[str, object]) -> str:
        return str(d.get("timestamp", ""))
    results.sort(key=_ts)
    return results


def _load_results_robust() -> list[dict[str, object]]:
    """Load results, handling files that contain bare `Infinity` (Python-written JSON)."""
    results: list[dict[str, object]] = []
    if not _RESULTS_DIR.exists():
        return results
    for path in _RESULTS_DIR.glob("*.json"):
        try:
            raw = path.read_text()
            # Replace bare Infinity with null so json.loads doesn't choke
            raw_clean = re.sub(r'\bInfinity\b', 'null', raw)
            data: dict[str, object] = json.loads(raw_clean)
            results.append(data)
        except Exception:
            continue
    results.sort(key=lambda d: str(d.get("timestamp", "")))
    return results


# ---------------------------------------------------------------------------
# Individual Gate Functions
# Each returns (passed: bool, reason: str).
# reason is empty string when passed=True.
# ---------------------------------------------------------------------------

def gate1_backtest_quality(results: list[dict[str, object]]) -> tuple[bool, str]:
    """Gate 1 — Last 5 sweeps' best Sharpe > 0.5."""
    if len(results) < _MIN_RUNS_FOR_GATES:
        return (
            False,
            f"Gate 1 FAIL: only {len(results)} prior run(s) in results/ "
            f"(need at least {_MIN_RUNS_FOR_GATES} to evaluate)",
        )
    last5 = results[-5:]
    sharpe_values: list[float] = []
    for r in last5:
        raw = r.get("sharpe")
        if raw is None:
            continue
        try:
            s = float(str(raw))  # type: ignore[arg-type]
        except (ValueError, TypeError):
            continue
        if not math.isnan(s):
            sharpe_values.append(s)
    if not sharpe_values:
        return (False, "Gate 1 FAIL: no valid Sharpe values in last 5 runs")
    best_sharpe = max(sharpe_values)
    if best_sharpe > _MIN_SHARPE:
        return (True, "")
    return (
        False,
        f"Gate 1 FAIL: best Sharpe in last 5 runs = {best_sharpe:.3f} (need > {_MIN_SHARPE})",
    )


def gate2_trade_count_stability(results: list[dict[str, object]]) -> tuple[bool, str]:
    """Gate 2 — Last sweep trade count within 3σ of rolling 10-run mean."""
    if len(results) < _MIN_RUNS_FOR_GATES:
        return (
            False,
            f"Gate 2 FAIL: only {len(results)} prior run(s) in results/ "
            f"(need at least {_MIN_RUNS_FOR_GATES} to evaluate)",
        )
    last10 = results[-10:]
    trade_counts = [int(str(r.get("num_trades", 0))) for r in last10]

    if len(trade_counts) < 2:
        return (False, "Gate 2 FAIL: fewer than 2 runs with trade count data")

    mean = statistics.mean(trade_counts)
    try:
        stdev = statistics.stdev(trade_counts)
    except statistics.StatisticsError:
        stdev = 0.0

    latest_count = trade_counts[-1]
    threshold = 3 * stdev if stdev > 0 else 0.0

    if abs(latest_count - mean) <= threshold or stdev == 0:
        return (True, "")
    return (
        False,
        f"Gate 2 FAIL: last run trade count {latest_count} is "
        f"{abs(latest_count - mean):.1f} away from rolling mean {mean:.1f} "
        f"(3σ = {threshold:.1f})",
    )


def gate3_alpaca_active() -> tuple[bool, str]:
    """Gate 3 — Alpaca account status == ACTIVE (live API check)."""
    # Import here to avoid hard dependency at module import time
    try:
        from alpaca.trading.client import TradingClient  # type: ignore[import]
    except ImportError:
        return (False, "Gate 3 FAIL: alpaca-py not installed (cannot check account status)")

    if not _CONFIG_PATH.exists():
        return (False, f"Gate 3 FAIL: config not found at {_CONFIG_PATH}")

    try:
        with _CONFIG_PATH.open() as fh:
            config = json.load(fh)
    except Exception as exc:
        return (False, f"Gate 3 FAIL: could not read alpaca.json — {exc}")

    paper = config.get("paper", {})
    api_key = paper.get("api_key", "")
    api_secret = paper.get("api_secret", "")

    placeholder = "PASTE_YOUR_SECRET_KEY_HERE"
    if not api_key or api_key == placeholder or not api_secret or api_secret == placeholder:
        return (False, "Gate 3 FAIL: Alpaca credentials not configured in config/alpaca.json")

    try:
        client = TradingClient(api_key=api_key, secret_key=api_secret, paper=True)
        account = client.get_account()
        # Use getattr to satisfy basedpyright — SDK returns TradeAccount | RawData union
        status = str(getattr(account, "status", "UNKNOWN"))
        # SDK returns AccountStatus enum; str() gives "AccountStatus.ACTIVE" — strip prefix
        if "." in status:
            status = status.split(".")[-1]
        if status == "ACTIVE":
            return (True, "")
        return (False, f"Gate 3 FAIL: Alpaca account status = {status!r} (need ACTIVE)")
    except Exception as exc:
        return (False, f"Gate 3 FAIL: Alpaca API error — {exc}")


def gate4_no_recent_alerts() -> tuple[bool, str]:
    """Gate 4 — Zero [ALERT] lines in Wiki/log.md for last 3 days of trader entries."""
    if not _WIKI_LOG.exists():
        # No log file means no alerts — pass
        return (True, "")

    now = datetime.now(tz=timezone.utc)
    cutoff_date = now.date()

    # Collect dates of log sections that are trader-related and within last N days
    text = _WIKI_LOG.read_text()
    lines = text.splitlines()

    # Pattern: ## [YYYY-MM-DD] ... waldo-trader ...
    header_pattern = re.compile(
        r"^##\s+\[(\d{4}-\d{2}-\d{2})\].*waldo.?trader", re.IGNORECASE
    )

    # We want to check entries dated within the last _ALERT_WINDOW_DAYS days
    from datetime import timedelta
    window_start = cutoff_date - timedelta(days=_ALERT_WINDOW_DAYS)

    # Scan through lines, track current section date and look for [ALERT] tags
    current_section_in_window = False
    alert_lines: list[str] = []

    for line in lines:
        m = header_pattern.match(line)
        if m:
            try:
                entry_date = datetime.strptime(m.group(1), "%Y-%m-%d").date()
                current_section_in_window = entry_date >= window_start
            except ValueError:
                current_section_in_window = False
        elif current_section_in_window and "[ALERT]" in line:
            alert_lines.append(line.strip())

    if not alert_lines:
        return (True, "")
    preview = "; ".join(alert_lines[:3])
    return (
        False,
        f"Gate 4 FAIL: {len(alert_lines)} [ALERT] line(s) in last {_ALERT_WINDOW_DAYS} days "
        f"of trader log — {preview}",
    )


def gate5_market_hours() -> tuple[bool, str]:
    """Gate 5 — Wall-clock between 09:30 and 15:55 ET."""
    now_et = datetime.now(tz=_ET)
    open_h, open_m = _MARKET_OPEN
    close_h, close_m = _MARKET_CLOSE

    open_minutes = open_h * 60 + open_m
    close_minutes = close_h * 60 + close_m
    now_minutes = now_et.hour * 60 + now_et.minute

    if open_minutes <= now_minutes <= close_minutes:
        return (True, "")
    return (
        False,
        f"Gate 5 FAIL: current ET time {now_et.strftime('%H:%M')} is outside market hours "
        f"({open_h:02d}:{open_m:02d}–{close_h:02d}:{close_m:02d} ET)",
    )


def gate6_paper_mode_confirmed() -> tuple[bool, str]:
    """Gate 6 — base_url in config/alpaca.json contains 'paper-api.alpaca.markets'."""
    if not _CONFIG_PATH.exists():
        return (False, f"Gate 6 FAIL: config not found at {_CONFIG_PATH}")

    try:
        with _CONFIG_PATH.open() as fh:
            config = json.load(fh)
    except Exception as exc:
        return (False, f"Gate 6 FAIL: could not read alpaca.json — {exc}")

    base_url = config.get("paper", {}).get("base_url", "")
    if "paper-api.alpaca.markets" in base_url:
        return (True, "")
    return (
        False,
        f"Gate 6 FAIL: base_url {base_url!r} does not contain 'paper-api.alpaca.markets' — "
        "refusing to arm against non-paper endpoint",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_gates(
    *,
    skip_market_hours: bool = False,
    skip_alpaca: bool = False,
) -> tuple[bool, str]:
    """
    Run all 6 auto-arm gates.

    Parameters
    ----------
    skip_market_hours:
        If True, gate 5 is skipped (useful for testing outside market hours).
    skip_alpaca:
        If True, gate 3 is skipped (useful for offline unit tests).

    Returns
    -------
    (passed, reason)
        passed=True means all enabled gates passed.
        reason is an empty string on success, or a newline-joined list of
        failure messages on failure.
    """
    results = _load_results_robust()

    gates: list[tuple[str, tuple[bool, str]]] = [
        ("gate1", gate1_backtest_quality(results)),
        ("gate2", gate2_trade_count_stability(results)),
    ]

    if not skip_alpaca:
        gates.append(("gate3", gate3_alpaca_active()))
    else:
        gates.append(("gate3", (True, "")))  # skipped → treat as passing

    gates.append(("gate4", gate4_no_recent_alerts()))

    if not skip_market_hours:
        gates.append(("gate5", gate5_market_hours()))
    else:
        gates.append(("gate5", (True, "")))  # skipped → treat as passing

    gates.append(("gate6", gate6_paper_mode_confirmed()))

    failures = [reason for _name, (passed, reason) in gates if not passed]

    if failures:
        return (False, "\n".join(failures))
    return (True, "")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="WaldoTrader pre-flight gate checker")
    parser.add_argument(
        "--skip-market-hours",
        action="store_true",
        help="Skip gate 5 (market hours) — for testing outside trading hours",
    )
    parser.add_argument(
        "--skip-alpaca",
        action="store_true",
        help="Skip gate 3 (Alpaca account check) — for offline testing",
    )
    args = parser.parse_args()

    passed, reason = run_gates(
        skip_market_hours=args.skip_market_hours,
        skip_alpaca=args.skip_alpaca,
    )

    if passed:
        print("PREFLIGHT OK — all gates passed. Auto-arm permitted.")
        sys.exit(0)
    else:
        print("PREFLIGHT FAILED — auto-arm blocked.", file=sys.stderr)
        for line in reason.splitlines():
            print(f"  {line}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
