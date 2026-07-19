#!/usr/bin/env python3
"""
WaldoTrader Preflight — Auto-Arm Gate Checker

All 6 gates must pass before the live scheduled cycle is fully armed.
Call `run_gates()` programmatically, or run this script directly.

Exit codes (when run as __main__):
    0  — all gates pass (full arm: buys + exits)
    2  — one or more gates failed (see PreflightResult for soft vs hard)

## Gate 4 split arming (soft vs hard)

Gate 4 alone no longer forces an all-or-nothing abort of `live_executor`.
`run_gates()` returns a `PreflightResult` with:

  - ``new_buys_blocked`` — True when soft Gate-4 alerts (or any hard fail) are active
  - ``exits_allowed``    — False only on hard conditions (executor should full-abort)

### Hard vs soft event-code table (Gate 4)

| Condition / event_code     | Class | Arming effect                                      |
|----------------------------|-------|----------------------------------------------------|
| ``BROKER_AUTH_FAIL``       | HARD  | full abort — ``exits_allowed=False``               |
| ``JOB_FAIL`` (non-echo)    | SOFT  | new buys blocked; risk exits still allowed         |
| ``SOFT_HIGH_CRASH_RATE``   | SOFT  | new buys blocked; exits allowed                    |
| ERROR / CRITICAL severity  | SOFT* | new buys blocked; exits allowed (*unless HARD code)|
| ``status=ALERT`` (non-research) | SOFT | new buys blocked; exits allowed               |
| activity.md ``[ALERT]`` / header ``status: ALERT`` | SOFT | new buys blocked; exits allowed |
| research_loop SWEEP ALERT / backtest|sweep headers | ignored | (not an alert) |

**Choice for HARD codes:** full-abort (not exits-only). Auth failure means order
placement for sells is also untrustworthy — continuing the executor would only
emit failed broker calls. Soft path is the opposite: keep evaluating regime /
signals / prune so open risk can still exit.

**Gates 1–3, 5, 6:** non-Gate-4 failures remain hard (full abort). Gate 6
(paper-only) is never weakened — a non-paper ``base_url`` always hard-fails.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Paths (relative to this file's directory so it works from any cwd)
# ---------------------------------------------------------------------------
_REPO = Path(__file__).resolve().parent
_RESULTS_DIR = _REPO / "results"
_CONFIG_PATH = _REPO / "config" / "alpaca.json"
# Operational alerts: activity.md (human) + events.jsonl (machine spine)
_WIKI_LOG = _REPO / "logs" / "activity.md"
_EVENTS_LOG = _REPO / "logs" / "events.jsonl"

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

# Event codes that always count as Gate-4 alerts even without ERROR severity.
# (Arming class is separate — see _GATE4_HARD_CODES.)
_GATE4_ALERT_CODES = frozenset({
    "BROKER_AUTH_FAIL",
    "JOB_FAIL",
    "PREFLIGHT_FAIL",
    "SOFT_HIGH_CRASH_RATE",
})

# HARD arming codes: full-abort the executor (exits_allowed=False).
# Soft path blocks new buys only. See module docstring table.
_GATE4_HARD_CODES = frozenset({
    "BROKER_AUTH_FAIL",
})


@dataclass(frozen=True)
class PreflightResult:
    """Aggregate preflight outcome with split arming flags.

    ``passed`` is True only when every enabled gate is fully clear (no soft,
    no hard issues). Soft Gate-4 alerts alone yield ``passed=False`` with
    ``exits_allowed=True`` and ``new_buys_blocked=True``.
    """

    passed: bool
    reason: str
    new_buys_blocked: bool = False
    exits_allowed: bool = True
    hard_reasons: tuple[str, ...] = field(default_factory=tuple)
    soft_reasons: tuple[str, ...] = field(default_factory=tuple)

    def __iter__(self):
        """Unpack as ``(passed, reason)`` for older call sites."""
        yield self.passed
        yield self.reason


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


def _classify_gate4_hit(code: str) -> str:
    """Return ``\"hard\"`` or ``\"soft\"`` for a Gate-4 alert event_code."""
    if code in _GATE4_HARD_CODES:
        return "hard"
    return "soft"


def gate4_collect_alerts() -> tuple[list[str], list[str]]:
    """Scan events.jsonl + activity.md; return (soft_hits, hard_hits).

    Soft hits arm ``new_buys_blocked`` only. Hard hits force full preflight abort
    (``exits_allowed=False``). See module docstring for the code table.
    """
    from datetime import timedelta

    now = datetime.now(tz=timezone.utc)
    window_start = (now - timedelta(days=_ALERT_WINDOW_DAYS)).date()
    soft_hits: list[str] = []
    hard_hits: list[str] = []

    # --- 1. Structured events spine ---
    if _EVENTS_LOG.exists():
        try:
            with open(_EVENTS_LOG, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    ts = rec.get("ts")
                    if not ts:
                        continue
                    try:
                        parsed = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        if parsed.date() < window_start:
                            continue
                    except ValueError:
                        continue

                    sev = str(rec.get("severity", "")).upper()
                    code = str(rec.get("event_code", ""))
                    job = str(rec.get("job", ""))
                    metrics = rec.get("metrics") or {}
                    status = str(metrics.get("status", "")).upper() if isinstance(metrics, dict) else ""

                    # Do not latch on preflight's own outcome events (self-reference).
                    if code in ("PREFLIGHT_OK", "PREFLIGHT_FAIL") or job == "preflight":
                        continue
                    # Test/smoke jobs must not arm-block live trading
                    if job.startswith("smoke") or job.startswith("test"):
                        continue
                    # Do not latch on the executor's own "preflight failed" abort echo.
                    # live_executor.py sets ctx.metrics["error"] = "preflight failed" and
                    # returns without raising when a prior hard preflight run failed;
                    # job_context() then emits a JOB_FAIL (job="executor", severity=ERROR)
                    # for that abort. Counting that JOB_FAIL here re-arms Gate 4 on its
                    # own past failure — a self-reinforcing latch (2026-07-17).
                    if code == "JOB_FAIL" and "preflight failed" in str(
                        rec.get("message", "")
                    ).lower():
                        continue
                    # Research sweep ALERTs are an advisory signal for the research
                    # pipeline (strategy quality, promotion decisions), not a live-trading
                    # risk condition — do not arm-block risk exits solely because research
                    # wrote a SWEEP ALERT (2026-07-17).
                    if job == "research_loop" and (
                        status == "ALERT" or code == "SWEEP_SUMMARY"
                    ):
                        continue

                    is_alert = (
                        sev in ("ERROR", "CRITICAL")
                        or code in _GATE4_ALERT_CODES
                        or (code == "SWEEP_SUMMARY" and status == "ALERT")
                        or status == "ALERT"
                    )
                    if is_alert:
                        msg = rec.get("message") or code
                        hit = f"event:{code}:{msg}"[:120]
                        if _classify_gate4_hit(code) == "hard":
                            hard_hits.append(hit)
                        else:
                            soft_hits.append(hit)
        except OSError:
            pass

    # --- 2. Human activity log (fallback / dual channel) — always SOFT ---
    if _WIKI_LOG.exists():
        try:
            text = _WIKI_LOG.read_text(encoding="utf-8")
        except OSError:
            text = ""
        lines = text.splitlines()
        header_pattern = re.compile(
            r"^##\s+\[(\d{4}-\d{2}-\d{2})\].*waldo.?trader", re.IGNORECASE
        )
        current_section_in_window = False
        for line in lines:
            m = header_pattern.match(line)
            if m:
                try:
                    entry_date = datetime.strptime(m.group(1), "%Y-%m-%d").date()
                    current_section_in_window = entry_date >= window_start
                except ValueError:
                    current_section_in_window = False
                # Research backtest sweep summaries (research_loop.py::_log_to_wiki(),
                # header format "waldo-trader | backtest | sweep — ...") are the
                # activity.md equivalent of the events.jsonl SWEEP_SUMMARY/research_loop
                # exclusion above — an advisory research-pipeline signal, not a
                # live-trading risk condition. Do not arm-block Gate 4 on these
                # (2026-07-17; same fix as the events.jsonl branch, item (b)).
                if "| backtest | sweep" in line.lower():
                    continue
                # Header itself may carry status: ALERT (sweep one-liners)
                if current_section_in_window and re.search(
                    r"status:\s*ALERT", line, re.IGNORECASE
                ):
                    soft_hits.append(line.strip()[:120])
            elif current_section_in_window and "[ALERT]" in line:
                soft_hits.append(line.strip()[:120])

    return soft_hits, hard_hits


def gate4_no_recent_alerts() -> tuple[bool, str]:
    """Gate 4 — No recent ops alerts in events.jsonl or activity.md (last N days).

    Returns (passed, reason) where passed=False if any soft OR hard alert is present.
    Prefer ``gate4_collect_alerts()`` + ``run_gates()`` for split arming flags.
    """
    soft_hits, hard_hits = gate4_collect_alerts()
    alert_hits = hard_hits + soft_hits
    if not alert_hits:
        return (True, "")
    preview = "; ".join(alert_hits[:3])
    n_hard = len(hard_hits)
    n_soft = len(soft_hits)
    class_note = f" (hard={n_hard}, soft={n_soft})"
    return (
        False,
        f"Gate 4 FAIL: {len(alert_hits)} alert(s) in last {_ALERT_WINDOW_DAYS} days "
        f"of trader ops log{class_note} — {preview}",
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
) -> PreflightResult:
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
    PreflightResult
        ``passed`` is True only when every enabled gate is fully clear.
        Soft Gate-4 alerts alone: ``passed=False``, ``exits_allowed=True``,
        ``new_buys_blocked=True`` so the executor can still run risk exits.
        Hard failures (Gate 4 hard codes, or gates 1–3/5/6): ``exits_allowed=False``.
        Unpacks as ``(passed, reason)`` for older call sites.
    """
    results = _load_results_robust()

    hard_reasons: list[str] = []
    soft_reasons: list[str] = []

    # Gates 1–3, 5, 6: non-Gate-4 failures remain hard (full abort).
    for name, (ok, reason) in (
        ("gate1", gate1_backtest_quality(results)),
        ("gate2", gate2_trade_count_stability(results)),
    ):
        if not ok:
            hard_reasons.append(reason)

    if not skip_alpaca:
        ok3, reason3 = gate3_alpaca_active()
        if not ok3:
            hard_reasons.append(reason3)

    # Gate 4 — split soft vs hard alert hits (single scan)
    soft_hits, hard_hits = gate4_collect_alerts()
    if soft_hits or hard_hits:
        alert_hits = hard_hits + soft_hits
        preview = "; ".join(alert_hits[:3])
        g4_reason = (
            f"Gate 4 FAIL: {len(alert_hits)} alert(s) in last {_ALERT_WINDOW_DAYS} days "
            f"of trader ops log (hard={len(hard_hits)}, soft={len(soft_hits)}) — {preview}"
        )
        if hard_hits:
            hard_reasons.append(g4_reason)
        if soft_hits and not hard_hits:
            soft_reasons.append(g4_reason)
        elif soft_hits and hard_hits:
            # Hard already carries the combined summary; note soft count only in metrics.
            pass

    if not skip_market_hours:
        ok5, reason5 = gate5_market_hours()
        if not ok5:
            hard_reasons.append(reason5)

    # Gate 6 paper-only — never weakened
    ok6, reason6 = gate6_paper_mode_confirmed()
    if not ok6:
        hard_reasons.append(reason6)

    all_failures = hard_reasons + soft_reasons
    exits_allowed = len(hard_reasons) == 0
    new_buys_blocked = bool(all_failures)  # any soft or hard issue blocks new buys
    passed = len(all_failures) == 0
    reason = "\n".join(all_failures)

    try:
        from logging_utils import emit_event
        if all_failures:
            emit_event(
                "PREFLIGHT_FAIL",
                job="preflight",
                severity="ERROR" if not exits_allowed else "WARN",
                message=reason[:500],
                metrics={
                    "gates_failed": len(all_failures),
                    "new_buys_blocked": new_buys_blocked,
                    "exits_allowed": exits_allowed,
                    "soft_only": exits_allowed and new_buys_blocked,
                    "n_hard": len(hard_reasons),
                    "n_soft": len(soft_reasons),
                },
            )
        else:
            emit_event(
                "PREFLIGHT_OK",
                job="preflight",
                severity="INFO",
                message="all gates passed",
            )
    except Exception:
        pass

    return PreflightResult(
        passed=passed,
        reason=reason,
        new_buys_blocked=new_buys_blocked,
        exits_allowed=exits_allowed,
        hard_reasons=tuple(hard_reasons),
        soft_reasons=tuple(soft_reasons),
    )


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

    result = run_gates(
        skip_market_hours=args.skip_market_hours,
        skip_alpaca=args.skip_alpaca,
    )

    if result.passed:
        print("PREFLIGHT OK — all gates passed. Auto-arm permitted.")
        sys.exit(0)
    elif result.exits_allowed:
        print(
            "PREFLIGHT SOFT FAIL — new buys blocked; risk exits still allowed.",
            file=sys.stderr,
        )
        for line in result.reason.splitlines():
            print(f"  {line}", file=sys.stderr)
        sys.exit(2)
    else:
        print("PREFLIGHT FAILED — auto-arm blocked (hard).", file=sys.stderr)
        for line in result.reason.splitlines():
            print(f"  {line}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
