#!/usr/bin/env python3
"""WaldoTrader health doctor — soft-fail and heartbeat checker.

Conservative defaults (Phase 2):
  Executor heartbeat:  >36h WARN,  >3 calendar days FAIL
  Research heartbeat:  >10d WARN,  >16d FAIL
  Zero-signal streak:  5 WARN,  10 FAIL  (EXEC_ZERO_SIGNALS on recent events)
  Sweep crash rate:    last SWEEP_SUMMARY crash_count/runs >40% WARN, >70% FAIL
  Champion age:        mtime / last PROMOTE_OK >28d WARN, >60d FAIL
  Sync-conflict files: WARN
  Unfinished research: scheduled_research JOB_START with no JOB_END in 12h WARN
    (emitted under its own code, SOFT_JOB_UNFINISHED)
  ERROR/CRITICAL last 24h count: informational (elevates WARN if >=5)

Exit codes:
  0 — healthy
  1 — soft warn
  2 — hard fail

Usage:
  python scripts/health_check.py
  python scripts/health_check.py --json
  python -m scripts.health_check
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field, asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from logging_utils import (  # noqa: E402
    EVENTS_PATH,
    HEARTBEATS_DIR,
    emit_event,
    read_events,
)

# ---------------------------------------------------------------------------
# Conservative thresholds (locked Phase 2 decision)
# ---------------------------------------------------------------------------
EXECUTOR_WARN_HOURS = 36
EXECUTOR_FAIL_DAYS = 3
RESEARCH_WARN_DAYS = 10
RESEARCH_FAIL_DAYS = 16
ZERO_SIGNAL_WARN = 5
ZERO_SIGNAL_FAIL = 10
CRASH_RATE_WARN = 0.40
CRASH_RATE_FAIL = 0.70
CHAMPION_WARN_DAYS = 28
CHAMPION_FAIL_DAYS = 60
ERROR_COUNT_WARN_24H = 5
# scheduled_research JOB_START with no job-level JOB_END/JOB_FAIL for the same
# corr_id after this long: the run died without closing itself (SIGKILL, power
# loss) or is hung. SIGTERM writes JOB_END status=interrupted, so a stop alone
# does not trip this. A normal Sunday run takes about 12 minutes.
RESEARCH_UNFINISHED_HOURS = 12
# Open-position drawdown (broker-truth); WARN early, FAIL at strategy hard-stop default
POSITION_DRAWDOWN_WARN_PCT = 6.0
POSITION_DRAWDOWN_FAIL_PCT = 8.0

_JOB_HEARTBEAT_RULES = {
    "executor": ("hours", EXECUTOR_WARN_HOURS, "days", EXECUTOR_FAIL_DAYS),
    "scheduled_research": ("days", RESEARCH_WARN_DAYS, "days", RESEARCH_FAIL_DAYS),
    "research_loop": ("days", RESEARCH_WARN_DAYS, "days", RESEARCH_FAIL_DAYS),
    "screener": ("days", 10, "days", 21),
    "trend_finder": ("days", 3, "days", 7),
    "weekly_rotation": ("days", 10, "days", 21),
}


@dataclass
class Finding:
    level: str  # OK | WARN | FAIL
    code: str
    message: str
    metrics: Dict[str, Any] = field(default_factory=dict)


# Alarm-severity tiering (T-ALARM-1) — mirrors scripts/orchestrator_doctor.py's
# _alarm_class(), generalizing preflight.py's HARD/SOFT/ignored vocabulary
# (Gate 4's class is defined by required response, not by log level). Needed
# here for the same reason: the emit below hardcodes severity="WARN" so gate4
# doesn't latch on this script's own report, which would otherwise destroy
# the real level a FAIL finding computed.
def _alarm_class(level: str) -> str:
    if level == "FAIL":
        return "HARD"
    if level == "WARN":
        return "SOFT"
    return "ignored"


def _parse_ts(ts: str) -> Optional[datetime]:
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return None


def _age(ts: datetime, now: datetime) -> timedelta:
    return now - ts


def check_heartbeats(now: datetime, hb_dir: Path = HEARTBEATS_DIR) -> List[Finding]:
    findings: List[Finding] = []
    if not hb_dir.exists():
        findings.append(Finding(
            "WARN", "CRON_MISSED",
            "no heartbeats directory — jobs may never have run under Phase 1 wrappers",
        ))
        return findings

    for job, (wu, wv, fu, fv) in _JOB_HEARTBEAT_RULES.items():
        path = hb_dir / f"{job}.json"
        if not path.exists():
            # Only FAIL for core jobs if missing long-term; WARN if absent
            if job in ("executor", "scheduled_research"):
                findings.append(Finding(
                    "WARN", "CRON_MISSED",
                    f"no heartbeat file for {job}",
                    {"job": job},
                ))
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            findings.append(Finding("WARN", "CRON_MISSED", f"unreadable heartbeat {job}"))
            continue
        ts = _parse_ts(data.get("ts", ""))
        if not ts:
            findings.append(Finding("WARN", "CRON_MISSED", f"bad timestamp in heartbeat {job}"))
            continue
        age = _age(ts, now)
        warn_delta = timedelta(hours=wv) if wu == "hours" else timedelta(days=wv)
        fail_delta = timedelta(hours=fv) if fu == "hours" else timedelta(days=fv)
        # FAIL days for executor is calendar days
        if fu == "days" and job == "executor":
            fail_delta = timedelta(days=EXECUTOR_FAIL_DAYS)

        if age > fail_delta:
            findings.append(Finding(
                "FAIL", "CRON_MISSED",
                f"{job} heartbeat stale ({age})",
                {"job": job, "age_hours": age.total_seconds() / 3600, "ok": data.get("ok")},
            ))
        elif age > warn_delta:
            findings.append(Finding(
                "WARN", "CRON_MISSED",
                f"{job} heartbeat aging ({age})",
                {"job": job, "age_hours": age.total_seconds() / 3600, "ok": data.get("ok")},
            ))
        if data.get("ok") is False:
            findings.append(Finding(
                "WARN", "CRON_MISSED",
                f"{job} last run marked not ok",
                {"job": job, "detail": data.get("detail")},
            ))
    return findings


def check_zero_signal_streak(events: List[Dict[str, Any]]) -> List[Finding]:
    """Count trailing EXEC_ZERO_SIGNALS from most recent executor phase summaries."""
    streak = 0
    for rec in reversed(events):
        code = rec.get("event_code")
        if code == "EXEC_ZERO_SIGNALS":
            streak += 1
            continue
        if code == "EXEC_PHASE_SUMMARY":
            metrics = rec.get("metrics") or {}
            n_buy = metrics.get("n_buy", 0)
            n_sell = metrics.get("n_sell", 0)
            if n_buy == 0 and n_sell == 0:
                streak += 1
                continue
            break
        if code in ("JOB_START", "JOB_END") and rec.get("job") == "executor":
            continue
        if rec.get("job") == "executor" and code not in (
            "EXEC_ZERO_SIGNALS", "EXEC_PHASE_SUMMARY", "JOB_START", "JOB_END", "HEARTBEAT_OK",
        ):
            # other executor activity breaks streak only if it had orders
            break
    findings = []
    if streak >= ZERO_SIGNAL_FAIL:
        findings.append(Finding(
            "FAIL", "SOFT_ZERO_SIGNAL_STREAK",
            f"{streak} consecutive zero-signal executor observations",
            {"streak": streak},
        ))
    elif streak >= ZERO_SIGNAL_WARN:
        findings.append(Finding(
            "WARN", "SOFT_ZERO_SIGNAL_STREAK",
            f"{streak} consecutive zero-signal executor observations",
            {"streak": streak},
        ))
    return findings


def check_sweep_crash_rate(events: List[Dict[str, Any]]) -> List[Finding]:
    for rec in reversed(events):
        if rec.get("event_code") != "SWEEP_SUMMARY":
            continue
        metrics = rec.get("metrics") or {}
        runs = float(metrics.get("runs") or 0)
        crashes = float(metrics.get("crash_count") or 0)
        if runs <= 0:
            return []
        rate = crashes / runs
        if rate > CRASH_RATE_FAIL:
            return [Finding(
                "FAIL", "SOFT_HIGH_CRASH_RATE",
                f"last sweep crash rate {rate:.0%} ({crashes:.0f}/{runs:.0f})",
                {"rate": rate, "crashes": crashes, "runs": runs},
            )]
        if rate > CRASH_RATE_WARN:
            return [Finding(
                "WARN", "SOFT_HIGH_CRASH_RATE",
                f"last sweep crash rate {rate:.0%} ({crashes:.0f}/{runs:.0f})",
                {"rate": rate, "crashes": crashes, "runs": runs},
            )]
        return []
    return []


def check_champion_age(now: datetime, results_dir: Path, events: List[Dict[str, Any]]) -> List[Finding]:
    findings: List[Finding] = []
    champ = results_dir / "current_champion.json"
    age: Optional[timedelta] = None
    source = "missing"

    if champ.exists():
        try:
            mtime = datetime.fromtimestamp(champ.stat().st_mtime, tz=timezone.utc)
            age = _age(mtime, now)
            source = "mtime"
        except OSError:
            pass

    for rec in reversed(events):
        if rec.get("event_code") == "PROMOTE_OK":
            ts = _parse_ts(rec.get("ts", ""))
            if ts:
                promote_age = _age(ts, now)
                if age is None or promote_age < age:
                    age = promote_age
                    source = "PROMOTE_OK"
            break

    if age is None:
        findings.append(Finding(
            "WARN", "SOFT_STALE_CHAMPION",
            "no champion file and no PROMOTE_OK events",
            {"source": source},
        ))
        return findings

    days = age.total_seconds() / 86400
    if days > CHAMPION_FAIL_DAYS:
        findings.append(Finding(
            "FAIL", "SOFT_STALE_CHAMPION",
            f"champion stale ({days:.0f}d via {source})",
            {"days": days, "source": source},
        ))
    elif days > CHAMPION_WARN_DAYS:
        findings.append(Finding(
            "WARN", "SOFT_STALE_CHAMPION",
            f"champion aging ({days:.0f}d via {source})",
            {"days": days, "source": source},
        ))
    return findings


def check_unfinished_research_job(
    events: List[Dict[str, Any]],
    now: datetime,
    *,
    job: str = "scheduled_research",
    max_hours: float = RESEARCH_UNFINISHED_HOURS,
) -> List[Finding]:
    """SOFT alarm: a job-level JOB_START with no job-level terminal event in max_hours.

    Job-level means no ``phase`` key: scheduled_research also emits per-phase
    JOB_END/JOB_FAIL events with the same corr_id, and those must not close the
    job. Any job-level JOB_END (including status=interrupted) or JOB_FAIL closes it.
    """
    started: Dict[str, datetime] = {}
    closed: set[str] = set()
    for e in events:
        if e.get("job") != job or e.get("phase") is not None:
            continue
        corr = e.get("corr_id")
        if not corr:
            continue
        code = e.get("event_code")
        if code == "JOB_START":
            ts = _parse_ts(e.get("ts", ""))
            if ts is not None:
                started[corr] = ts
        elif code in ("JOB_END", "JOB_FAIL"):
            closed.add(corr)

    findings: List[Finding] = []
    for corr, ts in sorted(started.items(), key=lambda kv: kv[1]):
        if corr in closed:
            continue
        age_h = _age(ts, now).total_seconds() / 3600.0
        if age_h > max_hours:
            findings.append(Finding(
                "WARN", "SOFT_JOB_UNFINISHED",
                f"{job} started {age_h:.1f}h ago (corr_id {corr}) with no JOB_END; "
                f"the run died without closing or is hung",
                {"corr_id": corr, "age_hours": round(age_h, 1), "limit_hours": max_hours},
            ))
    return findings


def check_sync_conflicts(repo: Path = _REPO) -> List[Finding]:
    hits = []
    for base in (repo / "results", repo / "logs"):
        if not base.exists():
            continue
        hits.extend(base.glob("**/*sync-conflict*"))
    if hits:
        return [Finding(
            "WARN", "SYNC_CONFLICT",
            f"{len(hits)} sync-conflict file(s) under results/ or logs/",
            {"count": len(hits), "sample": [str(p.name) for p in hits[:5]]},
        )]
    return []


def _position_loss_pct(pos: Dict[str, Any]) -> Optional[float]:
    """Unrealized loss % from avg_entry vs mark. Positive = losing. None if unknown."""
    try:
        avg = float(pos.get("avg_entry_price") or 0)
        qty = float(pos.get("qty") or 0)
        if avg <= 0 or qty == 0:
            return None
        if pos.get("market_value") is not None:
            mark = abs(float(pos["market_value"])) / abs(qty)
        elif pos.get("current_price") is not None:
            mark = float(pos["current_price"])
        else:
            return None
        if mark <= 0:
            return None
        return (avg - mark) / avg * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def load_positions_for_health(
    positions: Optional[List[Dict[str, Any]]] = None,
    *,
    state_summary_dir: Optional[Path] = None,
    use_alpaca: bool = True,
) -> Optional[List[Dict[str, Any]]]:
    """Resolve open positions for drawdown check. None = skip (no data source)."""
    if positions is not None:
        return positions

    if use_alpaca:
        try:
            from alpaca_client import AlpacaPaperClient
            client = AlpacaPaperClient()
            if client.client is not None:
                ok, raw = client.try_get_positions()
                if ok and raw is not None:
                    return list(raw)
        except Exception:
            pass

    # Fallback: newest logs/state_summary_*.json with a positions list
    summary_dir = state_summary_dir or (_REPO / "logs")
    try:
        files = sorted(
            summary_dir.glob("state_summary_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for path in files[:5]:
            try:
                data = json.loads(path.read_text())
            except Exception:
                continue
            for key in ("positions", "raw_positions", "open_positions"):
                if isinstance(data.get(key), list) and data[key]:
                    return list(data[key])
            # Nested under account / snapshot
            for nest in ("account", "snapshot", "broker"):
                nested = data.get(nest)
                if isinstance(nested, dict) and isinstance(nested.get("positions"), list):
                    return list(nested["positions"])
    except Exception:
        pass
    return None


def check_open_position_drawdown(
    positions: Optional[List[Dict[str, Any]]] = None,
    *,
    warn_pct: float = POSITION_DRAWDOWN_WARN_PCT,
    fail_pct: float = POSITION_DRAWDOWN_FAIL_PCT,
) -> List[Finding]:
    """Flag open positions with large unrealized losses (broker cost basis).

    When ``positions`` is None the check is skipped (no false FAIL offline).
    Callers should resolve positions via ``load_positions_for_health`` first.
    """
    findings: List[Finding] = []
    if positions is None:
        return findings
    if not positions:
        return findings

    worst_level = "OK"
    worst_sym = ""
    worst_loss = 0.0
    details: List[str] = []

    for pos in positions:
        sym = str(pos.get("symbol") or "?")
        loss = _position_loss_pct(pos)
        if loss is None or loss < warn_pct:
            continue
        details.append(f"{sym} {loss:.1f}%")
        if loss > worst_loss:
            worst_loss = loss
            worst_sym = sym
        if loss >= fail_pct:
            worst_level = "FAIL"
        elif worst_level != "FAIL":
            worst_level = "WARN"

    if worst_level == "OK":
        return findings

    findings.append(Finding(
        worst_level,
        "SOFT_POSITION_DRAWDOWN",
        (
            f"open position drawdown: worst {worst_sym} {worst_loss:.1f}% "
            f"(warn>={warn_pct:.0f}% fail>={fail_pct:.0f}%); {', '.join(details)}"
        ),
        metrics={
            "worst_symbol": worst_sym,
            "worst_loss_pct": round(worst_loss, 2),
            "warn_pct": warn_pct,
            "fail_pct": fail_pct,
            "flagged": details,
        },
    ))
    return findings


def check_recent_errors(events: List[Dict[str, Any]], now: datetime) -> List[Finding]:
    cutoff = now - timedelta(hours=24)
    n = 0
    for rec in events:
        if str(rec.get("severity", "")).upper() not in ("ERROR", "CRITICAL"):
            continue
        if rec.get("job") == "preflight" or str(rec.get("event_code", "")).startswith("PREFLIGHT"):
            continue
        ts = _parse_ts(rec.get("ts", ""))
        if ts and ts >= cutoff:
            n += 1
    if n >= ERROR_COUNT_WARN_24H:
        return [Finding(
            "WARN", "SOFT_HIGH_CRASH_RATE",
            f"{n} ERROR/CRITICAL events in last 24h",
            {"count_24h": n},
        )]
    return []


def run_health_check(
    *,
    events_path: Path = EVENTS_PATH,
    hb_dir: Path = HEARTBEATS_DIR,
    results_dir: Path = _REPO / "results",
    emit: bool = True,
    positions: Optional[List[Dict[str, Any]]] = None,
    skip_positions: bool = False,
) -> tuple[int, List[Finding]]:
    now = datetime.now(timezone.utc)
    events = list(read_events(events_path, since_days=90))

    findings: List[Finding] = []
    findings.extend(check_heartbeats(now, hb_dir))
    findings.extend(check_zero_signal_streak(events))
    findings.extend(check_sweep_crash_rate(events))
    findings.extend(check_champion_age(now, results_dir, events))
    findings.extend(check_sync_conflicts(_REPO))
    findings.extend(check_unfinished_research_job(events, now))
    findings.extend(check_recent_errors(events, now))
    if not skip_positions:
        pos = load_positions_for_health(positions)
        findings.extend(check_open_position_drawdown(pos))

    worst = "OK"
    for f in findings:
        if f.level == "FAIL":
            worst = "FAIL"
        elif f.level == "WARN" and worst != "FAIL":
            worst = "WARN"

    if emit:
        for f in findings:
            if f.level == "OK":
                continue
            code = f.code if f.code in {
                "CRON_MISSED", "SYNC_CONFLICT",
                "SOFT_ZERO_SIGNAL_STREAK", "SOFT_HIGH_CRASH_RATE", "SOFT_STALE_CHAMPION",
                "SOFT_POSITION_DRAWDOWN", "SOFT_JOB_UNFINISHED",
            } else "CRON_MISSED"
            try:
                # Always WARN severity so gate4 does not latch on the doctor's own report.
                # Exit code (0/1/2) is the arming signal for cron; events are informational.
                # alarm_class carries the real tier this hardcoding would otherwise
                # destroy — a consumer deciding whether to interrupt a human should
                # read alarm_class, not severity, for health_check-emitted events.
                emit_event(
                    code,
                    job="health_check",
                    severity="WARN",
                    alarm_class=_alarm_class(f.level),
                    message=f"[{f.level}] {f.message}",
                    metrics={**f.metrics, "level": f.level},
                )
            except Exception:
                pass

    exit_code = 0 if worst == "OK" else (1 if worst == "WARN" else 2)
    return exit_code, findings


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="WaldoTrader health doctor")
    parser.add_argument("--json", action="store_true", help="Print findings as JSON")
    parser.add_argument("--no-emit", action="store_true", help="Do not write events.jsonl")
    args = parser.parse_args(argv)

    code, findings = run_health_check(emit=not args.no_emit)

    if args.json:
        print(json.dumps({
            "exit_code": code,
            "findings": [asdict(f) for f in findings],
        }, indent=2, default=str))
    else:
        if not findings:
            print("HEALTH OK — no findings")
        else:
            for f in findings:
                print(f"[{f.level}] {f.code}: {f.message}")
        label = {0: "OK", 1: "WARN", 2: "FAIL"}.get(code, str(code))
        print(f"\nOverall: {label} (exit {code})")
    return code


if __name__ == "__main__":
    sys.exit(main())
