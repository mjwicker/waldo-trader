"""Logging utilities for WaldoTrader — stdlib only, no project imports.

Three ops lanes under logs/ (see OBSERVABILITY.md):
  events.jsonl   — machine-readable spine (emit_event)
  activity.md    — human newest-first summaries (prepend_activity_log)
  heartbeats/    — last job success markers (write_heartbeat)

Usage:
    from logging_utils import (
        WaldoTraderLogger, emit_event, prepend_activity_log,
        write_heartbeat, job_context, ACTIVITY_LOG_PATH, EVENTS_PATH,
    )

    logger = WaldoTraderLogger("research")
    logger.set_file("/path/to/session.log")
    logger.info("Backtest complete")

    emit_event("BROKER_API_ERROR", job="executor", severity="ERROR",
               message="get_account failed", error_class="APIError")

    with job_context("executor", phase="close") as ctx:
        ...  # ctx.corr_id available
"""

from __future__ import annotations

import json
import logging
import socket
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, Optional, Set


_LOG_FORMAT = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
_LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"

# Project-local paths — deliberately NOT Wiki/log.md (agent/dev only).
_REPO = Path(__file__).resolve().parent
ACTIVITY_LOG_PATH = _REPO / "logs" / "activity.md"
EVENTS_PATH = _REPO / "logs" / "events.jsonl"
HEARTBEATS_DIR = _REPO / "logs" / "heartbeats"

# Controlled event codes (unknown codes still write; tests can assert membership).
EVENT_CODES: frozenset[str] = frozenset({
    # Job lifecycle
    "JOB_START", "JOB_END", "JOB_FAIL", "HEARTBEAT_OK",
    # Broker
    "BROKER_AUTH_FAIL", "BROKER_TIMEOUT", "BROKER_API_ERROR",
    "BROKER_ORDER_OK", "BROKER_ORDER_REJECT",
    # Executor
    "EXEC_NO_CHAMPION", "EXEC_ZERO_SIGNALS", "EXEC_ORPHAN",
    "EXEC_PRUNE", "EXEC_PHASE_SUMMARY",
    # Data
    "DATA_STALE", "DATA_EMPTY_BARS", "UNIVERSE_SIZE",
    "MARKET_DATA_FAIL", "MARKET_DATA_RETRY", "MARKET_DATA_STALE_FALLBACK",
    # Backtest / research
    "BT_RUN_END", "BT_CRASH", "BT_DEGENERATE", "BT_TIMEOUT",
    "SHARPE_FLOOR_TRIGGERED",
    "SWEEP_SUMMARY", "PROMOTE_OK", "PROMOTE_SKIP", "INTRA_CHAMPION_OK",
    # Control
    "PREFLIGHT_OK", "PREFLIGHT_FAIL", "CRON_MISSED", "SYNC_CONFLICT", "AUDIT_SKIP",
    # Soft fail / doctor
    "SOFT_ZERO_SIGNAL_STREAK", "SOFT_HIGH_CRASH_RATE", "SOFT_STALE_CHAMPION",
    "SOFT_POSITION_DRAWDOWN", "SOFT_JOB_UNFINISHED",
    # Backfill
    "BACKFILL_5Y_DONE",
})

_SEVERITIES = frozenset({"DEBUG", "INFO", "WARN", "ERROR", "CRITICAL"})
_unknown_codes_warned: Set[str] = set()
_events_logger = logging.getLogger("waldotrader.events")


def _host_name() -> str:
    try:
        return socket.gethostname()
    except Exception:
        return "unknown"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def emit_event(
    event_code: str,
    *,
    job: str,
    severity: str = "INFO",
    message: str = "",
    phase: Optional[str] = None,
    path: Optional[Path] = None,
    **fields: Any,
) -> None:
    """Append one structured event to logs/events.jsonl. Never raises.

    Required semantic fields: event_code, job, severity, message.
    Optional via kwargs: champion, symbol, run_id, duration_ms, metrics,
    error_class, corr_id, and any extra JSON-serializable keys.
    """
    try:
        sev = (severity or "INFO").upper()
        if sev not in _SEVERITIES:
            sev = "INFO"
        code = str(event_code or "UNKNOWN")
        if code not in EVENT_CODES and code not in _unknown_codes_warned:
            _unknown_codes_warned.add(code)
            print(f"Warning: unknown event_code {code!r} (still writing)")

        record: Dict[str, Any] = {
            "ts": _now_iso(),
            "host": _host_name(),
            "job": job,
            "severity": sev,
            "event_code": code,
            "message": message or "",
        }
        if phase is not None:
            record["phase"] = phase

        # Promote known optional keys; dump the rest under extras only if needed
        for key in (
            "champion", "symbol", "run_id", "duration_ms", "metrics",
            "error_class", "corr_id", "op",
        ):
            if key in fields and fields[key] is not None:
                record[key] = fields.pop(key)
        # Remaining kwargs
        for k, v in fields.items():
            if v is not None and k not in record:
                record[k] = v

        target = path if path is not None else EVENTS_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str, separators=(",", ":"))
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

        # Mirror ERROR+ to stdlib logger (no file handler required)
        if sev in ("ERROR", "CRITICAL"):
            _events_logger.error("%s [%s] %s: %s", code, job, message, record.get("error_class", ""))
    except Exception as exc:
        print(f"Warning: Could not write event {event_code!r}: {exc}")


def write_heartbeat(
    job: str,
    *,
    ok: bool = True,
    detail: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
) -> None:
    """Write last-success (or last-run) marker for a job. Never raises."""
    try:
        if path is not None:
            hb_path = path
        else:
            HEARTBEATS_DIR.mkdir(parents=True, exist_ok=True)
            safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in job)
            hb_path = HEARTBEATS_DIR / f"{safe}.json"
        payload = {
            "job": job,
            "ok": bool(ok),
            "ts": _now_iso(),
            "host": _host_name(),
            "detail": detail or {},
        }
        hb_path.parent.mkdir(parents=True, exist_ok=True)
        hb_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    except Exception as exc:
        print(f"Warning: Could not write heartbeat for {job!r}: {exc}")


def prepend_activity_log(entry: str, path: Optional[Path] = None) -> None:
    """Prepend a markdown entry to the project activity log (newest first).

    Creates logs/activity.md (and parent dirs) if missing. Failures are
    swallowed with a stderr warning so trading paths never crash on I/O.
    """
    text = entry if entry.endswith("\n") else entry + "\n"
    try:
        target = path if path is not None else ACTIVITY_LOG_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        existing = ""
        if target.exists():
            existing = target.read_text(encoding="utf-8")
        target.write_text(text + existing, encoding="utf-8")
    except Exception as exc:
        print(f"Warning: Could not write to activity log: {exc}")


class _JobCtx:
    """Mutable bag returned by job_context (corr_id + optional metrics)."""

    __slots__ = ("job", "phase", "corr_id", "metrics", "ok")

    def __init__(self, job: str, phase: Optional[str], corr_id: str) -> None:
        self.job = job
        self.phase = phase
        self.corr_id = corr_id
        self.metrics: Dict[str, Any] = {}
        self.ok = True


@contextmanager
def job_context(
    job: str,
    phase: Optional[str] = None,
    *,
    events_path: Optional[Path] = None,
    heartbeat: bool = True,
) -> Generator[_JobCtx, None, None]:
    """Emit JOB_START / JOB_END or JOB_FAIL around a block; write heartbeat on success."""
    corr_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{job}-{uuid.uuid4().hex[:6]}"
    ctx = _JobCtx(job, phase, corr_id)
    t0 = time.monotonic()
    emit_event(
        "JOB_START",
        job=job,
        severity="INFO",
        message=f"{job} started",
        phase=phase,
        corr_id=corr_id,
        path=events_path,
    )
    try:
        yield ctx
    except Exception as exc:
        duration_ms = int((time.monotonic() - t0) * 1000)
        emit_event(
            "JOB_FAIL",
            job=job,
            severity="ERROR",
            message=str(exc)[:500],
            phase=phase,
            corr_id=corr_id,
            duration_ms=duration_ms,
            error_class=type(exc).__name__,
            metrics=ctx.metrics or None,
            path=events_path,
        )
        if heartbeat:
            write_heartbeat(job, ok=False, detail={"corr_id": corr_id, "error": str(exc)[:200]})
        raise
    else:
        duration_ms = int((time.monotonic() - t0) * 1000)
        if ctx.ok:
            emit_event(
                "JOB_END",
                job=job,
                severity="INFO",
                message=f"{job} completed",
                phase=phase,
                corr_id=corr_id,
                duration_ms=duration_ms,
                metrics=ctx.metrics or None,
                path=events_path,
            )
            if heartbeat:
                write_heartbeat(
                    job,
                    ok=True,
                    detail={"corr_id": corr_id, "duration_ms": duration_ms, **(ctx.metrics or {})},
                )
        else:
            emit_event(
                "JOB_FAIL",
                job=job,
                severity="ERROR",
                message=ctx.metrics.get("error", f"{job} failed"),
                phase=phase,
                corr_id=corr_id,
                duration_ms=duration_ms,
                metrics=ctx.metrics or None,
                path=events_path,
            )
            if heartbeat:
                write_heartbeat(job, ok=False, detail={"corr_id": corr_id, **(ctx.metrics or {})})


class WaldoTraderLogger:
    """Thin wrapper around stdlib logging with file handler management."""

    def __init__(self, name: str, level: str = "INFO") -> None:
        self._logger = logging.getLogger(f"waldotrader.{name}")
        self._logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        self._logger.propagate = False
        self._file_handler: Optional[logging.FileHandler] = None
        self._formatter = logging.Formatter(_LOG_FORMAT, datefmt=_LOG_DATE_FORMAT)

    def set_file(self, filepath: str) -> None:
        """Attach or replace the file handler for this logger."""
        if self._file_handler:
            self._logger.removeHandler(self._file_handler)
            self._file_handler.close()

        try:
            Path(filepath).parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(filepath, encoding="utf-8")
            handler.setFormatter(self._formatter)
            self._logger.addHandler(handler)
            self._file_handler = handler
        except Exception:
            self._file_handler = None

    def set_level(self, level: str) -> None:
        """Set log level by name (DEBUG, INFO, WARN, ERROR)."""
        numeric = getattr(logging, level.upper(), logging.INFO)
        self._logger.setLevel(numeric)
        if self._file_handler:
            self._file_handler.setLevel(numeric)

    def debug(self, msg: str, *args: object) -> None:
        self._logger.debug(msg, *args)

    def info(self, msg: str, *args: object) -> None:
        self._logger.info(msg, *args)

    def warn(self, msg: str, *args: object) -> None:
        self._logger.warning(msg, *args)

    def warning(self, msg: str, *args: object) -> None:
        """Alias for warn() — some callers/tools assume the stdlib logging name."""
        self.warn(msg, *args)

    def error(self, msg: str, *args: object, exc_info: bool = False) -> None:
        self._logger.error(msg, *args, exc_info=exc_info)

    def close(self) -> None:
        """Close file handler and clean up."""
        if self._file_handler:
            self._logger.removeHandler(self._file_handler)
            self._file_handler.close()
            self._file_handler = None


def set_global_level(level: str) -> None:
    """Set log level on all waldotrader.* loggers."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    for name in list(logging.Logger.manager.loggerDict):
        if name.startswith("waldotrader."):
            logging.getLogger(name).setLevel(numeric)


def read_events(
    path: Optional[Path] = None,
    *,
    since_days: Optional[int] = None,
) -> Iterator[Dict[str, Any]]:
    """Yield event dicts from events.jsonl (skip malformed lines)."""
    target = path if path is not None else EVENTS_PATH
    if not target.exists():
        return
        yield  # pragma: no cover — make this a generator
    cutoff: Optional[datetime] = None
    if since_days is not None:
        from datetime import timedelta
        cutoff = datetime.now(timezone.utc) - timedelta(days=since_days)

    try:
        with open(target, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if cutoff is not None:
                    ts = rec.get("ts")
                    if not ts:
                        continue
                    try:
                        # handle Z suffix
                        parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        if parsed < cutoff:
                            continue
                    except ValueError:
                        continue
                yield rec
    except Exception:
        return
