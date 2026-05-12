"""Append-only audit log with HMAC-SHA256 hash chaining for WaldoTrader.

Each security/lifecycle event is stored as one JSON line in
waldotrader_data/audit/audit.jsonl. Entries form a cryptographic chain:
each entry's entry_hash covers its own fields plus the previous entry's hash.
A tampered or dropped entry breaks the chain and is detected by verify_audit_chain().

Entry format (jsonlines — one JSON object per line):
  {
    "timestamp": "2026-05-01T19:00:00.123456",
    "action": "TRADE_OPENED",
    "details": {...},
    "prev_hash": "<64 hex chars>",
    "entry_hash": "<64 hex chars>"
  }

WaldoTrader action names:
  TRADE_OPENED        — a new position was opened
  TRADE_CLOSED        — a position was closed
  STRATEGY_PROMOTED   — a variant was promoted to Champion status
  BACKTEST_COMPLETE   — a backtest run finished
  RESEARCH_CYCLE      — a full research loop cycle completed
  SMOKE               — test/smoke event (for verification)
"""

import hashlib
import hmac as hmac_module
import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger("waldotrader.security.audit")

GENESIS_PREV_HASH: str = "0" * 64


@dataclass
class AuditEntry:
    timestamp: str
    action: str
    details: dict
    prev_hash: str
    entry_hash: str


def _canonical_payload(timestamp: str, action: str, details: dict, prev_hash: str) -> bytes:
    payload = json.dumps(
        {
            "action": action,
            "details": details,
            "prev_hash": prev_hash,
            "timestamp": timestamp,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return payload.encode("utf-8")


def _compute_entry_hash(key: bytes, timestamp: str, action: str, details: dict, prev_hash: str) -> str:
    payload = _canonical_payload(timestamp, action, details, prev_hash)
    return hmac_module.new(key, payload, hashlib.sha256).hexdigest()


def append_audit_entry(log_path: Path, action: str, details: dict, key: bytes) -> AuditEntry:
    """Append a new signed entry to the audit log."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = _read_last_entry_hash(log_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    entry_hash = _compute_entry_hash(key, timestamp, action, details, prev_hash)

    entry = AuditEntry(
        timestamp=timestamp,
        action=action,
        details=details,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
    )

    line = json.dumps(asdict(entry), sort_keys=False)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")

    return entry


def _read_last_entry_hash(log_path: Path) -> str:
    if not log_path.exists() or log_path.stat().st_size == 0:
        return GENESIS_PREV_HASH

    last_line = ""
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if stripped:
                last_line = stripped

    if not last_line:
        return GENESIS_PREV_HASH

    try:
        data = json.loads(last_line)
        return data.get("entry_hash", GENESIS_PREV_HASH)
    except (json.JSONDecodeError, AttributeError):
        logger.warning("Last audit log line is malformed; using genesis sentinel.")
        return GENESIS_PREV_HASH


def verify_audit_chain(log_path: Path, key: bytes) -> tuple[bool, int, Optional[str]]:
    """Verify the integrity of the entire audit log chain.

    Returns (valid, entries_checked, error_message).
    """
    if not log_path.exists() or log_path.stat().st_size == 0:
        return (True, 0, None)

    entries_checked = 0
    expected_prev_hash = GENESIS_PREV_HASH

    with open(log_path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                return (False, entries_checked, f"Line {line_number}: invalid JSON — {exc}")

            try:
                timestamp = data["timestamp"]
                action = data["action"]
                details = data["details"]
                prev_hash = data["prev_hash"]
                stored_hash = data["entry_hash"]
            except KeyError as exc:
                return (False, entries_checked, f"Line {line_number}: missing field {exc}")

            if not hmac_module.compare_digest(prev_hash, expected_prev_hash):
                return (
                    False,
                    entries_checked,
                    f"Line {line_number}: chain break — prev_hash does not match preceding entry_hash",
                )

            recomputed = _compute_entry_hash(key, timestamp, action, details, prev_hash)
            if not hmac_module.compare_digest(stored_hash, recomputed):
                return (
                    False,
                    entries_checked,
                    f"Line {line_number}: hash mismatch — entry may have been tampered with",
                )

            expected_prev_hash = stored_hash
            entries_checked += 1

    return (True, entries_checked, None)
