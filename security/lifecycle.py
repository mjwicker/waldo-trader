"""Sparse lifecycle audit helpers for WaldoTrader.

Wires HMAC-chained entries (security/audit.py) at true lifecycle moments only:
  TRADE_OPENED / TRADE_CLOSED / STRATEGY_PROMOTED / RESEARCH_CYCLE

Key resolution (in order):
  1. Env WALDO_TRADER_AUDIT_KEY — hex (64 chars) or base64
  2. File under data dir: audit/audit.key (auto-created with 32 random bytes)

Never raises into trading paths. Missing/unusable key → WARN event, skip write.
"""

from __future__ import annotations

import base64
import binascii
import os
import secrets
from pathlib import Path
from typing import Any, Dict, Optional

from security.audit import append_audit_entry

# Repo root = parent of security/
_REPO = Path(__file__).resolve().parent.parent

_ENV_KEY = "WALDO_TRADER_AUDIT_KEY"
_DATA_ENV = "WALDOTRADER_DATA_DIR"


def audit_data_dir() -> Path:
    """Return waldotrader_data (or WALDOTRADER_DATA_DIR override)."""
    override = os.environ.get(_DATA_ENV)
    if override:
        return Path(override)
    return _REPO / "waldotrader_data"


def audit_log_path() -> Path:
    return audit_data_dir() / "audit" / "audit.jsonl"


def audit_key_path() -> Path:
    return audit_data_dir() / "audit" / "audit.key"


def _parse_key_string(raw: str) -> Optional[bytes]:
    text = raw.strip()
    if not text:
        return None
    # Prefer hex (64 hex chars = 32 bytes)
    try:
        if all(c in "0123456789abcdefABCDEF" for c in text) and len(text) in (32, 64):
            return binascii.unhexlify(text)
    except (binascii.Error, ValueError):
        pass
    try:
        return base64.b64decode(text, validate=True)
    except Exception:
        pass
    # Raw utf-8 as last resort (not ideal, but deterministic)
    return text.encode("utf-8")


def get_audit_key(*, create_if_missing: bool = True) -> Optional[bytes]:
    """Resolve HMAC key from env or file. Optionally create file key."""
    env_val = os.environ.get(_ENV_KEY)
    if env_val:
        key = _parse_key_string(env_val)
        if key and len(key) >= 16:
            return key

    path = audit_key_path()
    if path.exists():
        try:
            raw = path.read_bytes()
            # File may be raw 32 bytes or text hex/base64.
            # Exactly 32 bytes is the raw key from secrets.token_bytes.
            # 0x0A is valid key material, not a line ending. Decoding those
            # bytes as text drops or reinterprets them and returns a different
            # key than the one just used to sign the chain.
            if len(raw) == 32:
                return raw
            key = _parse_key_string(raw.decode("utf-8", errors="ignore"))
            if key and len(key) >= 16:
                return key
            if len(raw) >= 16:
                return raw[:32] if len(raw) >= 32 else raw
        except OSError:
            return None

    if not create_if_missing:
        return None

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        key = secrets.token_bytes(32)
        path.write_bytes(key)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return key
    except OSError:
        return None


def try_append_lifecycle(
    action: str,
    details: Optional[Dict[str, Any]] = None,
    *,
    job: str = "lifecycle",
) -> bool:
    """Append a lifecycle audit entry if a key is available. Never raises.

    Returns True if written, False if skipped.
    """
    try:
        from logging_utils import emit_event
    except Exception:
        emit_event = None  # type: ignore

    try:
        key = get_audit_key(create_if_missing=True)
        if not key:
            if emit_event:
                emit_event(
                    "AUDIT_SKIP",
                    job=job,
                    severity="WARN",
                    message=f"audit key unavailable; skipped {action}",
                    metrics={"action": action, "audit_skipped": True},
                )
            return False

        append_audit_entry(
            audit_log_path(),
            action=action,
            details=details or {},
            key=key,
        )
        return True
    except Exception as exc:
        if emit_event:
            emit_event(
                "JOB_FAIL",
                job=job,
                severity="WARN",
                message=f"audit append failed for {action}: {exc}"[:400],
                error_class=type(exc).__name__,
                metrics={"action": action},
            )
        return False
