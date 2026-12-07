"""Tests for security/lifecycle.py HMAC key resolution and sparse audit writes."""

from __future__ import annotations

import binascii
import json

from security.lifecycle import (
    get_audit_key,
    try_append_lifecycle,
    audit_log_path,
    audit_key_path,
)
from security.audit import verify_audit_chain


def test_get_audit_key_from_env_hex(monkeypatch, tmp_path):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    key = b"\xab" * 32
    monkeypatch.setenv("WALDO_TRADER_AUDIT_KEY", binascii.hexlify(key).decode())
    assert get_audit_key(create_if_missing=False) == key


def test_get_audit_key_creates_file(monkeypatch, tmp_path):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WALDO_TRADER_AUDIT_KEY", raising=False)
    key = get_audit_key(create_if_missing=True)
    assert key is not None
    assert len(key) == 32
    assert audit_key_path().exists()


def test_try_append_lifecycle_writes_chain(monkeypatch, tmp_path):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WALDO_TRADER_AUDIT_KEY", raising=False)
    ok = try_append_lifecycle("STRATEGY_PROMOTED", {"version": "v-test"}, job="test")
    assert ok is True
    log = audit_log_path()
    assert log.exists()
    line = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    rec = json.loads(line)
    assert rec["action"] == "STRATEGY_PROMOTED"
    key = get_audit_key(create_if_missing=False)
    valid, n, err = verify_audit_chain(log, key)
    assert valid and n >= 1 and err is None


def test_created_raw_key_with_newline_verifies(monkeypatch, tmp_path):
    """0x0A inside a fresh 32-byte file key must survive re-read and still verify."""
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WALDO_TRADER_AUDIT_KEY", raising=False)
    forced = bytes([0x0A, 0xFF]) + b"K" * 30
    assert len(forced) == 32
    monkeypatch.setattr("security.lifecycle.secrets.token_bytes", lambda n: forced)

    ok = try_append_lifecycle("STRATEGY_PROMOTED", {"version": "v-test"}, job="test")
    assert ok is True
    assert audit_key_path().read_bytes() == forced
    key = get_audit_key(create_if_missing=False)
    assert key == forced
    valid, n, err = verify_audit_chain(audit_log_path(), key)
    assert valid and n >= 1 and err is None


def test_try_append_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    # Force bad key path by making audit dir a file
    bad = tmp_path / "audit"
    bad.write_text("not a dir")
    # Should not raise even if something is broken
    try_append_lifecycle("SMOKE", {"x": 1}, job="test")
