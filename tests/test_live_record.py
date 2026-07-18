"""Tests for trading/live_record.py — trade_log + audit on live orders."""

from __future__ import annotations

from pathlib import Path

import pytest

from trading.live_record import record_live_order
from trading.trade_log import TradeLog


def test_dry_run_skips(tmp_path, monkeypatch):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    csv = tmp_path / "trades.csv"
    tid = record_live_order(
        side="buy", symbol="AAPL", qty=1, price=100.0,
        dry_run=True, trade_csv=csv, job="executor",
    )
    assert tid is None
    assert not csv.exists()


def test_buy_opens_trade_and_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WALDO_TRADER_AUDIT_KEY", raising=False)
    csv = tmp_path / "trades.csv"
    tid = record_live_order(
        side="buy",
        symbol="NVDA",
        qty=2.5,
        price=120.0,
        reason="momentum entry",
        strategy="momentum",
        order_id="ord-1",
        job="executor",
        dry_run=False,
        trade_csv=csv,
    )
    assert tid
    log = TradeLog(str(csv))
    assert len(log.trades) == 1
    t = log.trades[0]
    assert t.symbol == "NVDA"
    assert t.quantity == 2.5
    assert not t.exit_date
    assert "momentum" in t.agent_reasoning or t.market_regime == "trend"

    # HMAC lifecycle seal must land under WALDOTRADER_DATA_DIR/audit/
    audit = tmp_path / "audit" / "audit.jsonl"
    assert audit.exists(), "expected audit.jsonl after TRADE_OPENED"
    lines = [ln for ln in audit.read_text().splitlines() if ln.strip()]
    assert lines, "audit.jsonl empty"
    import json
    rec = json.loads(lines[-1])
    assert rec.get("action") == "TRADE_OPENED"


def test_sell_closes_open_trade(tmp_path, monkeypatch):
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    csv = tmp_path / "trades.csv"
    record_live_order(
        side="buy", symbol="AAPL", qty=1, price=100.0,
        trade_csv=csv, dry_run=False, job="executor",
    )
    record_live_order(
        side="sell", symbol="AAPL", qty=1, price=110.0,
        trade_csv=csv, dry_run=False, job="executor", order_id="ord-2",
    )
    log = TradeLog(str(csv))
    closed = [t for t in log.trades if t.exit_date]
    assert len(closed) >= 1
    assert closed[0].actual_outcome is not None
    assert closed[0].actual_outcome == pytest.approx(10.0)
