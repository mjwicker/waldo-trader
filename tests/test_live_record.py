"""Tests for trading/live_record.py — trade_log + audit on live orders."""

from __future__ import annotations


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


def test_resolve_is_partial_from_held_qty():
    from trading.live_record import resolve_is_partial

    assert resolve_is_partial("sell", qty=4.0, held_qty=10.0) is True
    assert resolve_is_partial("sell", qty=10.0, held_qty=10.0) is False
    assert resolve_is_partial("buy", qty=1.0, held_qty=10.0) is None
    assert resolve_is_partial("sell", qty=1.0, held_qty=None) is None
    assert resolve_is_partial("sell", qty=1.0, held_qty=5.0, is_partial=False) is False


def test_partial_sell_notes_and_audit(tmp_path, monkeypatch):
    """TR-PERF-LOG-1c: sell qty < held → is_partial on notes + lifecycle audit."""
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("WALDO_TRADER_AUDIT_KEY", raising=False)
    csv = tmp_path / "trades.csv"
    record_live_order(
        side="buy",
        symbol="TSLA",
        qty=10.0,
        price=200.0,
        trade_csv=csv,
        dry_run=False,
        job="executor",
        phase="open",
        order_id="ord-buy",
    )
    record_live_order(
        side="sell",
        symbol="TSLA",
        qty=4.0,
        price=210.0,
        trade_csv=csv,
        dry_run=False,
        job="executor",
        order_id="ord-trim",
        held_qty=10.0,
        phase="mid",
    )
    log = TradeLog(str(csv))
    closed = [t for t in log.trades if t.exit_date]
    assert closed
    notes = closed[0].adjustment_notes or ""
    assert "is_partial=1" in notes
    assert "phase=mid" in notes or "ord-trim" in notes

    import json

    audit = tmp_path / "audit" / "audit.jsonl"
    assert audit.exists()
    recs = [json.loads(ln) for ln in audit.read_text().splitlines() if ln.strip()]
    closed_recs = [r for r in recs if r.get("action") == "TRADE_CLOSED"]
    assert closed_recs
    details = closed_recs[-1].get("details") or {}
    assert details.get("is_partial") is True
    assert details.get("phase") == "mid"
    assert details.get("qty_remaining") == pytest.approx(6.0)
