"""Tests for TR-MANUAL-1 dual-book manual / conviction trading (paper)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from trading.manual_book import (
    BookEntry,
    check_manual_buy_limit,
    execute_manual_order,
    filter_auto_exit_signals,
    load_books,
    load_full_state,
    parse_qty,
    record_manual_fill,
    release,
    save_full_state,
    set_hold,
    status_report,
    symbols_with_no_auto_exit,
)
from live_executor import load_position_state, save_position_state, _prune_check


# ---------------------------------------------------------------------------
# Schema / persistence
# ---------------------------------------------------------------------------


def test_book_entry_roundtrip_schema():
    raw = {
        "book": "mixed",
        "no_auto_exit": True,
        "tags": ["conviction_hold", "algo_override"],
        "manual_qty": 3.5,
        "reason_last": "earnings bet",
        "updated_at": "2026-07-21T12:00:00",
    }
    entry = BookEntry.from_dict(raw)
    out = entry.to_dict()
    assert out["book"] == "mixed"
    assert out["no_auto_exit"] is True
    assert "conviction_hold" in out["tags"]
    assert out["manual_qty"] == pytest.approx(3.5)
    assert out["reason_last"] == "earnings bet"


def test_save_load_books_preserves_peaks(tmp_path: Path):
    path = tmp_path / "position_state.json"
    path.write_text(
        json.dumps({"peaks": {"AXON": 100.0}, "books": {}, "updated": "old"})
    )
    save_full_state(
        books={
            "TSLA": {
                "book": "manual",
                "no_auto_exit": True,
                "tags": ["conviction_hold"],
                "manual_qty": 2.0,
                "reason_last": "hold",
                "updated_at": "now",
            }
        },
        path=path,
    )
    state = load_full_state(path)
    assert state["peaks"]["AXON"] == pytest.approx(100.0)
    assert state["books"]["TSLA"]["no_auto_exit"] is True


def test_executor_save_position_state_preserves_books(tmp_path: Path):
    """Algo peak rewrite must not wipe dual-book holds."""
    path = tmp_path / "position_state.json"
    save_full_state(
        peaks={"KEEP": 50.0},
        books={
            "TSLA": {
                "book": "manual",
                "no_auto_exit": True,
                "tags": ["conviction_hold"],
                "manual_qty": 1.0,
                "reason_last": "x",
                "updated_at": "t",
            }
        },
        path=path,
    )
    save_position_state({"KEEP": 55.0, "GONE": 1.0}, {"KEEP": 1.0}, path=path)
    state = load_position_state(path)
    assert state["peaks"]["KEEP"] == pytest.approx(55.0)
    assert "GONE" not in state["peaks"]
    assert state["books"]["TSLA"]["no_auto_exit"] is True


# ---------------------------------------------------------------------------
# Hold / release / no_auto_exit blocks prune path
# ---------------------------------------------------------------------------


def test_hold_sets_no_auto_exit(tmp_path: Path):
    path = tmp_path / "position_state.json"
    entry = set_hold("MRNA", reason="conviction", path=path, dry_run=False)
    assert entry.no_auto_exit is True
    assert "conviction_hold" in entry.tags
    assert "MRNA" in symbols_with_no_auto_exit(path)


def test_hold_dry_run_no_write(tmp_path: Path):
    path = tmp_path / "position_state.json"
    set_hold("HOOD", reason="preview", path=path, dry_run=True)
    assert load_books(path) == {}


def test_release_clears_hold(tmp_path: Path):
    path = tmp_path / "position_state.json"
    set_hold("AXON", reason="temp", path=path)
    entry = release("AXON", path=path)
    assert entry.no_auto_exit is False
    assert "conviction_hold" not in entry.tags
    assert "AXON" not in symbols_with_no_auto_exit(path)


@dataclass
class _Sig:
    symbol: str
    action: str = "sell"
    quantity: float = 1.0
    price: float = 10.0
    reason: str = "risk prune"
    timestamp: datetime = datetime.now()


def test_filter_auto_exit_skips_held(tmp_path: Path):
    path = tmp_path / "position_state.json"
    set_hold("AXON", reason="hold", path=path)
    signals = [_Sig("AXON"), _Sig("MSFT")]
    kept, skipped = filter_auto_exit_signals(signals, path=path)
    assert [s.symbol for s in kept] == ["MSFT"]
    assert [s.symbol for s in skipped] == ["AXON"]


def test_no_auto_exit_blocks_prune_signals(tmp_path: Path, monkeypatch):
    """Integration: prune would fire, but filter removes held symbol."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    (cfg_dir / "strategies.json").write_text(
        json.dumps(
            {
                "risk_management": {
                    "prune_on_negative_cash": True,
                    "prune_oversized_pct": 50,
                    "prune_max_loss_pct": 8,
                    "manual_book_max_pct": 25,
                }
            }
        )
    )
    import live_executor as le

    monkeypatch.setattr(le, "_REPO", tmp_path)

    state_path = tmp_path / "waldotrader_data" / "position_state.json"
    state_path.parent.mkdir(parents=True)
    set_hold("AXON", reason="do not prune me", path=state_path)

    positions = [
        {
            "symbol": "AXON",
            "qty": 10,
            "avg_entry_price": 100.0,
            "market_value": 900.0,  # mark 90 → −10% loss → prune
        },
        {
            "symbol": "MSFT",
            "qty": 10,
            "avg_entry_price": 100.0,
            "market_value": 900.0,  # mark 90 → −10% loss → prune
        },
    ]
    prune = _prune_check(50_000, positions, 100_000)
    assert {s.symbol for s in prune} == {"AXON", "MSFT"}

    kept, skipped = filter_auto_exit_signals(
        prune, symbols_with_no_auto_exit(state_path)
    )
    assert {s.symbol for s in kept} == {"MSFT"}
    assert {s.symbol for s in skipped} == {"AXON"}


# ---------------------------------------------------------------------------
# Order dry-run
# ---------------------------------------------------------------------------


def test_execute_manual_order_dry_run_no_submit(tmp_path: Path):
    path = tmp_path / "position_state.json"
    client = MagicMock()
    result = execute_manual_order(
        side="buy",
        symbol="TSLA",
        qty=2.0,
        tag="discretionary",
        reason="smoke",
        dry_run=True,
        client=client,
        path=path,
    )
    assert result["ok"] is True
    assert result["dry_run"] is True
    assert result["order"]["status"] == "dry_run"
    client.submit_order.assert_not_called()
    # dry-run must not write state
    assert load_books(path) == {}


def test_execute_manual_order_submit_updates_state(tmp_path: Path):
    path = tmp_path / "position_state.json"
    client = MagicMock()
    client.config = {"paper": {"api_key": "pk", "api_secret": "sk"}}
    client.get_account.return_value = {
        "portfolio_value": 100_000.0,
        "cash": 50_000.0,
    }
    client.get_positions.return_value = []
    client.submit_order.return_value = {
        "order_id": "ord-1",
        "symbol": "NVDA",
        "qty": "1",
        "side": "buy",
        "status": "accepted",
    }
    result = execute_manual_order(
        side="buy",
        symbol="NVDA",
        qty=1.0,
        tag="discretionary",
        reason="manual only",
        dry_run=False,
        client=client,
        path=path,
        price_hint=100.0,
        force_limit_skip=True,
    )
    assert result["ok"] is True
    client.submit_order.assert_called_once()
    books = load_books(path)
    assert "NVDA" in books
    assert books["NVDA"]["book"] == "manual"
    assert books["NVDA"]["manual_qty"] == pytest.approx(1.0)


def test_execute_manual_order_algo_tracked_marks_mixed(tmp_path: Path):
    path = tmp_path / "position_state.json"
    result = execute_manual_order(
        side="buy",
        symbol="AAPL",
        qty=1.0,
        tag="algo_override",
        dry_run=True,
        path=path,
        algo_symbols={"AAPL", "MSFT"},
    )
    assert result["ok"]
    assert result["entry"]["book"] == "mixed"


def test_manual_buy_limit_rejects_oversize(tmp_path: Path):
    path = tmp_path / "position_state.json"
    ok, reason = check_manual_buy_limit(
        symbol="BIG",
        qty=100,
        price=400.0,  # $40k
        portfolio_value=100_000.0,
        positions=[],
        path=path,
        max_pct=25.0,  # cap $25k
    )
    assert ok is False
    assert "limit" in reason.lower() or "%" in reason


def test_parse_qty_all():
    assert parse_qty("ALL", 12.5) == pytest.approx(12.5)
    assert parse_qty("3", 10) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        parse_qty("ALL", 0)
    with pytest.raises(ValueError):
        parse_qty("-1", 5)


def test_status_report_filters(tmp_path: Path):
    path = tmp_path / "position_state.json"
    record_manual_fill(
        "ZZZ",
        side="buy",
        qty=2,
        tag="discretionary",
        path=path,
        dry_run=False,
    )
    set_hold("ZZZ", reason="r", path=path)
    rows = status_report(book_filter="manual", path=path, positions=[])
    assert any(r["symbol"] == "ZZZ" for r in rows)
    assert all(r["book"] in ("manual", "mixed") for r in rows)


def test_cli_dry_run_buy_exits_zero(tmp_path: Path, monkeypatch):
    """manual_trade.py buy --dry-run should not call broker."""
    import manual_trade as mt

    # Point state at tmp so we don't touch real data
    monkeypatch.setattr(
        "trading.manual_book._DEFAULT_STATE",
        tmp_path / "position_state.json",
    )
    rc = mt.main(["buy", "FAKE", "1", "--dry-run", "--reason", "unit"])
    assert rc == 0
