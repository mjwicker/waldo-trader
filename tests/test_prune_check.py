"""Unit tests for live_executor._prune_check loss + oversized circuit breakers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from live_executor import _prune_check


@pytest.fixture
def risk_config(tmp_path, monkeypatch):
    """Point _prune_check at a temp strategies.json with known thresholds."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg = {
        "risk_management": {
            "prune_on_negative_cash": True,
            "prune_oversized_pct": 50,
            "prune_max_loss_pct": 8,
        }
    }
    (cfg_dir / "strategies.json").write_text(json.dumps(cfg))
    # live_executor reads _REPO / config / strategies.json
    import live_executor as le

    monkeypatch.setattr(le, "_REPO", tmp_path)
    return cfg


def test_prune_max_loss_triggers_sell(risk_config):
    # Entry 100, mark 90 → −10% loss >= 8%
    positions = [
        {
            "symbol": "AXON",
            "qty": 10,
            "avg_entry_price": 100.0,
            "market_value": 900.0,  # mark 90
        }
    ]
    signals = _prune_check(settled_cash=50_000, raw_positions=positions, portfolio_value=100_000)
    assert len(signals) == 1
    assert signals[0].action == "sell"
    assert signals[0].symbol == "AXON"
    assert "unrealized loss" in signals[0].reason


def test_prune_below_max_loss_no_sell(risk_config):
    # Entry 100, mark 95 → −5% < 8%
    positions = [
        {
            "symbol": "MSFT",
            "qty": 5,
            "avg_entry_price": 100.0,
            "market_value": 475.0,
        }
    ]
    signals = _prune_check(settled_cash=50_000, raw_positions=positions, portfolio_value=100_000)
    assert signals == []


def test_prune_oversized_still_works(risk_config):
    # Position is 60% of portfolio; loss is small
    positions = [
        {
            "symbol": "NVDA",
            "qty": 100,
            "avg_entry_price": 50.0,
            "market_value": 60_000.0,  # mark 600, flat
        }
    ]
    signals = _prune_check(settled_cash=50_000, raw_positions=positions, portfolio_value=100_000)
    assert len(signals) == 1
    assert "portfolio" in signals[0].reason


def test_prune_negative_cash(risk_config):
    positions = [
        {
            "symbol": "AAPL",
            "qty": 1,
            "avg_entry_price": 100.0,
            "market_value": 100.0,
        }
    ]
    signals = _prune_check(settled_cash=-10.0, raw_positions=positions, portfolio_value=50_000)
    assert len(signals) == 1
    assert "margin debt" in signals[0].reason
