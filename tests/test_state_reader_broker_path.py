"""TR-BROKER-3: broker data path routing in state_reader."""

from __future__ import annotations

from unittest.mock import patch

import state_reader


def test_default_path_is_direct(monkeypatch):
    monkeypatch.delenv("BROKER_DATA_PATH", raising=False)
    assert state_reader._broker_data_path() == "direct"


def test_env_mcp(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "mcp")
    assert state_reader._broker_data_path() == "mcp"


def test_unknown_env_falls_back_direct(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "something_else")
    assert state_reader._broker_data_path() == "direct"


def test_read_broker_state_direct_uses_alpaca(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "direct")
    fake = {
        "status": "success",
        "account": {"cash": 1},
        "positions": [],
        "position_count": 0,
        "timestamp": "t",
        "source": "direct",
    }
    with patch.object(state_reader, "read_alpaca_state", return_value=fake) as direct:
        with patch.object(state_reader, "read_broker_state_mcp") as mcp:
            out = state_reader.read_broker_state()
    assert out is fake
    direct.assert_called_once()
    mcp.assert_not_called()


def test_read_broker_state_mcp_path(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "mcp")
    fake = {
        "status": "success",
        "account": {"cash": 2},
        "positions": [{"symbol": "AAPL"}],
        "position_count": 1,
        "timestamp": "t",
        "source": "mcp",
    }
    with patch.object(state_reader, "read_broker_state_mcp", return_value=fake) as mcp:
        with patch.object(state_reader, "read_alpaca_state") as direct:
            out = state_reader.read_broker_state()
    assert out["source"] == "mcp"
    assert out["position_count"] == 1
    mcp.assert_called_once()
    direct.assert_not_called()


def test_read_broker_state_mcp_shape_on_error(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "mcp")
    with patch(
        "broker_mcp.client.read_broker_state",
        side_effect=RuntimeError("mcp down"),
    ):
        out = state_reader.read_broker_state_mcp()
    assert out["status"] == "error"
    assert "mcp down" in out["message"]
    assert out["source"] == "mcp"


def test_generate_state_summary_uses_router(monkeypatch):
    monkeypatch.setenv("BROKER_DATA_PATH", "direct")
    broker = {
        "status": "success",
        "account": {"portfolio_value": 100.0, "buying_power": 50.0, "cash": 50.0},
        "positions": [],
        "position_count": 0,
        "timestamp": "t",
        "source": "direct",
    }
    logs = {
        "recent_experiments": [],
        "total_experiments_count": 0,
        "best_performers": {},
        "timestamp": "t",
    }
    with (
        patch.object(state_reader, "read_broker_state", return_value=broker),
        patch.object(state_reader, "read_python_logs", return_value=logs),
    ):
        summary = state_reader.generate_state_summary()
    assert summary["alpaca"]["status"] == "success"
    assert summary["broker_data_path"] == "direct"
    assert any("Portfolio value" in n for n in summary["notes"])
