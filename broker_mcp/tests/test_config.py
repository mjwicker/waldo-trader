"""
Tests for MCPBrokerConfig multi-broker + env loading (Phase 2).

Run: uv run pytest broker_mcp/tests/test_config.py -q
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from broker_mcp.config import (
    DEFAULT_TOOLSETS,
    BrokerConnectionConfig,
    MCPBrokerConfig,
)


def test_from_dict_multi_broker():
    data = {
        "default_broker": "alpaca-paper",
        "toolsets": ["account", "positions"],
        "brokers": {
            "alpaca-paper": {
                "provider": "alpaca",
                "paper": True,
                "credentials": {"api_key": "k1", "api_secret": "s1"},
            },
            "ibkr-paper": {
                "provider": "ibkr",
                "paper": True,
                "credentials": {"host": "127.0.0.1"},
            },
        },
    }
    cfg = MCPBrokerConfig.from_dict(data)
    assert cfg.default_broker == "alpaca-paper"
    assert set(cfg.brokers.keys()) == {"alpaca-paper", "ibkr-paper"}
    assert cfg.brokers["alpaca-paper"].provider == "alpaca"
    assert cfg.brokers["alpaca-paper"].credentials["api_key"] == "k1"
    assert cfg.brokers["ibkr-paper"].provider == "ibkr"
    assert cfg.enabled_toolsets == ["account", "positions"]
    assert cfg.toolset_enabled("account") is True
    assert cfg.toolset_enabled("orders") is False


def test_from_env_toolsets_and_default_broker(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("BROKER_MCP_CONFIG", raising=False)
    monkeypatch.setenv("BROKER_MCP_TOOLSETS", "account,positions")
    monkeypatch.setenv("BROKER_MCP_DEFAULT_BROKER", "my-alpaca")
    monkeypatch.setenv("BROKER_MCP_PROVIDER", "alpaca")
    monkeypatch.setenv("BROKER_MCP_PAPER", "true")
    monkeypatch.setenv("ALPACA_API_KEY", "env-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "env-secret")

    cfg = MCPBrokerConfig.from_env()
    assert cfg.default_broker == "my-alpaca"
    assert cfg.enabled_toolsets == ["account", "positions"]
    assert "my-alpaca" in cfg.brokers
    conn = cfg.brokers["my-alpaca"]
    assert conn.provider == "alpaca"
    assert conn.paper is True
    assert conn.credentials["api_key"] == "env-key"
    assert conn.credentials["api_secret"] == "env-secret"


def test_from_env_loads_json_file_and_injects_creds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "brokers.json"
    config_path.write_text(
        json.dumps(
            {
                "default_broker": "alpaca-paper",
                "toolsets": ["account", "positions", "orders", "market"],
                "brokers": {
                    "alpaca-paper": {
                        "provider": "alpaca",
                        "paper": True,
                        "credentials": {},
                    },
                    "other": {
                        "provider": "ibkr",
                        "paper": True,
                        "credentials": {},
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BROKER_MCP_CONFIG", str(config_path))
    monkeypatch.delenv("BROKER_MCP_TOOLSETS", raising=False)
    monkeypatch.setenv("ALPACA_API_KEY", "file-injected-key")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "file-injected-secret")

    cfg = MCPBrokerConfig.from_env()
    assert cfg.default_broker == "alpaca-paper"
    assert len(cfg.brokers) == 2
    alpaca = cfg.brokers["alpaca-paper"]
    assert alpaca.credentials["api_key"] == "file-injected-key"
    assert alpaca.credentials["api_secret"] == "file-injected-secret"
    # Non-alpaca connections should not receive ALPACA_* inject
    assert "api_key" not in cfg.brokers["other"].credentials


def test_from_env_toolsets_override_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "brokers.json"
    config_path.write_text(
        json.dumps(
            {
                "default_broker": "alpaca-paper",
                "toolsets": list(DEFAULT_TOOLSETS),
                "brokers": {
                    "alpaca-paper": {"provider": "alpaca", "paper": True},
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("BROKER_MCP_CONFIG", str(config_path))
    monkeypatch.setenv("BROKER_MCP_TOOLSETS", "account")

    cfg = MCPBrokerConfig.from_env()
    assert cfg.enabled_toolsets == ["account"]
    assert cfg.toolset_enabled("market") is False


def test_get_connection_fallback_when_missing():
    cfg = MCPBrokerConfig(default_broker="missing", brokers={})
    conn = cfg.get_connection("missing")
    assert isinstance(conn, BrokerConnectionConfig)
    assert conn.provider == "alpaca"
    assert conn.paper is True


def test_default_toolsets_all_enabled():
    cfg = MCPBrokerConfig()
    for name in DEFAULT_TOOLSETS:
        assert cfg.toolset_enabled(name) is True
