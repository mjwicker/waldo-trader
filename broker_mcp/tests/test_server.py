"""
Tests for broker_mcp.server adapter selection, cache, and toolset filter.

Run: uv run pytest broker_mcp/tests/test_server.py -q
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from broker_mcp.config import BrokerConnectionConfig, MCPBrokerConfig
from broker_mcp import server


@pytest.fixture(autouse=True)
def _reset_server_state():
    """Isolate global config/adapter cache between tests."""
    server._config = None
    server._adapters.clear()
    yield
    server._config = None
    server._adapters.clear()


def test_get_adapter_selects_alpaca_provider():
    cfg = MCPBrokerConfig(
        default_broker="paper1",
        brokers={
            "paper1": BrokerConnectionConfig(
                provider="alpaca",
                paper=True,
                credentials={"api_key": "k", "api_secret": "s"},
            ),
        },
    )
    server.set_config(cfg)

    mock_adapter = MagicMock()
    with patch("broker_mcp.server.AlpacaAdapter", return_value=mock_adapter) as ctor:
        adapter = server.get_adapter()
        assert adapter is mock_adapter
        ctor.assert_called_once()
        # connection= should be the alpaca paper1 config
        call_kwargs = ctor.call_args.kwargs
        assert "connection" in call_kwargs
        assert call_kwargs["connection"].provider == "alpaca"


def test_get_adapter_unsupported_provider_raises():
    cfg = MCPBrokerConfig(
        default_broker="ibkr1",
        brokers={
            "ibkr1": BrokerConnectionConfig(provider="ibkr", paper=True),
        },
    )
    server.set_config(cfg)

    with pytest.raises(ValueError, match="Unsupported broker provider"):
        server.get_adapter()


def test_set_config_clears_adapter_cache():
    cfg1 = MCPBrokerConfig(
        default_broker="a",
        brokers={"a": BrokerConnectionConfig(provider="alpaca", paper=True)},
    )
    server.set_config(cfg1)

    mock_a = MagicMock(name="adapter_a")
    mock_b = MagicMock(name="adapter_b")
    with patch("broker_mcp.server.AlpacaAdapter", return_value=mock_a):
        first = server.get_adapter("a")
        assert first is mock_a
        # Cache hit — constructor not called again
        with patch("broker_mcp.server.AlpacaAdapter") as ctor2:
            second = server.get_adapter("a")
            assert second is mock_a
            ctor2.assert_not_called()

    cfg2 = MCPBrokerConfig(
        default_broker="b",
        brokers={"b": BrokerConnectionConfig(provider="alpaca", paper=True)},
    )
    server.set_config(cfg2)
    assert server._adapters == {}

    with patch("broker_mcp.server.AlpacaAdapter", return_value=mock_b):
        third = server.get_adapter("b")
        assert third is mock_b


def test_toolset_filter_excludes_orders_and_market():
    cfg = MCPBrokerConfig(
        default_broker="alpaca-paper",
        brokers={
            "alpaca-paper": BrokerConnectionConfig(provider="alpaca", paper=True),
        },
        enabled_toolsets=["account", "positions"],
    )

    enabled = server._enabled_tool_names(cfg)
    assert "get_account_info" in enabled
    assert "get_positions" in enabled
    assert "submit_market_order" not in enabled
    assert "is_market_open" not in enabled
    assert "get_portfolio_history" not in enabled
    assert "get_market_bars" not in enabled

    assert server._tool_enabled("get_account_info", cfg) is True
    assert server._tool_enabled("submit_market_order", cfg) is False
    assert server._tool_enabled("get_market_bars", cfg) is False


def test_toolset_filter_all_enabled_by_default():
    cfg = MCPBrokerConfig(
        default_broker="alpaca-paper",
        brokers={
            "alpaca-paper": BrokerConnectionConfig(provider="alpaca", paper=True),
        },
    )
    enabled = server._enabled_tool_names(cfg)
    for name in server.TOOL_TO_TOOLSET:
        assert name in enabled
        assert server._tool_enabled(name, cfg) is True


def test_get_adapter_named_broker_uses_that_connection():
    cfg = MCPBrokerConfig(
        default_broker="primary",
        brokers={
            "primary": BrokerConnectionConfig(
                provider="alpaca", paper=True, credentials={"api_key": "p"}
            ),
            "secondary": BrokerConnectionConfig(
                provider="alpaca", paper=False, credentials={"api_key": "s"}
            ),
        },
    )
    server.set_config(cfg)

    captured: list[BrokerConnectionConfig] = []

    def _capture(connection=None, **kwargs):
        assert connection is not None
        captured.append(connection)
        return MagicMock()

    with patch("broker_mcp.server.AlpacaAdapter", side_effect=_capture):
        _ = server.get_adapter("secondary")
    assert len(captured) == 1
    assert captured[0].paper is False
    assert captured[0].credentials["api_key"] == "s"
