"""
Tests for BrokerMCPClient (Phase 3 housekeeping).

Covers both direct and (mocked) MCP paths.
Run: python -m pytest broker_mcp/tests/test_broker_client.py -q
"""

from unittest.mock import patch, MagicMock, AsyncMock
import pytest
import asyncio

from broker_mcp.client import BrokerMCPClient
from broker_mcp.models import AccountInfo, Position


def test_direct_path_get_status():
    client = BrokerMCPClient(use_mcp=False)
    # It will use the real (or configured) adapter
    status = client.get_status()
    assert "account" in status
    assert "positions" in status
    assert "position_count" in status


def test_direct_path_is_market_open():
    client = BrokerMCPClient(use_mcp=False)
    result = client.is_market_open()
    assert isinstance(result, bool)


@patch("broker_mcp.client.stdio_client")
@patch("broker_mcp.client.ClientSession")
def test_mcp_path_parsing(mock_session_class, mock_stdio):
    """Test that MCP result parsing works with realistic content."""
    # Setup mocks
    mock_read, mock_write = AsyncMock(), AsyncMock()
    mock_stdio.return_value.__aenter__.return_value = (mock_read, mock_write)

    mock_session = AsyncMock()
    mock_session_class.return_value = mock_session
    mock_session.initialize = AsyncMock()

    # Mock tool results as they would come from MCP
    account_result = MagicMock(isError=False, content=[MagicMock(text='{"status": "ACTIVE", "cash": 100000.0}')])
    positions_result = MagicMock(isError=False, content=[MagicMock(text='[{"symbol": "AAPL", "qty": 5.0}]')])

    mock_session.call_tool.side_effect = [account_result, positions_result]

    async def run_test():
        client = BrokerMCPClient(use_mcp=True)
        # Force session creation
        await client._get_mcp_session()
        status = await client._get_status_mcp()
        assert status["account"]["status"] == "ACTIVE"
        assert len(status["positions"]) == 1
        assert status["positions"][0]["symbol"] == "AAPL"

    asyncio.run(run_test())


def test_mcp_path_error_handling():
    """Ensure errors from MCP are turned into RuntimeError."""
    client = BrokerMCPClient(use_mcp=True)

    with patch.object(client, '_get_mcp_session', new_callable=AsyncMock) as mock_sess:
        bad_result = MagicMock(isError=True, content=[])
        mock_session = AsyncMock()
        mock_session.call_tool.return_value = bad_result
        mock_sess.return_value = mock_session

        with pytest.raises(RuntimeError):
            asyncio.run(client._get_status_mcp())

def test_client_timeout_protection():
    """Test that timeout wrapper is present and can be exercised."""
    client = BrokerMCPClient(use_mcp=True)
    assert hasattr(client, '_call_tool_with_timeout')
    # The timeout logic is exercised in _get_ methods when MCP path used.
