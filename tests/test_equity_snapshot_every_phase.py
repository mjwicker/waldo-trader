"""Regression test for the 2026-07-02 fix: equity snapshot / Command Center refresh
must run every executor phase, including days with zero trading signals.

Bug: `_snapshot_equity` (the equity-fetch + dashboard-refresh step) previously lived
only after order submission in `main()`. The `if not signals: ... return 0` early-exit
a few lines earlier skipped straight past it, so on any signal-less day (the common
case for this strategy this week), `waldotrader_data/live_equity.json` and the Command
Center's state.json never got refreshed — even though the executor otherwise ran and
logged successfully every time.
"""

from unittest.mock import MagicMock, patch

import live_executor


def test_snapshot_equity_calls_fetch_and_refresh_when_live(monkeypatch):
    fetch_mock = MagicMock()
    monkeypatch.setitem(
        __import__("sys").modules, "fetch_live_equity",
        MagicMock(fetch_and_save=fetch_mock)
    )
    client = MagicMock()

    with patch.object(live_executor, "_refresh_command_center") as refresh_mock:
        live_executor._snapshot_equity(dry_run=False, client=client)

    fetch_mock.assert_called_once_with(period="all", client=client)
    refresh_mock.assert_called_once()


def test_snapshot_equity_skips_on_dry_run(monkeypatch):
    fetch_mock = MagicMock()
    monkeypatch.setitem(
        __import__("sys").modules, "fetch_live_equity",
        MagicMock(fetch_and_save=fetch_mock)
    )

    with patch.object(live_executor, "_refresh_command_center") as refresh_mock:
        live_executor._snapshot_equity(dry_run=True, client=MagicMock())

    fetch_mock.assert_not_called()
    refresh_mock.assert_not_called()


def test_snapshot_equity_skips_when_client_is_none():
    with patch.object(live_executor, "_refresh_command_center") as refresh_mock:
        live_executor._snapshot_equity(dry_run=False, client=None)

    refresh_mock.assert_not_called()


def test_snapshot_equity_is_non_fatal_when_fetch_raises(monkeypatch, capsys):
    broken = MagicMock(fetch_and_save=MagicMock(side_effect=RuntimeError("Alpaca down")))
    monkeypatch.setitem(__import__("sys").modules, "fetch_live_equity", broken)

    with patch.object(live_executor, "_refresh_command_center") as refresh_mock:
        # Must not raise — a broken equity fetch shouldn't crash the executor.
        live_executor._snapshot_equity(dry_run=False, client=MagicMock())

    assert "fetch_live_equity failed" in capsys.readouterr().out
    # Dashboard refresh should still run even if the equity fetch itself failed.
    refresh_mock.assert_called_once()
