"""Narrow conftest for WaldoTrader tests.

Only contains autouse fixtures that protect production state from test pollution.
"""

import os
import pytest


@pytest.fixture(autouse=True)
def _isolate_data_dir(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect WALDOTRADER_DATA_DIR to a tmpdir during tests.

    Prevents tests from writing to real waldotrader_data/ (audit logs,
    session dirs, etc.). Any code that reads this env var gets a safe sandbox.
    """
    monkeypatch.setenv("WALDOTRADER_DATA_DIR", str(tmp_path))
