"""Tests for hardened prepare.download_data (retry, keep_stale, isolation)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

import prepare


def _ohlcv(n: int = 5, start: float = 10.0) -> pd.DataFrame:
    idx = pd.date_range("2024-06-01", periods=n, freq="B")
    prices = [start + i for i in range(n)]
    return pd.DataFrame(
        {
            "Open": prices,
            "High": prices,
            "Low": prices,
            "Close": prices,
            "Volume": [1000] * n,
        },
        index=idx,
    )


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setattr(prepare, "DATA_CACHE_DIR", d)
    monkeypatch.setattr(prepare, "_SCREENED_DATA_DIR", tmp_path / "wtd")
    monkeypatch.setattr(prepare, "_FETCH_LOG_PATH", tmp_path / "wtd" / "market_data_fetch_log.jsonl")
    # Speed up retries in tests
    monkeypatch.setattr(prepare, "_DOWNLOAD_BACKOFF_BASE_S", 0.0)
    monkeypatch.setattr(prepare, "_DOWNLOAD_MAX_ATTEMPTS", 3)
    return d


def test_fresh_cache_used_without_yf(cache_dir, monkeypatch):
    df = _ohlcv()
    cache_file = cache_dir / "AAA_5y.csv"
    df.to_csv(cache_file)

    def boom(*a, **k):
        raise AssertionError("yfinance should not be called for fresh cache")

    monkeypatch.setattr(prepare.yf, "download", boom)
    out = prepare.download_data(["AAA"], period="5y")
    assert "AAA" in out
    assert len(out["AAA"]) == len(df)


def test_empty_download_keeps_stale_cache(cache_dir, monkeypatch):
    df = _ohlcv(n=10, start=20)
    cache_file = cache_dir / "BBB_5y.csv"
    df.to_csv(cache_file)
    # Force stale by aging mtime
    import os
    import time
    old = time.time() - (prepare.DATA_MAX_AGE_HOURS + 2) * 3600
    os.utime(cache_file, (old, old))

    empty = pd.DataFrame()
    monkeypatch.setattr(prepare.yf, "download", lambda *a, **k: empty)

    out = prepare.download_data(["BBB"], period="5y")
    assert "BBB" in out
    assert len(out["BBB"]) == 10
    # Cache file still has rows (not poisoned)
    reloaded = pd.read_csv(cache_file, index_col=0)
    assert len(reloaded) == 10


def test_one_bad_ticker_does_not_abort_batch(cache_dir, monkeypatch):
    good = _ohlcv()

    def fake_download(ticker, period="5y", progress=False):
        if ticker == "BAD":
            raise RuntimeError("rate limit")
        return good.copy()

    monkeypatch.setattr(prepare.yf, "download", fake_download)
    monkeypatch.setattr(prepare, "_DOWNLOAD_MAX_ATTEMPTS", 2)

    out = prepare.download_data(["GOOD", "BAD"], period="5y")
    assert "GOOD" in out
    assert "BAD" not in out


def test_retry_then_success(cache_dir, monkeypatch):
    good = _ohlcv()
    calls = {"n": 0}

    def flaky(ticker, period="5y", progress=False):
        calls["n"] += 1
        if calls["n"] < 3:
            return pd.DataFrame()
        return good.copy()

    monkeypatch.setattr(prepare.yf, "download", flaky)
    out = prepare.download_data(["CCC"], period="5y")
    assert "CCC" in out
    assert calls["n"] == 3
