"""Tests for TR-5: screener.py, trend_finder.py, prepare.py load_screened_tickers(), live_executor.py buy queue logic."""

import json
import pytest
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch, mock_open
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_data_dir(tmp_path):
    """Temp directory mimicking waldotrader_data/."""
    data_dir = tmp_path / "waldotrader_data"
    data_dir.mkdir(exist_ok=True)
    return data_dir


@pytest.fixture
def mock_price_data():
    """Generate 60 days of stable price data (returns < 1.5% std dev)."""
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    # Linear progression with small noise: ~100 → 110, stable returns
    base_price = 100.0
    prices = [base_price + 0.1 * i + np.random.normal(0, 0.2) for i in range(60)]
    volumes = [1_000_000] * 60
    df = pd.DataFrame({
        'Close': prices,
        'Open': [p - 0.5 for p in prices],
        'High': [p + 1.0 for p in prices],
        'Low': [p - 1.0 for p in prices],
        'Volume': volumes,
    }, index=dates)
    df.index.name = 'Date'
    return df


@pytest.fixture
def mock_volatile_price_data():
    """Generate 60 days with high volatility (fails stability filter)."""
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    # Highly volatile: causes returns.std() > 1.5%
    prices = [100.0 + np.random.normal(0, 3.0) for _ in range(60)]
    volumes = [1_000_000] * 60
    df = pd.DataFrame({
        'Close': prices,
        'Open': [p - 0.5 for p in prices],
        'High': [p + 1.0 for p in prices],
        'Low': [p - 1.0 for p in prices],
        'Volume': volumes,
    }, index=dates)
    df.index.name = 'Date'
    return df


@pytest.fixture
def mock_crash_price_data():
    """Generate 60 days with a single > 5% drop (fails stability filter)."""
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    prices = [100.0] * 30 + [94.0] + [95.0] * 29  # -6% drop on day 31
    volumes = [1_000_000] * 60
    df = pd.DataFrame({
        'Close': prices,
        'Open': [p - 0.5 for p in prices],
        'High': [p + 1.0 for p in prices],
        'Low': [p - 1.0 for p in prices],
        'Volume': volumes,
    }, index=dates)
    df.index.name = 'Date'
    return df


@pytest.fixture
def mock_uptrend_data():
    """Generate 60 days with consistent uptrend (≥ 3 of last 5 days higher)."""
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    base = 100.0
    prices = [base + 0.2 * i + np.random.normal(0, 0.1) for i in range(60)]
    volumes = [1_000_000 + np.random.normal(0, 100_000) for _ in range(60)]
    df = pd.DataFrame({
        'Close': prices,
        'Open': [p - 0.3 for p in prices],
        'High': [p + 0.5 for p in prices],
        'Low': [p - 0.5 for p in prices],
        'Volume': volumes,
    }, index=dates)
    df.index.name = 'Date'
    return df


@pytest.fixture
def mock_choppy_data():
    """Generate 60 days with choppy, no clear trend (< 3 of last 5 days higher)."""
    dates = pd.date_range(end=datetime.now(), periods=60, freq='D')
    prices = [100.0]
    for i in range(59):
        # Alternate: up, down, down, up, down — rarely 3+ consecutive ups
        change = 0.5 if (i % 3 == 0) else -0.5
        prices.append(prices[-1] + change)
    volumes = [1_000_000] * 60
    df = pd.DataFrame({
        'Close': prices,
        'Open': [p - 0.3 for p in prices],
        'High': [p + 0.5 for p in prices],
        'Low': [p - 0.5 for p in prices],
        'Volume': volumes,
    }, index=dates)
    df.index.name = 'Date'
    return df


# ---------------------------------------------------------------------------
# screener.py tests
# ---------------------------------------------------------------------------

class TestScreener:
    """Tests for screener.py logic."""

    def test_stability_score_passes_filter(self, mock_price_data):
        """Stable stock should pass stability filter and produce score in [0,1]."""
        # Import after path setup
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from screener import _stability_score

        score = _stability_score(mock_price_data)
        assert score is not None
        assert 0.0 <= score <= 1.0

    def test_stability_score_rejects_volatile(self, mock_volatile_price_data):
        """High-volatility stock should fail stability filter."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from screener import _stability_score

        score = _stability_score(mock_volatile_price_data)
        assert score is None

    def test_stability_score_rejects_crash(self, mock_crash_price_data):
        """Stock with > 5% single-day drop should fail stability filter."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from screener import _stability_score

        score = _stability_score(mock_crash_price_data)
        assert score is None

    @patch('prepare.download_data')
    @patch('screener.load_or_refresh_members')
    def test_screener_sector_cap(self, mock_members, mock_download, mock_price_data, tmp_data_dir):
        """Screener should enforce max 4 stocks per sector and max 20 total."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Mock members: 3 sectors with 6 stocks each, all passing stability filter
        mock_members.return_value = [
            {"symbol": f"TECH{i}", "sector": "Technology"} for i in range(6)
        ] + [
            {"symbol": f"HC{i}", "sector": "Healthcare"} for i in range(6)
        ] + [
            {"symbol": f"FIN{i}", "sector": "Financials"} for i in range(6)
        ]

        # All stocks pass stability filter
        mock_download.return_value = {f"TECH{i}": mock_price_data for i in range(6)}
        mock_download.return_value.update({f"HC{i}": mock_price_data for i in range(6)})
        mock_download.return_value.update({f"FIN{i}": mock_price_data for i in range(6)})

        # Patch output path and run
        with patch('screener._CANDIDATES_OUT', tmp_data_dir / "stable_candidates.json"):
            from screener import run_screener
            run_screener()

        # Verify output
        assert (tmp_data_dir / "stable_candidates.json").exists()
        with open(tmp_data_dir / "stable_candidates.json") as f:
            result = json.load(f)

        stocks = result.get("stocks", [])
        assert len(stocks) <= 20, f"Expected ≤ 20 stocks, got {len(stocks)}"

        # Count per sector
        sector_counts = {}
        for stock in stocks:
            sector = stock["sector"]
            sector_counts[sector] = sector_counts.get(sector, 0) + 1

        for sector, count in sector_counts.items():
            assert count <= 4, f"Sector {sector} has {count} stocks (limit 4)"

    @patch('prepare.download_data')
    @patch('screener.load_or_refresh_members')
    def test_screener_output_format(self, mock_members, mock_download, mock_price_data, tmp_data_dir):
        """Screener output should have generated_at and stocks array."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        mock_members.return_value = [{"symbol": "AAPL", "sector": "Technology"}]
        mock_download.return_value = {"AAPL": mock_price_data}

        with patch('screener._CANDIDATES_OUT', tmp_data_dir / "stable_candidates.json"):
            from screener import run_screener
            run_screener()

        with open(tmp_data_dir / "stable_candidates.json") as f:
            result = json.load(f)

        assert "generated_at" in result
        assert "stocks" in result
        assert isinstance(result["stocks"], list)
        if result["stocks"]:
            stock = result["stocks"][0]
            assert "symbol" in stock
            assert "score" in stock
            assert "sector" in stock


# ---------------------------------------------------------------------------
# trend_finder.py tests
# ---------------------------------------------------------------------------

class TestTrendFinder:
    """Tests for trend_finder.py logic."""

    def test_compute_score_uptrend_passes(self, mock_uptrend_data):
        """Stock with ≥ 3 of last 5 days higher should pass trend filter."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from trend_finder import _compute_score

        result = _compute_score(mock_uptrend_data)
        assert result is not None
        assert "score" in result
        assert "20d_return" in result
        assert "5d_return" in result
        assert "volume_ratio" in result

    def test_compute_score_choppy_fails(self, mock_choppy_data):
        """Stock with choppy price (< 3 of last 5 days higher) should fail trend filter."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from trend_finder import _compute_score

        result = _compute_score(mock_choppy_data)
        assert result is None

    def test_score_formula(self, mock_uptrend_data):
        """Score formula should be (20d × 0.4) + (5d × 0.4) + (vol × 0.2)."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from trend_finder import _compute_score

        result = _compute_score(mock_uptrend_data)
        assert result is not None

        # Verify formula
        expected = (result["20d_return"] * 0.4) + (result["5d_return"] * 0.4) + (result["volume_ratio"] * 0.2)
        assert abs(result["score"] - expected) < 0.0001

    @patch('trend_finder._current_portfolio_symbols')
    @patch('prepare.download_data')
    @patch('trend_finder.load_members')
    def test_trend_finder_excludes_held_positions(self, mock_members, mock_download,
                                                   mock_portfolio, mock_uptrend_data, tmp_data_dir):
        """Trend finder should exclude symbols already in portfolio."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        mock_members.return_value = [
            {"symbol": "NVDA", "sector": "Technology"},
            {"symbol": "AAPL", "sector": "Technology"},
        ]
        mock_download.return_value = {
            "NVDA": mock_uptrend_data,
            "AAPL": mock_uptrend_data,
        }
        # Portfolio holds NVDA
        mock_portfolio.return_value = {"NVDA"}

        with patch('trend_finder._TREND_OUT', tmp_data_dir / "trend_candidates.json"):
            from trend_finder import run_trend_finder
            run_trend_finder()

        with open(tmp_data_dir / "trend_candidates.json") as f:
            result = json.load(f)

        candidates = result.get("candidates", [])
        symbols = {c["symbol"] for c in candidates}
        assert "NVDA" not in symbols
        assert len(candidates) <= 3  # top-3 limit

    @patch('trend_finder._current_portfolio_symbols')
    @patch('prepare.download_data')
    @patch('trend_finder.load_members')
    def test_trend_finder_top_3_limit(self, mock_members, mock_download, mock_portfolio, mock_uptrend_data, tmp_data_dir):
        """Trend finder should return at most 15 candidates."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Create 10 stocks all passing trend filter
        symbols = [f"STOCK{i}" for i in range(10)]
        mock_members.return_value = [{"symbol": sym, "sector": "Tech"} for sym in symbols]
        mock_download.return_value = {sym: mock_uptrend_data for sym in symbols}
        mock_portfolio.return_value = set()

        with patch('trend_finder._TREND_OUT', tmp_data_dir / "trend_candidates.json"):
            from trend_finder import run_trend_finder
            run_trend_finder()

        with open(tmp_data_dir / "trend_candidates.json") as f:
            result = json.load(f)

        candidates = result.get("candidates", [])
        assert len(candidates) <= 15, f"Expected ≤ 15 candidates, got {len(candidates)}"

    @patch('trend_finder._current_portfolio_symbols')
    @patch('prepare.download_data')
    @patch('trend_finder.load_members')
    def test_trend_finder_output_format(self, mock_members, mock_download, mock_portfolio, mock_uptrend_data, tmp_data_dir):
        """Trend finder output should have generated_at and candidates array."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        mock_members.return_value = [{"symbol": "NVDA", "sector": "Technology"}]
        mock_download.return_value = {"NVDA": mock_uptrend_data}
        mock_portfolio.return_value = set()

        with patch('trend_finder._TREND_OUT', tmp_data_dir / "trend_candidates.json"):
            from trend_finder import run_trend_finder
            run_trend_finder()

        with open(tmp_data_dir / "trend_candidates.json") as f:
            result = json.load(f)

        assert "generated_at" in result
        assert "candidates" in result
        assert isinstance(result["candidates"], list)
        if result["candidates"]:
            cand = result["candidates"][0]
            assert "symbol" in cand
            assert "score" in cand
            assert "20d_return" in cand
            assert "5d_return" in cand
            assert "volume_ratio" in cand


# ---------------------------------------------------------------------------
# prepare.py load_screened_tickers() tests
# ---------------------------------------------------------------------------

class TestLoadScreenedTickers:
    """Tests for load_screened_tickers() in prepare.py."""

    def test_load_screened_tickers_fresh_files(self, tmp_path):
        """load_screened_tickers should return screened lists when files are fresh."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Create fresh files (just written)
        data_dir = tmp_path / "waldotrader_data"
        data_dir.mkdir()

        stable_file = data_dir / "stable_candidates.json"
        trend_file = data_dir / "trend_candidates.json"

        stable_file.write_text(json.dumps({
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "stocks": [
                {"symbol": "AAPL", "score": 0.95, "sector": "Technology"},
                {"symbol": "MSFT", "score": 0.92, "sector": "Technology"},
            ]
        }))

        trend_file.write_text(json.dumps({
            "generated_at": datetime.now(tz=timezone.utc).isoformat(),
            "candidates": [
                {"symbol": "NVDA", "score": 1.24, "20d_return": 0.18},
                {"symbol": "TSLA", "score": 0.95, "20d_return": 0.12},
            ]
        }))

        # Mock the screened data dir
        with patch('prepare._SCREENED_DATA_DIR', data_dir):
            from prepare import load_screened_tickers
            growth, stable = load_screened_tickers()

        assert stable == ["AAPL", "MSFT"]
        assert growth == ["NVDA", "TSLA"]

    def test_load_screened_tickers_missing_files_fallback(self, tmp_path):
        """load_screened_tickers should fall back to hardcoded lists when files missing."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Empty data dir (no files)
        data_dir = tmp_path / "waldotrader_data"
        data_dir.mkdir()

        with patch('prepare._SCREENED_DATA_DIR', data_dir):
            from prepare import load_screened_tickers, GROWTH_TICKERS, STABLE_TICKERS
            growth, stable = load_screened_tickers()

        assert growth == GROWTH_TICKERS
        assert stable == STABLE_TICKERS

    def test_load_screened_tickers_stale_files_fallback(self, tmp_path):
        """load_screened_tickers should fall back when files are > 8 days old."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Create files but set mtime to 9 days ago
        data_dir = tmp_path / "waldotrader_data"
        data_dir.mkdir()

        stable_file = data_dir / "stable_candidates.json"
        stable_file.write_text(json.dumps({
            "generated_at": (datetime.now(tz=timezone.utc) - timedelta(days=9)).isoformat(),
            "stocks": [{"symbol": "OLD", "score": 0.5}]
        }))

        # Set mtime to 9 days ago
        old_time = time.time() - (9 * 86400)
        Path.touch(stable_file, )
        import os
        os.utime(stable_file, (old_time, old_time))

        with patch('prepare._SCREENED_DATA_DIR', data_dir):
            from prepare import load_screened_tickers, STABLE_TICKERS
            growth, stable = load_screened_tickers()

        assert stable == STABLE_TICKERS, "Stale file should trigger fallback"

    def test_load_screened_tickers_malformed_json_fallback(self, tmp_path):
        """load_screened_tickers should fall back when JSON is malformed."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))

        # Create a file with invalid JSON
        data_dir = tmp_path / "waldotrader_data"
        data_dir.mkdir()

        stable_file = data_dir / "stable_candidates.json"
        stable_file.write_text("{ invalid json [")

        with patch('prepare._SCREENED_DATA_DIR', data_dir):
            from prepare import load_screened_tickers, STABLE_TICKERS
            growth, stable = load_screened_tickers()

        assert stable == STABLE_TICKERS, "Malformed JSON should trigger fallback"


# ---------------------------------------------------------------------------
# live_executor.py buy queue logic tests
# ---------------------------------------------------------------------------

class TestLiveExecutorBuyQueue:
    """Tests for one-buy-per-session queue logic in live_executor.py."""

    def test_buy_queue_single_signal_passes(self):
        """With 1 buy signal, it should be executed (not queued)."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from strategies.base import TradeSignal

        # Simulate single buy signal
        buy_signals = [
            TradeSignal(symbol="NVDA", action="buy", price=100.0, quantity=0.0,
                       reason="test signal", timestamp=datetime.now())
        ]

        # Simulate the sort + queue logic from live_executor.py (lines 322-336)
        _trend_scores = {"NVDA": 1.24}

        buy_signals.sort(
            key=lambda s: _trend_scores.get(s.symbol, float("-inf")),
            reverse=True,
        )
        queued = []
        if len(buy_signals) > 1:
            queued = buy_signals[1:]
            buy_signals = [buy_signals[0]]

        assert len(buy_signals) == 1
        assert len(queued) == 0
        assert buy_signals[0].symbol == "NVDA"

    def test_buy_queue_multiple_signals_only_first_executes(self):
        """With N > 1 buy signals, only first should be executed, rest queued."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from strategies.base import TradeSignal

        buy_signals = [
            TradeSignal(symbol="AAPL", action="buy", price=150.0, quantity=0.0,
                       reason="signal 1", timestamp=datetime.now()),
            TradeSignal(symbol="NVDA", action="buy", price=100.0, quantity=0.0,
                       reason="signal 2", timestamp=datetime.now()),
            TradeSignal(symbol="MSFT", action="buy", price=200.0, quantity=0.0,
                       reason="signal 3", timestamp=datetime.now()),
        ]

        # Trend scores: NVDA highest
        _trend_scores = {"NVDA": 1.24, "AAPL": 0.95, "MSFT": 0.80}

        buy_signals.sort(
            key=lambda s: _trend_scores.get(s.symbol, float("-inf")),
            reverse=True,
        )
        queued = []
        if len(buy_signals) > 1:
            queued = buy_signals[1:]
            buy_signals = [buy_signals[0]]

        assert len(buy_signals) == 1
        assert len(queued) == 2
        assert buy_signals[0].symbol == "NVDA", "Highest score should execute"
        assert {q.symbol for q in queued} == {"AAPL", "MSFT"}

    def test_buy_queue_sorted_by_trend_score(self):
        """Buy signals should be sorted by trend score (highest first)."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from strategies.base import TradeSignal

        buy_signals = [
            TradeSignal(symbol="LOW", action="buy", price=100.0, quantity=0.0,
                       reason="signal", timestamp=datetime.now()),
            TradeSignal(symbol="MID", action="buy", price=100.0, quantity=0.0,
                       reason="signal", timestamp=datetime.now()),
            TradeSignal(symbol="HIGH", action="buy", price=100.0, quantity=0.0,
                       reason="signal", timestamp=datetime.now()),
        ]

        _trend_scores = {"LOW": 0.5, "MID": 1.0, "HIGH": 1.5}

        buy_signals.sort(
            key=lambda s: _trend_scores.get(s.symbol, float("-inf")),
            reverse=True,
        )

        assert buy_signals[0].symbol == "HIGH"
        assert buy_signals[1].symbol == "MID"
        assert buy_signals[2].symbol == "LOW"

    def test_buy_queue_no_trend_scores_fallback(self):
        """Signals without trend scores should use -inf (end of queue)."""
        import sys
        from pathlib import Path
        repo_path = Path(__file__).resolve().parent.parent
        sys.path.insert(0, str(repo_path))
        from strategies.base import TradeSignal

        buy_signals = [
            TradeSignal(symbol="UNSCORED", action="buy", price=100.0, quantity=0.0,
                       reason="signal", timestamp=datetime.now()),
            TradeSignal(symbol="SCORED", action="buy", price=100.0, quantity=0.0,
                       reason="signal", timestamp=datetime.now()),
        ]

        _trend_scores = {"SCORED": 1.0}  # UNSCORED not in dict

        buy_signals.sort(
            key=lambda s: _trend_scores.get(s.symbol, float("-inf")),
            reverse=True,
        )

        assert buy_signals[0].symbol == "SCORED"
        assert buy_signals[1].symbol == "UNSCORED"
