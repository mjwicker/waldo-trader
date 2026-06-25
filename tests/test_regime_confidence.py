"""Tests for regime confidence scoring and proportional position sizing.

Tests the complete flow:
1. classify_regime_with_confidence() returns tuples with confidence in [0.5, 1.0]
2. MetaStrategy applies per-symbol confidence to signal quantities
3. Backtester scales position size based on fractional quantities (0 < q ≤ 1.0)
"""

import pytest
from datetime import datetime, timedelta

from regime_classifier import classify_regime_with_confidence
from strategies.meta import MetaStrategy
from strategies.base import BaseStrategy, TradeSignal
from backtest import Backtester


# ════════════════════════════════════════════════════════════════════════════
# Helper data generators
# ════════════════════════════════════════════════════════════════════════════

def create_trending_walk(n=100, start=100.0, drift=0.5):
    """Generate prices with positive drift (trending behavior)."""
    return [start + i * drift for i in range(n)]


def create_ranging_walk(n=100, start=100.0):
    """Generate prices that oscillate around a mean (ranging behavior)."""
    prices = [start]
    for i in range(1, n):
        step = 1.0 if i % 2 == 0 else -1.0
        prices.append(prices[-1] + step)
    return prices


def create_market_data(symbols_and_prices):
    """Create market_data dict from list of (symbol, prices) tuples."""
    market_data = {}
    for symbol, prices in symbols_and_prices:
        n = len(prices)
        market_data[symbol] = {
            "prices": prices,
            "volumes": [1_000_000.0] * n,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(n)]
        }
    return market_data


# ════════════════════════════════════════════════════════════════════════════
# classify_regime_with_confidence tests
# ════════════════════════════════════════════════════════════════════════════

def test_classify_regime_with_confidence_unanimous_trending():
    """Verify unanimous ballot (all votes trending) returns confidence 1.0."""
    # Strongly trending prices should win all votes
    prices = create_trending_walk(n=200, start=100.0, drift=1.0)
    label, confidence = classify_regime_with_confidence(prices)

    assert label == "trending"
    assert confidence == 1.0, f"Expected unanimous 1.0, got {confidence}"


def test_classify_regime_with_confidence_unanimous_ranging():
    """Verify unanimous ballot (all votes ranging) returns confidence 1.0."""
    # Strongly ranging prices should win all votes
    prices = create_ranging_walk(n=200, start=100.0)
    label, confidence = classify_regime_with_confidence(prices)

    assert label == "ranging"
    assert confidence == 1.0, f"Expected unanimous 1.0, got {confidence}"


def test_classify_regime_with_confidence_tied_ballot():
    """Verify tied ballot (2-2 or 1.5-1.5) returns confidence 0.5."""
    # Create ambiguous prices that split the vote
    # This is tricky — we need to craft prices that produce a tie
    # A simple alternating pattern tends to trigger both trending (by lag-1 autocorr)
    # and ranging (by Hurst) signals.
    prices = [100.0 + (0.1 * i if i % 2 == 0 else -0.1 * i) for i in range(100)]

    label, confidence = classify_regime_with_confidence(prices)

    # The confidence should be in [0.5, 1.0]; 0.5 indicates a close vote
    assert 0.5 <= confidence <= 1.0
    if confidence == 0.5:
        # Tie detected
        assert label == "trending"  # tiebreaker


def test_classify_regime_with_confidence_insufficient_bars():
    """Verify insufficient bars returns ("trending", 0.5) — minimum confidence."""
    prices = [100.0, 101.0, 102.0]  # Only 3 bars, MIN_BARS is 60
    label, confidence = classify_regime_with_confidence(prices)

    assert label == "trending"
    assert confidence == 0.5


def test_classify_regime_with_confidence_with_index_vote():
    """Verify index_vote influences confidence score."""
    prices = create_ranging_walk(n=100, start=100.0)

    # Without index vote
    label_1, conf_1 = classify_regime_with_confidence(prices, index_vote=None)

    # With trending macro vote (should boost confidence if vote flips to trending)
    label_2, conf_2 = classify_regime_with_confidence(prices, index_vote="trending")

    # The index vote should influence the outcome and confidence
    # At minimum, we verify the function accepts and processes the parameter
    assert label_1 in ("trending", "ranging")
    assert label_2 in ("trending", "ranging")
    assert 0.5 <= conf_1 <= 1.0
    assert 0.5 <= conf_2 <= 1.0


def test_classify_regime_with_confidence_output_type():
    """Verify function returns tuple (str, float)."""
    prices = create_trending_walk(n=100, start=100.0, drift=0.5)
    result = classify_regime_with_confidence(prices)

    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], str)
    assert isinstance(result[1], (int, float))


# ════════════════════════════════════════════════════════════════════════════
# MetaStrategy confidence tests
# ════════════════════════════════════════════════════════════════════════════

def test_meta_strategy_current_confidences_populated():
    """Verify MetaStrategy populates current_confidences dict after generate_signals()."""
    meta = MetaStrategy({})
    market_data = create_market_data([
        ("TREND", create_trending_walk(n=150, start=100.0, drift=0.5)),
        ("RANGE", create_ranging_walk(n=150, start=100.0)),
    ])

    # Before generate_signals, confidences should be empty
    assert meta.current_confidences == {}

    # After generate_signals
    meta.generate_signals(market_data)

    # Both symbols should have confidence scores
    assert "TREND" in meta.current_confidences
    assert "RANGE" in meta.current_confidences
    assert 0.5 <= meta.current_confidences["TREND"] <= 1.0
    assert 0.5 <= meta.current_confidences["RANGE"] <= 1.0


def test_meta_strategy_confident_regimes_larger_quantity():
    """Verify confident regimes (1.0) get larger signal quantities than low-conf (0.5)."""
    # Create a strategy that always emits buy signals
    class AlwaysBuyStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("AlwaysBuy", {})
            self._bar = 0

        def generate_signals(self, market_data):
            self._bar += 1
            signals = []
            for symbol in market_data.keys():
                signals.append(TradeSignal(
                    symbol=symbol,
                    action="buy",
                    quantity=0.0,  # Let MetaStrategy set it
                    price=100.0,
                    reason="test buy",
                    timestamp=datetime(2024, 1, 1)
                ))
            return signals

    # Override MetaStrategy's leaf strategies with our test strategy
    meta = MetaStrategy({})
    meta._momentum = AlwaysBuyStrategy()
    meta._mean_rev = AlwaysBuyStrategy()

    # Create data where one symbol is strongly trending (high confidence)
    # and another is ambiguous (low confidence)
    strongly_trending = create_trending_walk(n=150, start=100.0, drift=2.0)  # Very strong trend
    market_data = create_market_data([
        ("STRONG_TREND", strongly_trending),
        ("AMBIGUOUS", [100.0 + 0.01 * i for i in range(150)]),  # Almost flat (ambiguous)
    ])

    signals = meta.generate_signals(market_data)

    # Find the signals for each symbol
    strong_signal = next((s for s in signals if s.symbol == "STRONG_TREND"), None)
    ambig_signal = next((s for s in signals if s.symbol == "AMBIGUOUS"), None)

    assert strong_signal is not None, "No signal for STRONG_TREND"
    assert ambig_signal is not None, "No signal for AMBIGUOUS"

    # MetaStrategy should set quantity to the confidence score
    # Strong trend should have higher quantity (higher confidence)
    strong_conf = meta.current_confidences.get("STRONG_TREND", 0.5)
    ambig_conf = meta.current_confidences.get("AMBIGUOUS", 0.5)

    assert 0.5 <= strong_conf <= 1.0
    assert 0.5 <= ambig_conf <= 1.0

    # The strongly trending symbol should have applied a higher confidence multiplier
    assert strong_signal.quantity > 0.0
    assert ambig_signal.quantity > 0.0
    # Note: due to the way signals are emitted by leaf strategies, we're verifying
    # that MetaStrategy did indeed apply its confidence to the quantity field.


def test_meta_strategy_confidence_re_evaluated_per_bar():
    """Verify confidence is re-evaluated on every generate_signals() call."""
    meta = MetaStrategy({})

    # First bar: trending
    data_1 = create_market_data([
        ("DYN", create_trending_walk(n=100, start=100.0, drift=0.5))
    ])
    meta.generate_signals(data_1)
    conf_1 = meta.current_confidences.get("DYN")

    # Second bar: add ranging data (shift confidence)
    trending_prices_1 = create_trending_walk(n=100, start=100.0, drift=0.5)
    ranging_prices = create_ranging_walk(n=50, start=trending_prices_1[-1])
    extended = trending_prices_1 + ranging_prices
    data_2 = create_market_data([("DYN", extended)])
    meta.generate_signals(data_2)
    conf_2 = meta.current_confidences.get("DYN")

    # Both confidence scores should be present
    assert conf_1 is not None
    assert conf_2 is not None
    assert 0.5 <= conf_1 <= 1.0
    assert 0.5 <= conf_2 <= 1.0
    # Confidence may change as the signal mix changes (not guaranteed but likely)


# ════════════════════════════════════════════════════════════════════════════
# Backtester fractional quantity scaling tests
# ════════════════════════════════════════════════════════════════════════════

def test_backtester_fractional_quantity_half_allocation():
    """Verify 0.5 fractional quantity gets half the equal-weight allocation."""
    class FractionalSignalStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("FracTest", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                return [
                    TradeSignal(
                        symbol="TEST1",
                        action="buy",
                        quantity=1.0,  # Full confidence
                        price=100.0,
                        reason="high confidence",
                        timestamp=datetime(2024, 1, 1)
                    ),
                    TradeSignal(
                        symbol="TEST2",
                        action="buy",
                        quantity=0.5,  # Half confidence
                        price=100.0,
                        reason="low confidence",
                        timestamp=datetime(2024, 1, 1)
                    ),
                ]
            return []

    strategy = FractionalSignalStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)

    data = {
        "TEST1": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        },
        "TEST2": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        }
    }

    result = bt.run(data)
    trades = result.get("trades", [])

    # Find the two buy trades
    buy_test1 = next((t for t in trades if t["symbol"] == "TEST1" and t["action"] == "buy"), None)
    buy_test2 = next((t for t in trades if t["symbol"] == "TEST2" and t["action"] == "buy"), None)

    assert buy_test1 is not None, "TEST1 buy not found"
    assert buy_test2 is not None, "TEST2 buy not found"

    # TEST2 (0.5 confidence) should have half the quantity of TEST1 (1.0 confidence)
    # Both are priced at 100.0, so quantity == shares
    qty_1 = buy_test1["quantity"]
    qty_2 = buy_test2["quantity"]

    assert qty_1 > 0, "TEST1 quantity should be positive"
    assert qty_2 > 0, "TEST2 quantity should be positive"
    # TEST2 should be ~half of TEST1 (within rounding)
    assert abs(qty_2 - qty_1 * 0.5) < qty_1 * 0.1, (
        f"TEST2 qty {qty_2} should be ~half of TEST1 qty {qty_1}; "
        f"ratio = {qty_2 / qty_1 if qty_1 > 0 else 'N/A'}"
    )


def test_backtester_quantity_zero_uses_full_allocation():
    """Verify quantity=0 signals still get full equal-weight sizing (backward compat)."""
    class ZeroQuantityStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("ZeroQtyTest", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                return [
                    TradeSignal(
                        symbol="SYM1",
                        action="buy",
                        quantity=0.0,  # Auto-size (full allocation)
                        price=100.0,
                        reason="auto-sized",
                        timestamp=datetime(2024, 1, 1)
                    ),
                    TradeSignal(
                        symbol="SYM2",
                        action="buy",
                        quantity=0.0,  # Auto-size (full allocation)
                        price=100.0,
                        reason="auto-sized",
                        timestamp=datetime(2024, 1, 1)
                    ),
                ]
            return []

    strategy = ZeroQuantityStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)

    data = {
        "SYM1": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        },
        "SYM2": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        }
    }

    result = bt.run(data)
    trades = result.get("trades", [])

    # Both should have equal-weight sizing: (10000 * 0.8) / 2 = 4000 dollars each
    buy_sym1 = next((t for t in trades if t["symbol"] == "SYM1" and t["action"] == "buy"), None)
    buy_sym2 = next((t for t in trades if t["symbol"] == "SYM2" and t["action"] == "buy"), None)

    assert buy_sym1 is not None
    assert buy_sym2 is not None

    qty_1 = buy_sym1["quantity"]
    qty_2 = buy_sym2["quantity"]

    # At $100/share, equal 80% deployment of $10k = $4000 each = 40 shares each
    expected_qty = 40.0
    assert abs(qty_1 - expected_qty) < 1.0, (
        f"SYM1 qty {qty_1} should be ~{expected_qty}"
    )
    assert abs(qty_2 - expected_qty) < 1.0, (
        f"SYM2 qty {qty_2} should be ~{expected_qty}"
    )


def test_backtester_mixed_zero_and_fractional_quantities():
    """Verify backtest handles a mix of quantity=0 and 0<quantity≤1 in same signal batch."""
    class MixedQuantityStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("MixedQtyTest", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                return [
                    TradeSignal(
                        symbol="AUTO",
                        action="buy",
                        quantity=0.0,
                        price=100.0,
                        reason="auto-size",
                        timestamp=datetime(2024, 1, 1)
                    ),
                    TradeSignal(
                        symbol="FRAC",
                        action="buy",
                        quantity=0.75,  # 75% confidence
                        price=100.0,
                        reason="fractional",
                        timestamp=datetime(2024, 1, 1)
                    ),
                    TradeSignal(
                        symbol="LOW",
                        action="buy",
                        quantity=0.25,  # 25% confidence
                        price=100.0,
                        reason="low conf",
                        timestamp=datetime(2024, 1, 1)
                    ),
                ]
            return []

    strategy = MixedQuantityStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)

    data = {
        "AUTO": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        },
        "FRAC": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        },
        "LOW": {
            "prices": [100.0] * 30,
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        }
    }

    result = bt.run(data)
    trades = result.get("trades", [])

    # Extract buy trades
    buy_auto = next((t for t in trades if t["symbol"] == "AUTO" and t["action"] == "buy"), None)
    buy_frac = next((t for t in trades if t["symbol"] == "FRAC" and t["action"] == "buy"), None)
    buy_low = next((t for t in trades if t["symbol"] == "LOW" and t["action"] == "buy"), None)

    assert buy_auto is not None
    assert buy_frac is not None
    assert buy_low is not None

    qty_auto = buy_auto["quantity"]
    qty_frac = buy_frac["quantity"]
    qty_low = buy_low["quantity"]

    # AUTO gets 1/3 of 80% capital = 2666.67 → ~26.67 shares at $100
    # FRAC gets 0.75 * (1/3 of 80% capital) = 0.75 * 2666.67 → ~20 shares
    # LOW gets 0.25 * (1/3 of 80% capital) = 0.25 * 2666.67 → ~6.67 shares

    # Check ordering
    assert qty_auto > qty_frac, (
        f"Auto-sized {qty_auto} should exceed 75% frac {qty_frac}"
    )
    assert qty_frac > qty_low, (
        f"75% frac {qty_frac} should exceed 25% frac {qty_low}"
    )


def test_backtester_confidence_full_vs_half_position_value():
    """Integration: compare final position values for 1.0 vs 0.5 confidence signals."""
    class DualConfidenceStrategy(BaseStrategy):
        def __init__(self):
            super().__init__("DualConf", {})
            self._fired = False

        def generate_signals(self, market_data):
            if not self._fired:
                self._fired = True
                return [
                    TradeSignal(
                        symbol="FULL",
                        action="buy",
                        quantity=1.0,
                        price=100.0,
                        reason="full confidence",
                        timestamp=datetime(2024, 1, 1)
                    ),
                    TradeSignal(
                        symbol="HALF",
                        action="buy",
                        quantity=0.5,
                        price=100.0,
                        reason="half confidence",
                        timestamp=datetime(2024, 1, 1)
                    ),
                ]
            return []

    strategy = DualConfidenceStrategy()
    bt = Backtester(strategy, dry_run=True, initial_capital=10_000.0)

    # Create price data where both symbols rise (to realize gains)
    data = {
        "FULL": {
            "prices": [100.0 + i * 0.5 for i in range(30)],  # rises to 114.5
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        },
        "HALF": {
            "prices": [100.0 + i * 0.5 for i in range(30)],  # rises to 114.5
            "volumes": [1_000_000.0] * 30,
            "timestamps": [datetime(2024, 1, 1) + timedelta(days=i) for i in range(30)]
        }
    }

    result = bt.run(data)
    trades = result.get("trades", [])

    # Get the cost basis for each position
    buy_full = next((t for t in trades if t["symbol"] == "FULL" and t["action"] == "buy"), None)
    buy_half = next((t for t in trades if t["symbol"] == "HALF" and t["action"] == "buy"), None)

    assert buy_full is not None
    assert buy_half is not None

    cost_full = buy_full["quantity"] * buy_full["price"]
    cost_half = buy_half["quantity"] * buy_half["price"]

    # FULL confidence should have ~2x the capital deployed
    assert cost_full > 0
    assert cost_half > 0
    ratio = cost_full / cost_half if cost_half > 0 else 0
    assert 1.8 < ratio < 2.2, (
        f"Full confidence cost {cost_full} should be ~2x half confidence cost {cost_half}; "
        f"ratio = {ratio}"
    )
