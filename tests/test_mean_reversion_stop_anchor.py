"""T-TRADER-STOP-ANCHOR-1: trough-anchored stop behind ``stop_mode``.

Covers the approved task's clause (7):
- default-mode regression (stop_mode="entry" keeps the original stop exactly)
- anchor on a fixture series ("recent" versus "lowest", the 378-bar lookback)
- no-lookahead (prices after bar t cannot change the anchor or stop on bar t)
- break rule (a close under the anchor voids it; a new recovered trough replaces it)
- floor (the effective stop is never below entry x (1 - max_loss))
- fallback (no anchor means the entry-based stop)

R, H and x are harness-owned grid values; tests pass explicit numbers so the
expected values below do not depend on the placeholder defaults.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import pytest

from strategies.base import PrefixView
from strategies.mean_reversion import (
    DEFAULT_MAX_LOSS_PCT,
    MeanReversionStrategy,
    recovered_trough_anchor,
)

SYMBOL = "TEST"
R10 = {"recovery_pct": 10.0, "recovery_bars": 5}


def _base(n: int) -> list[float]:
    """Mildly oscillating series near 100 (a flat series has MACD hist 0.0 and is skipped)."""
    return [100.0 + (i % 3) * 0.05 for i in range(n)]


def _dip_series(total: int, trough_at: int = 30, trough: float = 80.0) -> list[float]:
    """Base series with one dip at ``trough_at``: trough 80, recovered by the very next bar."""
    prices = _base(total)
    prices[trough_at] = trough
    return prices


def _market_data(prices, entry_price: float) -> dict:
    return {
        SYMBOL: {
            "prices": prices,
            "volumes": [1_000_000.0] * len(prices),
            "bar_time": datetime(2024, 1, 1),
            "entry_price": entry_price,
        }
    }


def _held(**overrides) -> MeanReversionStrategy:
    cfg = {
        "take_profit_percent": 80.0,
        "trough_recovery_pct": 10.0,
        "trough_recovery_bars": 5,
        "trough_stop_buffer_pct": 3.0,
    }
    cfg.update(overrides)
    strat = MeanReversionStrategy(cfg)
    strat.current_positions[SYMBOL] = 10.0
    return strat


def _run_held(strat: MeanReversionStrategy, prices, entry: float):
    # RSI and bands are patched to neutral values so only the stop chain decides.
    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(60.0, 100.0, 200.0)):
        return strat.generate_signals(_market_data(prices, entry))


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_defaults_keep_entry_mode_and_reject_unknown_values():
    strat = MeanReversionStrategy({})
    assert strat.stop_mode == "entry"
    assert strat.trough_anchor == "recent"
    assert strat.max_loss_pct == DEFAULT_MAX_LOSS_PCT == 25.0
    with pytest.raises(ValueError, match="stop_mode"):
        MeanReversionStrategy({"stop_mode": "atr"})
    with pytest.raises(ValueError, match="trough_anchor"):
        MeanReversionStrategy({"trough_anchor": "oldest"})
    with pytest.raises(ValueError, match="trough_recovery_bars"):
        MeanReversionStrategy({"trough_recovery_bars": 0})


# ---------------------------------------------------------------------------
# Default-mode regression
# ---------------------------------------------------------------------------


def test_default_mode_stop_is_the_original_entry_stop():
    """A trough anchor sits in the history (80, recovered) but entry mode ignores it:
    94 is 6% under entry 100, so the 5% stop fires with the original reason text."""
    prices = _dip_series(60)
    prices[-1] = 94.0
    for strat in (MeanReversionStrategy({"take_profit_percent": 80.0}),
                  MeanReversionStrategy({"take_profit_percent": 80.0, "stop_mode": "entry"})):
        strat.current_positions[SYMBOL] = 10.0
        signals = _run_held(strat, prices, entry=100.0)
        assert [(s.action, s.reason) for s in signals] == [("sell", "Stop loss triggered")]


def test_default_mode_shallow_dip_does_not_stop_out():
    prices = _dip_series(60)
    prices[-1] = 96.0  # 4% under entry, inside the 5% stop
    strat = MeanReversionStrategy({"take_profit_percent": 80.0})
    strat.current_positions[SYMBOL] = 10.0
    assert _run_held(strat, prices, entry=100.0) == []


def test_entry_mode_stop_price_has_no_note_and_matches_formula():
    strat = MeanReversionStrategy({"stop_loss_percent": 7.0})
    assert strat._stop_price(_base(60), 200.0) == (200.0 * (1 - 7.0 / 100), None)


# ---------------------------------------------------------------------------
# Anchor on a fixture series
# ---------------------------------------------------------------------------


def test_anchor_is_the_recovered_trough_close():
    # Trough 80 at bar 30, back near 100 from bar 31. Confirmed at bar 40 (k + 10).
    prices = _dip_series(80)
    assert recovered_trough_anchor(prices, "recent", **R10) == 80.0


def test_anchor_waits_for_the_trough_to_be_confirmed():
    prices = _dip_series(80)
    assert recovered_trough_anchor(prices[:41], "recent", **R10) == 80.0  # bar 40 = k + 10
    assert recovered_trough_anchor(prices[:40], "recent", **R10) is None  # bar 39: one bar short


def test_recent_and_lowest_pick_different_troughs():
    # Two recovered troughs: 80 at bar 30, then 90 at bar 70.
    prices = _dip_series(101)
    prices[70] = 90.0
    assert recovered_trough_anchor(prices, "recent", **R10) == 90.0
    assert recovered_trough_anchor(prices, "lowest", **R10) == 80.0


def test_unrecovered_trough_does_not_anchor():
    # Bounce is only 5% (80 -> 84), under the 10% recovery threshold (88).
    prices = _base(30) + [80.0] + [84.0] * 40
    assert recovered_trough_anchor(prices, "recent", **R10) is None


def test_recovery_must_hold_for_h_bars():
    # Three closes at 100 (>= 88), then back to 85 (< 88). The lone dip stays above 80.
    prices = _base(30) + [80.0] + [100.0] * 3 + [85.0] * 20
    assert recovered_trough_anchor(prices, "recent", recovery_pct=10.0, recovery_bars=5) is None
    assert recovered_trough_anchor(prices, "recent", recovery_pct=10.0, recovery_bars=3) == 80.0


def test_lookback_window_is_378_bars():
    # Trough at bar 30. On bar t the trough is eligible while t - 30 < 378.
    prices = _dip_series(30 + 378 + 5)
    assert recovered_trough_anchor(prices[:30 + 378], "recent", **R10) == 80.0   # t - k = 377
    assert recovered_trough_anchor(prices[:30 + 378 + 1], "recent", **R10) is None  # t - k = 378


# ---------------------------------------------------------------------------
# No lookahead
# ---------------------------------------------------------------------------


def test_prices_after_bar_t_cannot_change_the_anchor():
    t = 60
    actual = _dip_series(120)
    actual[70] = 90.0  # a later trough that is not yet confirmed at t
    altered = actual[:t + 1] + [1.0] * (len(actual) - t - 1)
    for mode in ("recent", "lowest"):
        a = recovered_trough_anchor(actual[:t + 1], mode, **R10)
        assert a == recovered_trough_anchor(altered[:t + 1], mode, **R10) == 80.0
    # Sanity: the altered tail really is different data from bar t + 1 on.
    assert altered[t + 1:] != actual[t + 1:]


def test_stop_price_through_prefix_view_ignores_future_bars():
    t = 60
    actual = _dip_series(120)
    altered = actual[:t + 1] + [1.0] * (len(actual) - t - 1)
    strat = _held(stop_mode="trough")
    assert (
        strat._stop_price(PrefixView(actual, t + 1), 100.0)
        == strat._stop_price(PrefixView(altered, t + 1), 100.0)
    )
    price, note = strat._stop_price(PrefixView(actual, t + 1), 100.0)
    assert price == pytest.approx(80.0 * 0.97)
    assert note is not None and "trough anchor 80.00" in note


# ---------------------------------------------------------------------------
# Break rule
# ---------------------------------------------------------------------------


def _break_series() -> list[float]:
    # Anchor 80 (bar 30); bar 51 closes at 79, under the anchor; 100s after.
    prices = _dip_series(100)
    prices[51] = 79.0
    return prices


def test_close_below_anchor_voids_it_from_the_next_bar():
    prices = _break_series()
    # Bar 51 itself is still judged against the standing anchor.
    assert recovered_trough_anchor(prices[:52], "recent", **R10) == 80.0
    # Bar 52 sees the 79 close and the anchor is void (79 is not yet confirmed or recovered).
    assert recovered_trough_anchor(prices[:53], "recent", **R10) is None


def test_voided_anchor_stays_void_until_a_new_trough_recovers():
    prices = _break_series()
    assert recovered_trough_anchor(prices[:61], "recent", **R10) is None  # bar 60: 79 not confirmed
    # Bar 61 = 51 + 10 confirms the 79 trough, which recovered at bar 56.
    assert recovered_trough_anchor(prices[:62], "recent", **R10) == 79.0
    # "lowest" does not resurrect the voided 80 either.
    assert recovered_trough_anchor(prices[:62], "lowest", **R10) == 79.0


def test_stop_falls_back_to_entry_stop_after_break():
    prices = _break_series()
    strat = _held(stop_mode="trough")
    before = strat._stop_price(prices[:52], 100.0)
    after = strat._stop_price(prices[:53], 100.0)
    assert before[0] == pytest.approx(80.0 * 0.97)
    assert after == (95.0, "no trough anchor, entry-based")


def test_anchored_stop_fires_on_a_gap_down_through_it():
    # Entry 70 so the entry stop (66.5) would not fire at 77; anchor stop is 80 * 0.97 = 77.6.
    prices = _dip_series(50) + [77.0]
    trough = _run_held(_held(stop_mode="trough"), prices, entry=70.0)
    assert [s.action for s in trough] == ["sell"]
    assert trough[0].quantity == 10.0
    assert trough[0].reason.startswith("Stop loss triggered (trough anchor 80.00")

    entry_mode = _run_held(_held(), prices, entry=70.0)
    assert all("Stop loss" not in s.reason for s in entry_mode)


# ---------------------------------------------------------------------------
# Floor
# ---------------------------------------------------------------------------


def test_stop_is_never_below_the_max_loss_floor():
    prices = _dip_series(80)
    # Anchored stop 77.6 is above the default floor 75, so it stands.
    assert _held(stop_mode="trough")._stop_price(prices, 100.0)[0] == pytest.approx(77.6)
    # With max_loss 10% the floor is 90, which lifts the stop.
    price, note = _held(stop_mode="trough", max_loss_pct=10.0)._stop_price(prices, 100.0)
    assert price == pytest.approx(90.0)
    assert note is not None and "floored at max_loss" in note


def test_floor_also_lifts_an_over_wide_entry_stop():
    strat = MeanReversionStrategy({"stop_mode": "trough", "stop_loss_percent": 30.0})
    price, note = strat._stop_price(_base(60), 100.0)  # no trough: entry stop 70, floor 75
    assert price == pytest.approx(75.0)
    assert note == "no trough anchor, entry-based"


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


def test_no_anchor_falls_back_to_entry_stop():
    strat = _held(stop_mode="trough")
    assert strat._stop_price(_base(60), 100.0) == (95.0, "no trough anchor, entry-based")
    assert recovered_trough_anchor(_base(15), "recent", **R10) is None  # shorter than the +-10 window


def test_fallback_stop_fires_at_the_entry_level_in_trough_mode():
    flat = _base(59)
    fires = _run_held(_held(stop_mode="trough"), flat + [94.0], entry=100.0)
    assert [(s.action, s.reason) for s in fires] == [
        ("sell", "Stop loss triggered (no trough anchor, entry-based)")
    ]
    assert _run_held(_held(stop_mode="trough"), flat + [96.0], entry=100.0) == []
