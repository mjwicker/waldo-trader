"""TR-MEANREV-SCALE-1 — per-stock scaling buys/sells in MeanReversionStrategy.

Covers:
- First-entry behavior unchanged (regression guard)
- Scale-in triggers correctly and updates weighted state
- Scale-in respects the max_scales cap
- Scale-out triggers a partial exit without resetting scaling state
- Full exit (RSI overbought, price > upper band, take-profit, stop-loss) resets
  all per-symbol scaling state
- research_loop.py: new keys recognized in _RECOGNIZED_KEYS, threaded through
  _build_strategy_instance, and clamped by _mutate_variant

T-TRADER-SCALEIN-LADDER-1 (bottom of file): scale_in_mode "fixed"/"percentile",
percentile drawdown depths on a fixture, no-lookahead, and the
max_position_slots cap.
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import patch

import pytest

from research_loop import _RECOGNIZED_KEYS, ResearchLoop, _build_strategy_instance
from strategies.base import PrefixView
from strategies.mean_reversion import MeanReversionStrategy, percentile_drawdown_depths

SYMBOL = "TEST"


def _flat_prices(n: int = 60, base: float = 100.0, last: float | None = None) -> list[float]:
    """Mildly oscillating price series (avoids the MACD-hist == 0.0 skip that
    a perfectly flat series would hit), ending in `last` if given."""
    prices = [base + (i % 3) * 0.05 for i in range(n - 1)]
    prices.append(last if last is not None else prices[-1])
    return prices


def _market_data(prices: list[float], entry_price: float | None = None) -> dict:
    data: dict = {"prices": prices, "volumes": [1_000_000.0] * len(prices), "bar_time": datetime(2024, 1, 1)}
    if entry_price is not None:
        data["entry_price"] = entry_price
    return {SYMBOL: data}


# ---------------------------------------------------------------------------
# 1. First-entry behavior unchanged (regression guard)
# ---------------------------------------------------------------------------


def test_first_entry_unchanged_when_no_scaling_occurred():
    """The existing RSI+BB oversold entry still fires exactly as before —
    quantity=0.0 sizing hint, 'Oversold' reason — for a fresh symbol, and
    scaling state is initialised (not left stale) on that first entry."""
    strat = MeanReversionStrategy({"rsi_period": 14, "rsi_oversold": 30})
    # Flat for 54 bars (keeps the 20-bar SMA/std near 100), then a sharp
    # 6-bar drop to 70 — a pure linear downtrend instead pulls the rolling
    # Bollinger band down with it and never gets "near" the lower band.
    prices = [100.0 + (i % 3) * 0.1 for i in range(54)] + [95, 90, 85, 80, 75, 70]
    market_data = {SYMBOL: {"prices": prices, "volumes": [1_000_000.0] * 60}}

    signals = strat.generate_signals(market_data)

    assert len(signals) == 1
    sig = signals[0]
    assert sig.action == "buy"
    assert sig.quantity == 0.0
    assert sig.reason.startswith("Oversold")
    assert strat._scale_count[SYMBOL] == 0
    assert SYMBOL not in strat._cost_basis


# ---------------------------------------------------------------------------
# 2 & 3. Scale-in triggers + respects the max_scales cap
# ---------------------------------------------------------------------------


def test_scale_in_triggers_and_updates_state():
    strat = MeanReversionStrategy({
        "stop_loss_percent": 50.0,  # wide — must not fire in this test
        "take_profit_percent": 50.0,
        "trailing_stop_pct": 0.0,  # disabled so it can't shadow scale-in
        "scale_in_pct": 5.0,
        "scale_in_fraction": 0.3,
        "max_scales": 3,
    })
    strat.current_positions[SYMBOL] = 10.0
    prices = _flat_prices(last=94.0)  # 6% below cost basis of 100
    market_data = _market_data(prices, entry_price=100.0)

    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, 120.0)):
        signals = strat.generate_signals(market_data)

    assert len(signals) == 1
    sig = signals[0]
    assert sig.action == "buy"
    assert sig.quantity == pytest.approx(0.3)
    assert "Scale-in" in sig.reason
    assert strat._scale_count[SYMBOL] == 1
    assert strat._cost_basis[SYMBOL] == 100.0


def test_scale_in_respects_max_scales_cap():
    strat = MeanReversionStrategy({
        "stop_loss_percent": 50.0,
        "take_profit_percent": 50.0,
        "trailing_stop_pct": 0.0,
        "scale_in_pct": 5.0,
        "max_scales": 2,
    })
    strat.current_positions[SYMBOL] = 10.0
    strat._scale_count[SYMBOL] = 2  # already at the cap
    prices = _flat_prices(last=80.0)  # well below cost basis — would trigger otherwise
    market_data = _market_data(prices, entry_price=100.0)

    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(60.0, 100.0, 120.0)):
        signals = strat.generate_signals(market_data)

    assert signals == []
    assert strat._scale_count[SYMBOL] == 2  # unchanged


# ---------------------------------------------------------------------------
# 4. Scale-out triggers a partial exit, leaves scaling state intact
# ---------------------------------------------------------------------------


def test_scale_out_triggers_partial_exit():
    strat = MeanReversionStrategy({
        "stop_loss_percent": 50.0,
        "take_profit_percent": 50.0,
        "trailing_stop_pct": 0.0,
        "scale_out_pct": 5.0,
        "scale_out_fraction": 0.5,
    })
    strat.current_positions[SYMBOL] = 10.0
    strat._scale_count[SYMBOL] = 1
    prices = _flat_prices(last=106.0)  # 6% above cost basis of 100
    market_data = _market_data(prices, entry_price=100.0)

    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, 200.0)):
        signals = strat.generate_signals(market_data)

    assert len(signals) == 1
    sig = signals[0]
    assert sig.action == "sell"
    assert sig.quantity == pytest.approx(5.0)  # 10 * 0.5
    assert "Scale-out" in sig.reason
    # Partial exit — scaling state stays intact, only a full exit resets it
    assert strat._cost_basis[SYMBOL] == 100.0
    assert strat._scale_count[SYMBOL] == 1


# ---------------------------------------------------------------------------
# 5. Full exit resets all per-symbol scaling state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rsi_val,bb_upper,expected_fragment", [
    (85.0, 200.0, "RSI"),
    (50.0, 90.0, "upper band"),
])
def test_full_exit_resets_scaling_state(rsi_val, bb_upper, expected_fragment):
    strat = MeanReversionStrategy({
        "stop_loss_percent": 50.0,
        "take_profit_percent": 50.0,
        "trailing_stop_pct": 0.0,
        "rsi_overbought": 70.0,
    })
    strat.current_positions[SYMBOL] = 10.0
    strat._cost_basis[SYMBOL] = 100.0
    strat._scale_count[SYMBOL] = 2
    strat._peak_since_entry[SYMBOL] = 110.0
    strat._position_peaks[SYMBOL] = 110.0
    prices = _flat_prices(last=101.0)
    market_data = _market_data(prices, entry_price=100.0)

    with patch.object(strat, "_compute_rsi", return_value=rsi_val), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, bb_upper)):
        signals = strat.generate_signals(market_data)

    assert len(signals) == 1
    sig = signals[0]
    assert sig.action == "sell"
    assert sig.quantity == 10.0
    assert expected_fragment in sig.reason
    assert SYMBOL not in strat._cost_basis
    assert SYMBOL not in strat._scale_count
    assert SYMBOL not in strat._peak_since_entry
    assert SYMBOL not in strat._position_peaks


def test_take_profit_full_exit_still_resets_scaling_state():
    """The existing take-profit exit path also clears the new scaling state."""
    strat = MeanReversionStrategy({
        "take_profit_percent": 5.0,
        "stop_loss_percent": 50.0,
        "trailing_stop_pct": 0.0,
        "rsi_overbought": 70.0,
    })
    strat.current_positions[SYMBOL] = 10.0
    strat._cost_basis[SYMBOL] = 100.0
    strat._scale_count[SYMBOL] = 1
    prices = _flat_prices(last=106.0)
    market_data = _market_data(prices, entry_price=100.0)

    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, 200.0)):
        signals = strat.generate_signals(market_data)

    assert len(signals) == 1
    assert signals[0].reason == "Take profit reached"
    assert SYMBOL not in strat._cost_basis
    assert SYMBOL not in strat._scale_count


# ---------------------------------------------------------------------------
# 6. research_loop.py wiring: recognized keys, instance building, clamps
# ---------------------------------------------------------------------------


def test_new_keys_recognized():
    recognized = _RECOGNIZED_KEYS["mean_reversion"]
    for key in (
        "scale_in_pct", "scale_in_fraction", "max_scales",
        "scale_out_pct", "scale_out_fraction",
    ):
        assert key in recognized


def test_build_strategy_instance_threads_new_params():
    variant_config = {
        "strategy": "mean_reversion",
        "changes": {
            "scale_in_pct": 7.0,
            "scale_in_fraction": 0.4,
            "max_scales": 4,
            "scale_out_pct": 6.0,
            "scale_out_fraction": 0.75,
        },
    }
    strat = _build_strategy_instance(variant_config)
    assert isinstance(strat, MeanReversionStrategy)
    assert strat.scale_in_pct == 7.0
    assert strat.scale_in_fraction == 0.4
    assert strat.max_scales == 4
    assert strat.scale_out_pct == 6.0
    assert strat.scale_out_fraction == 0.75


def test_build_strategy_instance_defaults_when_unset():
    variant_config = {"strategy": "mean_reversion", "changes": {}}
    strat = _build_strategy_instance(variant_config)
    assert strat.scale_in_pct == 5.0
    assert strat.scale_in_fraction == 0.3
    assert strat.max_scales == 3
    assert strat.scale_out_pct == 5.0
    assert strat.scale_out_fraction == 0.5


@pytest.mark.parametrize("key,too_low,too_high,floor,ceiling", [
    ("scale_in_pct", 0.1, 50.0, 1.0, 10.0),
    ("scale_in_fraction", 0.01, 5.0, 0.1, 0.5),
    ("max_scales", 0, 20, 1, 5),
    ("scale_out_pct", 0.1, 50.0, 1.0, 10.0),
    ("scale_out_fraction", 0.01, 5.0, 0.25, 1.0),
])
def test_mutate_variant_clamps_new_params(tmp_path, key, too_low, too_high, floor, ceiling):
    loop = ResearchLoop(strategy_name="mean_reversion", runs=2, output_dir=tmp_path)

    variant = {"name": "test_scaling", "strategy": "mean_reversion", "changes": {key: too_low}}
    mutated = loop._mutate_variant(variant, iteration=2, variant_idx=0,
                                    champion_params=None, mode="exploit")
    assert floor <= mutated["changes"][key] <= ceiling

    variant = {"name": "test_scaling", "strategy": "mean_reversion", "changes": {key: too_high}}
    mutated = loop._mutate_variant(variant, iteration=2, variant_idx=0,
                                    champion_params=None, mode="exploit")
    assert floor <= mutated["changes"][key] <= ceiling


# ---------------------------------------------------------------------------
# T-TRADER-SCALEIN-FIX-1: scale-in must be reachable with the DEFAULT trailing
# stop, and its size must be a fraction of the base allocation.
#
# These tests deliberately leave trailing_stop_pct at its default. The older
# scale-in tests above set it to 0.0, which hid the bug: trail_trigger is
# peak - pct*(peak - entry), always >= entry, so any price under cost basis
# fired the trailing trim and the scale-in branch was never reached.
# ---------------------------------------------------------------------------


def _held_strategy(**overrides) -> MeanReversionStrategy:
    # stop_loss_percent must exceed scale_in_pct or the stop-loss exit (checked
    # first) preempts scale-in; the defaults are both 5.0, which is a separate
    # reachability limit this fix does not retune.
    cfg = {
        "stop_loss_percent": 10.0,
        "take_profit_percent": 50.0,
        "scale_in_pct": 5.0,
        "scale_in_fraction": 0.3,
        "max_scales": 3,
    }
    cfg.update(overrides)
    strat = MeanReversionStrategy(cfg)
    strat.current_positions[SYMBOL] = 10.0
    return strat


def _run_held(strat: MeanReversionStrategy, last: float, entry: float = 100.0):
    market_data = _market_data(_flat_prices(last=last), entry_price=entry)
    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, 120.0)):
        return strat.generate_signals(market_data)


def test_default_trailing_stop_is_on():
    """Guard for the tests below: they only prove the fix if the trailing stop
    is actually armed at its default (the code default, not a test override)."""
    assert MeanReversionStrategy({}).trailing_stop_pct == 5.0


def test_scale_in_fires_with_default_trailing_stop():
    strat = _held_strategy()  # trailing_stop_pct left at the default
    signals = _run_held(strat, last=94.0)  # 6% below cost basis

    assert [s.action for s in signals] == ["buy"]
    assert "Scale-in" in signals[0].reason
    assert signals[0].quantity == pytest.approx(0.3)
    assert strat._scale_count[SYMBOL] == 1


def test_scale_in_beats_trailing_trim_after_a_prior_gain():
    """A position that once traded above entry has peak > entry, so the trail
    would trim on any price under it. A scale-in-depth dip must still scale in."""
    strat = _held_strategy()
    strat._position_peaks[SYMBOL] = 108.0

    signals = _run_held(strat, last=94.0)

    assert [s.action for s in signals] == ["buy"]
    assert "Scale-in" in signals[0].reason


def test_shallow_dip_below_cost_basis_does_not_trim_never_profitable_position():
    """Peak == entry means there is no gain to protect, so a dip shallower than
    scale_in_pct produces no signal (previously: a Trailing stop trim)."""
    strat = _held_strategy()

    signals = _run_held(strat, last=98.0)

    assert signals == []


def test_trailing_stop_still_trims_a_retrace_from_a_real_gain():
    """The trail is unchanged for its real job: price rose to 120, fell back
    below peak - 5% of the gain (119), but is above the scale-in depth and below the scale-out line."""
    strat = _held_strategy(take_profit_percent=80.0)  # price 104 < scale-out line (105)
    strat._position_peaks[SYMBOL] = 120.0

    signals = _run_held(strat, last=104.0)

    assert [s.action for s in signals] == ["sell"]
    assert signals[0].reason == "Trailing stop trim"


class _ScaleInHarness(MeanReversionStrategy):
    """Real MeanReversionStrategy exit/scale logic, plus a scripted first entry.

    Indexed series are switched off so the patched RSI/band helpers are used,
    and the oversold entry is replaced by a plain quantity-0 buy at bar 50 (the
    strategy skips symbols with under 50 bars of history) so
    the Backtester sizes the base position the way it does for real entries.
    """

    supports_indexed_series = False

    def generate_signals(self, market_data):
        data = market_data[SYMBOL]
        if self.current_positions.get(SYMBOL, 0.0) <= 0:
            if len(data["prices"]) == 50:
                self.current_positions[SYMBOL] = 0.0
                from strategies.base import TradeSignal
                return [TradeSignal(
                    symbol=SYMBOL, action="buy", quantity=0.0,
                    price=data["prices"][-1], reason="scripted entry",
                    timestamp=data["bar_time"],
                )]
            return []
        with patch.object(self, "_compute_rsi", return_value=50.0), \
             patch.object(self, "_compute_bands", return_value=(80.0, 100.0, 120.0)):
            return super().generate_signals(market_data)


def test_scale_in_buy_is_fraction_of_base_allocation_in_backtester():
    """End to end through Backtester.run(): default trailing stop, price drops
    6% below the entry fill, and the scale-in buy is scale_in_fraction of the
    per-signal base allocation in shares-worth, not 0.3 shares."""
    from datetime import timedelta

    from backtest import Backtester

    capital = 10_000.0
    reserve = 0.20
    strat = _ScaleInHarness({
        "stop_loss_percent": 10.0,
        "take_profit_percent": 50.0,
        "scale_in_pct": 5.0,
        "scale_in_fraction": 0.3,
        "max_scales": 3,
    })
    assert strat.trailing_stop_pct == 5.0

    prices = [100.0] * 53 + [94.0] * 3
    start = datetime(2024, 1, 2)
    timestamps = []
    d = start
    while len(timestamps) < len(prices):
        if d.weekday() < 5:
            timestamps.append(d)
        d += timedelta(days=1)

    bt = Backtester(strat, initial_capital=capital, reserve_pct=reserve)
    result = bt.run({SYMBOL: {
        "prices": prices,
        "volumes": [1_000_000.0] * len(prices),
        "timestamps": timestamps,
    }})

    buys = [t for t in result["trades"] if t["action"] == "buy"]
    assert len(buys) >= 2, f"expected entry plus scale-in, got {buys}"
    entry_buy, scale_buy = buys[0], buys[1]
    assert "Scale-in" in scale_buy["reason"]

    entry_alloc = capital * (1 - reserve)
    assert entry_buy["quantity"] == pytest.approx(entry_alloc / 100.0)

    cash_before_scale = capital - entry_buy["quantity"] * 100.0
    base_alloc = cash_before_scale * (1 - reserve)
    assert scale_buy["quantity"] == pytest.approx(0.3 * base_alloc / 94.0)
    assert scale_buy["quantity"] > 0.3  # not 0.3 shares


# ---------------------------------------------------------------------------
# T-TRADER-SCALEIN-LADDER-1: scale-in ladder modes and the slot cap
# ---------------------------------------------------------------------------

_PATCH_DEPTHS = "strategies.mean_reversion.percentile_drawdown_depths"


def _dippy_prices(n: int = 99, last: float = 96.5) -> list[float]:
    """100.0 with a dip to 97.0 every fifth bar, then `last` as the current bar.

    Once the 20-bar window is full, every dip is a 3.0% fall from a 100.0
    high, so all three percentile depths equal 3.0 exactly.
    """
    prices = [97.0 if i % 5 == 0 else 100.0 for i in range(n)]
    prices.append(last)
    return prices


def _run_prices(strat: MeanReversionStrategy, prices: list[float], entry: float = 100.0):
    with patch.object(strat, "_compute_rsi", return_value=50.0), \
         patch.object(strat, "_compute_bands", return_value=(80.0, 100.0, 120.0)):
        return strat.generate_signals(_market_data(prices, entry_price=entry))


def test_scale_in_mode_defaults_to_fixed_and_rejects_unknown_values():
    strat = MeanReversionStrategy({})
    assert strat.scale_in_mode == "fixed"
    assert strat.max_position_slots == 2.0
    with pytest.raises(ValueError, match="scale_in_mode"):
        MeanReversionStrategy({"scale_in_mode": "median"})


@pytest.mark.parametrize(
    "last,expect_buy",
    [(100.0, False), (96.0, False), (94.0, True), (91.0, True)],
)
def test_default_mode_decisions_match_original_fixed_rule(last, expect_buy):
    """Default (and explicit "fixed") scale in exactly when price is more than
    scale_in_pct (5%) under cost basis, the pre-ladder rule."""
    default = _held_strategy()
    explicit = _held_strategy(scale_in_mode="fixed")
    sig_default = _run_held(default, last)
    sig_explicit = _run_held(explicit, last)

    assert [(s.action, s.quantity, s.reason) for s in sig_default] == [
        (s.action, s.quantity, s.reason) for s in sig_explicit
    ]
    assert (len(sig_default) == 1 and sig_default[0].action == "buy") is expect_buy
    if expect_buy:
        assert "-5.0%" in sig_default[0].reason


def test_percentile_depths_on_fixture():
    """window=3 over this series gives positive drawdowns of 20% (at 80) and
    10% (at 90 in the last bar); linear-interpolated quartiles of [10, 20] are
    12.5, 15.0, 17.5. The first two bars (no full window) and every bar sitting
    at its window high contribute nothing."""
    closes = [100, 90, 100, 100, 80, 100, 100, 100, 90]
    depths = percentile_drawdown_depths(closes, window=3, min_samples=2)
    assert depths == pytest.approx((12.5, 15.0, 17.5))


def test_percentile_depths_none_without_enough_history():
    assert percentile_drawdown_depths([100.0] * 10, window=20) is None
    # Window is full but only two positive drawdowns exist (< 10 samples).
    closes = [100, 90, 100, 100, 80, 100, 100, 100, 90]
    assert percentile_drawdown_depths(closes, window=3) is None


def test_percentile_mode_steps_sit_at_each_percentile_depth():
    strat = _held_strategy(scale_in_mode="percentile", trailing_stop_pct=0.0, stop_loss_percent=50.0)
    with patch(_PATCH_DEPTHS, return_value=(2.0, 4.0, 6.0)):
        first = _run_held(strat, 97.0)      # 3% under: step 1 needs 2%
        assert [s.action for s in first] == ["buy"] and "-2.0%" in first[0].reason
        assert strat._scale_count[SYMBOL] == 1
        assert _run_held(strat, 97.5) == []  # 2.5% under: step 2 needs 4%
        second = _run_held(strat, 95.0)
        assert [s.action for s in second] == ["buy"] and "-4.0%" in second[0].reason
        assert _run_held(strat, 95.0) == []  # step 3 needs 6%
        third = _run_held(strat, 93.0)
        assert [s.action for s in third] == ["buy"] and "-6.0%" in third[0].reason
        assert _run_held(strat, 80.0) == []  # max_scales=3 reached
    assert strat._scale_count[SYMBOL] == 3


def test_percentile_mode_falls_back_to_scale_in_pct_without_history():
    strat = _held_strategy(scale_in_mode="percentile", trailing_stop_pct=0.0)
    with patch(_PATCH_DEPTHS, return_value=None):
        assert _run_held(strat, 96.0) == []        # 4% under, fallback depth is 5%
        fallback = _run_held(strat, 94.0)
    assert [s.action for s in fallback] == ["buy"] and "-5.0%" in fallback[0].reason


def test_percentile_mode_uses_the_symbols_own_drawdowns_unpatched():
    """Dips of 3.0% give 3.0% depths. A price 3.5% under cost basis scales in
    under "percentile" and does not under "fixed" (needs 5%)."""
    prices = _dippy_prices(last=96.5)
    percentile = _held_strategy(scale_in_mode="percentile", trailing_stop_pct=0.0)
    fixed = _held_strategy(trailing_stop_pct=0.0)

    signals = _run_prices(percentile, prices)
    assert [s.action for s in signals] == ["buy"]
    assert "-3.0%" in signals[0].reason
    assert _run_prices(fixed, prices) == []


def test_percentile_depths_ignore_prices_after_the_current_bar():
    """Two full series share bars 0..99 and differ in bars 100..119. Deciding
    at bar 99 through PrefixView must give the same depths and signals."""
    base = _dippy_prices(n=99, last=96.5)
    future_a = [100.0] * 20
    future_b = [10.0, 400.0] * 10
    results = []
    for future in (future_a, future_b):
        full = base + future
        strat = _held_strategy(scale_in_mode="percentile", trailing_stop_pct=0.0)
        strat.current_positions[SYMBOL] = 10.0
        view = PrefixView(full, len(base))
        market_data = _market_data(view, entry_price=100.0)
        with patch.object(strat, "_rsi_idx", return_value=50.0), \
             patch.object(strat, "_bands_idx", return_value=(80.0, 100.0, 120.0)), \
             patch(_PATCH_DEPTHS, wraps=percentile_drawdown_depths) as spy:
            signals = strat.generate_signals(market_data)
        results.append((
            [(s.action, s.quantity, s.reason) for s in signals],
            list(spy.call_args.args[0]),
        ))

    (sig_a, hist_a), (sig_b, hist_b) = results
    assert sig_a == sig_b
    assert sig_a and sig_a[0][0] == "buy" and "-3.0%" in sig_a[0][2]
    assert hist_a == hist_b == base[:-1]
    assert percentile_drawdown_depths(hist_a) == pytest.approx((3.0, 3.0, 3.0))


@pytest.mark.parametrize("mode", ["fixed", "percentile"])
def test_default_slot_cap_leaves_the_three_default_steps_alone(mode):
    """1 + 3 x 0.3 = 1.9 slots <= 2.0, so the third step still fires."""
    strat = _held_strategy(scale_in_mode=mode, trailing_stop_pct=0.0, stop_loss_percent=50.0)
    strat._scale_count[SYMBOL] = 2
    with patch(_PATCH_DEPTHS, return_value=(1.0, 2.0, 3.0)):
        signals = _run_held(strat, 90.0)
    assert [s.action for s in signals] == ["buy"]
    assert strat._scale_count[SYMBOL] == 3


@pytest.mark.parametrize("mode", ["fixed", "percentile"])
def test_slot_cap_binds_before_max_scales(mode):
    """max_scales=5 would allow a 4th step (2.2 slots) but the default 2.0 cap
    blocks it; the step before it (1.9 slots) still fires."""
    strat = _held_strategy(
        scale_in_mode=mode, max_scales=5, trailing_stop_pct=0.0, stop_loss_percent=50.0
    )
    with patch(_PATCH_DEPTHS, return_value=(1.0, 2.0, 3.0)):
        strat._scale_count[SYMBOL] = 2
        assert [s.action for s in _run_held(strat, 80.0)] == ["buy"]  # 1.9 slots
        assert strat._scale_count[SYMBOL] == 3
        assert _run_held(strat, 80.0) == []                          # 2.2 slots > 2.0
    assert strat._scale_count[SYMBOL] == 3


def test_custom_slot_cap_is_respected():
    """cap 1.5: first step reaches 1.3 (allowed), second would reach 1.6 (blocked)."""
    strat = _held_strategy(max_position_slots=1.5, trailing_stop_pct=0.0, stop_loss_percent=50.0)
    assert [s.action for s in _run_held(strat, 80.0)] == ["buy"]
    assert _run_held(strat, 80.0) == []
    assert strat._scale_count[SYMBOL] == 1
