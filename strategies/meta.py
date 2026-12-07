"""
strategies/meta.py — Meta-Strategy Dispatcher

Per-stock ensemble strategy that dynamically routes each symbol to either
MomentumStrategy or MeanReversionStrategy based on rolling regime
classification.  The leaf strategies are unchanged — MetaStrategy wraps them.

Regime is re-evaluated on every generate_signals() call (per-bar) using a
rolling window of recent close prices, so routing adapts as market conditions
change without requiring a separate setup step.

Design constraints
------------------
- Does NOT modify strategies/base.py (protected file).
- Uses regime_classifier.classify_regime() directly — no external state file.
- Leaf strategies (MomentumStrategy, MeanReversionStrategy) are instantiated
  once and reused; their internal position/trade state is preserved across bars.
- index_data, if supplied, adds a macro breadth vote via _index_regime_vote().

Public API
----------
MetaStrategy(config)
    config keys (all optional, with defaults shown):

    Common routing (TR-4 meta_config knobs):
      regime_window          int    Rolling bars for regime classify (default 120).
      index_data             dict   {symbol: DataFrame} SPY/QQQ macro vote.
      confidence_floor       float  Below this → equal-weight sizing (qty=0).
      size_scale             float  Multiplier on confidence → quantity.
      use_family_cash_clips  bool   Size buys from family cash clips (default True).
      mr_cash_clip           float  MR buy = this fraction of current cash (0.10).
      momentum_cash_clip     float  Momentum buy = this fraction of current cash (0.70).
      mr_min_ticket_frac     float  MR ticket must be ≥ this fraction of equity (0.05).
      min_shares             float  Whole-share floor (default 1).
      deviation_sigma_mult   float  C in |return| ≶ C·σ (default 2.0).
      sigma_lookback_bars    int    Window for σ (default 20).
      use_deviation_gate     bool   Prefer MR inside C·σ band (default True).
      index_vote_weight      float  0 = skip macro vote; ≥0.5 = include.

    Passed through to leaf strategies:
      momentum        dict  Config forwarded to MomentumStrategy (default: {}).
      mean_reversion  dict  Config forwarded to MeanReversionStrategy (default: {}).

MetaStrategy.generate_signals(market_data) -> List[TradeSignal]
    market_data format: {symbol: {prices: List[float], volumes: List[float], ...}}
    — same format expected by the leaf strategies.

MetaStrategy.current_regimes -> Dict[str, str]
    Read-only snapshot of the regime assigned to each symbol on the last call
    to generate_signals().  Useful for logging and tests.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from regime_classifier import (
    classify_regime_with_confidence,
    rolling_window_metrics,
    _index_regime_vote,
)
from strategies.base import (
    BaseStrategy,
    SeriesCache,
    TradeSignal,
    indexed_position,
    rolling_std_fresh,
)
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy
from strategies.meta_sizing import (
    FAMILY_MEAN_REVERSION,
    FAMILY_MOMENTUM,
    apply_family_cash_clips,
    extract_portfolio,
    iter_symbol_items,
)

# Default rolling window used when the caller does not specify one.
DEFAULT_REGIME_WINDOW = 120


class MetaStrategy(BaseStrategy):
    """
    Ensemble dispatcher that routes each symbol to the leaf strategy that
    matches its current regime, re-evaluating regime on every bar.
    """

    # Backtester.run() may hand this strategy PrefixView series. They are
    # forwarded untouched to the leaf strategies (which are indexed-aware too)
    # and used here to read a precomputed deviation z-score at the current bar.
    # Plain lists (live path, tests) take the original per-call computation.
    supports_indexed_series = True

    def __init__(self, config: Dict):
        super().__init__("Meta", config)
        self._cache = SeriesCache()

        self.regime_window: int = int(config.get("regime_window", DEFAULT_REGIME_WINDOW))
        self._index_data: Optional[Dict[str, pd.DataFrame]] = config.get("index_data")

        # TR-4 meta knobs (safe defaults match pre-TR-4 behaviour)
        self.confidence_floor: float = float(config.get("confidence_floor", 0.5))
        self.size_scale: float = float(config.get("size_scale", 1.0))
        self.deviation_sigma_mult: float = float(config.get("deviation_sigma_mult", 2.0))
        self.sigma_lookback_bars: int = int(config.get("sigma_lookback_bars", 20))
        self.use_deviation_gate: bool = bool(config.get("use_deviation_gate", True))
        self.index_vote_weight: float = float(config.get("index_vote_weight", 1.0))
        self.use_family_cash_clips: bool = bool(config.get("use_family_cash_clips", True))
        self.mr_cash_clip: float = float(config.get("mr_cash_clip", 0.10))
        self.momentum_cash_clip: float = float(config.get("momentum_cash_clip", 0.70))
        self.mr_min_ticket_frac: float = float(config.get("mr_min_ticket_frac", 0.05))
        self.min_shares: float = float(config.get("min_shares", 1.0))

        momentum_cfg: Dict = config.get("momentum", {}) or {}
        mean_rev_cfg: Dict = config.get("mean_reversion", {}) or {}

        self._momentum = MomentumStrategy(momentum_cfg)
        self._mean_rev = MeanReversionStrategy(mean_rev_cfg)

        # Last-bar regime snapshot — updated on every generate_signals() call.
        self._current_regimes: Dict[str, str] = {}
        # Regime confidence scores in [0.5, 1.0] — proportion of votes won by
        # the majority label.  Updated alongside _current_regimes each bar.
        self._current_confidences: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # Public read-only property
    # ------------------------------------------------------------------

    @property
    def current_regimes(self) -> Dict[str, str]:
        """Regime label assigned to each symbol on the last bar."""
        return dict(self._current_regimes)

    @property
    def current_confidences(self) -> Dict[str, float]:
        """Regime confidence (0.5–1.0) for each symbol on the last bar.

        Confidence is the fraction of regime votes won by the majority label.
        A score of 1.0 means unanimous agreement; 0.5 means a tied ballot
        (the "trending" tiebreaker applies but with minimum confidence).
        """
        return dict(self._current_confidences)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _deviation_zscore(self, prices: List[float]) -> Optional[float]:
        """
        |last daily return| / σ(log returns over sigma_lookback_bars).

        Returns None when the lookback is too short or σ is zero.
        """
        n = self.sigma_lookback_bars
        if len(prices) < n + 2:
            return None
        ctx = indexed_position(prices)
        if ctx is not None:
            return self._deviation_zscore_idx(ctx[0], ctx[1], n)
        # Exclude the triggering bar from the σ window (same idea as regime_classifier).
        window = prices[-(n + 1) : -1]
        log_returns = np.diff(np.log(np.array(window, dtype=float)))
        if len(log_returns) < 2:
            return None
        sigma = float(np.std(log_returns, ddof=1))
        if sigma <= 0:
            return None
        daily_return = (prices[-1] - prices[-2]) / prices[-2]
        return abs(float(daily_return)) / sigma

    def _deviation_zscore_idx(self, full: List[float], idx: int, n: int) -> Optional[float]:
        """Cached twin of the body of _deviation_zscore for the prefix full[:idx+1].

        The sigma window excludes the triggering bar: log returns between
        bars idx-n .. idx-1, i.e. lr[idx-n+1 .. idx-1] where lr[k] =
        log(p[k]) - log(p[k-1]). Every entry uses bars <= idx only.
        """
        if n - 1 < 2:
            return None

        def build():
            arr = self._cache.array(full)
            with np.errstate(divide="ignore", invalid="ignore"):
                lr = np.diff(np.log(arr), prepend=np.nan)
            # sigma_at[j] = std of lr[j-n+1 .. j-1]  (n-1 values ending the bar before j)
            win_std = rolling_std_fresh(lr, n - 1, ddof=1)
            sigma_at = np.full(arr.shape[0], np.nan)
            sigma_at[1:] = win_std[:-1]
            return sigma_at

        sigma = float(self._cache.get(full, ("dev_sigma", n), build)[idx])
        if sigma <= 0:
            return None
        daily_return = (full[idx] - full[idx - 1]) / full[idx - 1]
        return abs(float(daily_return)) / sigma

    def _precomputed_regime_metrics(
        self, prices: List[float]
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Hurst and autocorrelation for the regime window ending at the current bar,
        read from a once-per-symbol vectorized pass.

        Returns (None, None) whenever the reference per-window functions must run:
        plain-list series (live path, tests), a prefix shorter than regime_window
        (the first regime_window - 1 bars of a symbol), or a window the vectorized
        form could not reproduce (stored as NaN).
        """
        ctx = indexed_position(prices)
        if ctx is None:
            return None, None
        full, idx = ctx
        if idx + 1 < self.regime_window:
            return None, None

        def build():
            return rolling_window_metrics(self._cache.array(full), self.regime_window)

        hurst_arr, autocorr_arr = self._cache.get(full, ("regime_metrics", self.regime_window), build)
        h = float(hurst_arr[idx])
        ac = float(autocorr_arr[idx])
        return (h if np.isfinite(h) else None), (ac if np.isfinite(ac) else None)

    def _classify_symbol(
        self,
        symbol: str,
        prices: List[float],
        index_vote: Optional[str],
    ) -> Tuple[str, float]:
        """
        Classify a single symbol using a rolling window of its close prices.

        When use_deviation_gate is True (TR-4 default), the C·σ rule can
        override the vote-board label:

          |recent return| < C · σ  → prefer mean-reversion ("ranging")
          |recent return| ≥ C · σ  → prefer momentum ("trending")

        C is ``deviation_sigma_mult`` (evolvable meta knob).
        """
        window = prices[-self.regime_window :] if len(prices) > self.regime_window else list(prices)

        # Soften macro vote when index_vote_weight is low (0 → skip).
        effective_vote = index_vote
        if effective_vote is not None and self.index_vote_weight < 0.5:
            effective_vote = None

        hurst, autocorr = self._precomputed_regime_metrics(prices)
        regime, confidence = classify_regime_with_confidence(
            window, index_vote=effective_vote, hurst=hurst, autocorr=autocorr
        )

        if self.use_deviation_gate:
            z = self._deviation_zscore(prices)
            if z is not None:
                c = self.deviation_sigma_mult
                if z < c:
                    # Inside the normal band → mean-reversion territory
                    regime = "ranging"
                    # Higher confidence when deeper inside the band
                    confidence = max(confidence, min(1.0, 0.5 + 0.5 * (1.0 - z / c)))
                else:
                    # Breakout / shock → momentum territory
                    regime = "trending"
                    confidence = max(confidence, min(1.0, 0.5 + 0.5 * min(1.0, (z - c) / max(c, 1e-9))))

        return regime, confidence

    def _macro_vote(self) -> Optional[str]:
        """
        Derive the macro index vote for this bar.

        Re-computes from self._index_data on every call so that callers who
        update index_data between bars get fresh macro signals automatically.
        Returns None when no index data is configured or weight is zero.
        """
        if not self._index_data or self.index_vote_weight <= 0:
            return None
        return _index_regime_vote(self._index_data)

    def _split_market_data(
        self,
        market_data: Dict,
        index_vote: Optional[str],
    ) -> tuple[Dict, Dict]:
        """
        Partition market_data into momentum_data and mean_rev_data by classifying
        each symbol's current regime.

        Side-effects: updates self._current_regimes and self._current_confidences.

        Returns
        -------
        (momentum_data, mean_rev_data) — same format as market_data, subsetted.
        """
        momentum_data: Dict = {}
        mean_rev_data: Dict = {}
        self._current_regimes = {}
        self._current_confidences = {}

        for symbol, data in iter_symbol_items(market_data):
            if not isinstance(data, dict):
                continue
            prices: List[float] = data.get("prices", [])
            if not prices:
                # No price history — default to momentum (exploratory path)
                regime: str = "trending"
                confidence: float = 0.5
            else:
                regime, confidence = self._classify_symbol(symbol, prices, index_vote)

            self._current_regimes[symbol] = regime
            self._current_confidences[symbol] = confidence

            if regime == "trending":
                momentum_data[symbol] = data
            else:
                mean_rev_data[symbol] = data

        return momentum_data, mean_rev_data

    # ------------------------------------------------------------------
    # BaseStrategy interface
    # ------------------------------------------------------------------

    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        """
        Route each symbol to the appropriate leaf strategy and aggregate signals.

        Parameters
        ----------
        market_data : dict  {symbol: {prices: [], volumes: [], ...}}
                     Standard format expected by MomentumStrategy and
                     MeanReversionStrategy.

        Returns
        -------
        List[TradeSignal] — combined signals from both leaf strategies.
        """
        index_vote = self._macro_vote()
        momentum_data, mean_rev_data = self._split_market_data(market_data, index_vote)

        signals: List[TradeSignal] = []

        if momentum_data:
            for sig in self._momentum.generate_signals(momentum_data):
                sig.strategy_family = FAMILY_MOMENTUM
                signals.append(sig)

        if mean_rev_data:
            for sig in self._mean_rev.generate_signals(mean_rev_data):
                sig.strategy_family = FAMILY_MEAN_REVERSION
                signals.append(sig)

        cash, equity = extract_portfolio(market_data)
        use_clips = (
            self.use_family_cash_clips
            and cash is not None
            and equity is not None
        )

        if use_clips:
            kept: List[TradeSignal] = []
            for sig in signals:
                if sig.action == "buy":
                    confidence = self._current_confidences.get(sig.symbol, 0.5)
                    if confidence < self.confidence_floor:
                        continue
                kept.append(sig)
            signals = apply_family_cash_clips(
                kept,
                cash=float(cash),
                equity=float(equity),
                mr_cash_clip=self.mr_cash_clip,
                momentum_cash_clip=self.momentum_cash_clip,
                mr_min_ticket_frac=self.mr_min_ticket_frac,
                min_shares=self.min_shares,
            )
        else:
            # Pre-clip path: regime confidence as a proportional sizing weight.
            # quantity=0 means "size me automatically"; (0, 1] is a fraction of
            # equal-weight. Explicit exit quantities are left unchanged.
            for sig in signals:
                if sig.action in ("buy", "sell") and sig.quantity <= 0:
                    confidence = self._current_confidences.get(sig.symbol, 0.5)
                    if confidence < self.confidence_floor:
                        sig.quantity = 0.0
                    else:
                        weight = confidence * self.size_scale
                        sig.quantity = min(1.0, max(1e-6, weight))

        for sig in signals:
            self.record_trade(sig)

        return signals

    # ------------------------------------------------------------------
    # Position forwarding — keep leaf strategies in sync
    # ------------------------------------------------------------------

    def record_trade(self, signal: TradeSignal) -> None:  # type: ignore[override]
        """
        Record trade on self AND on the active leaf strategy so that each leaf
        strategy's internal position tracking stays consistent.
        """
        super().record_trade(signal)
        regime = self._current_regimes.get(signal.symbol, "trending")
        if regime == "trending":
            self._momentum.record_trade(signal)
        else:
            self._mean_rev.record_trade(signal)
