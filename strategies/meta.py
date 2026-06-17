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

    Common routing:
      regime_window   int   Number of recent close bars used for rolling regime
                            classification per symbol (default: 120).
      index_data      dict  {symbol: DataFrame} for SPY/QQQ.  Passed directly
                            to _index_regime_vote() each bar.  Omit to skip the
                            macro vote.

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

from typing import Dict, List, Optional

import pandas as pd

from regime_classifier import (
    classify_regime,
    _index_regime_vote,
)
from strategies.base import BaseStrategy, TradeSignal
from strategies.mean_reversion import MeanReversionStrategy
from strategies.momentum import MomentumStrategy

# Default rolling window used when the caller does not specify one.
DEFAULT_REGIME_WINDOW = 120


class MetaStrategy(BaseStrategy):
    """
    Ensemble dispatcher that routes each symbol to the leaf strategy that
    matches its current regime, re-evaluating regime on every bar.
    """

    def __init__(self, config: Dict):
        super().__init__("Meta", config)

        self.regime_window: int = int(config.get("regime_window", DEFAULT_REGIME_WINDOW))
        self._index_data: Optional[Dict[str, pd.DataFrame]] = config.get("index_data")

        momentum_cfg: Dict = config.get("momentum", {})
        mean_rev_cfg: Dict = config.get("mean_reversion", {})

        self._momentum = MomentumStrategy(momentum_cfg)
        self._mean_rev = MeanReversionStrategy(mean_rev_cfg)

        # Last-bar regime snapshot — updated on every generate_signals() call.
        self._current_regimes: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # Public read-only property
    # ------------------------------------------------------------------

    @property
    def current_regimes(self) -> Dict[str, str]:
        """Regime label assigned to each symbol on the last bar."""
        return dict(self._current_regimes)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _classify_symbol(
        self,
        symbol: str,
        prices: List[float],
        index_vote: Optional[str],
    ) -> str:
        """
        Classify a single symbol using a rolling window of its close prices.

        Parameters
        ----------
        symbol     : ticker string (unused for classification, kept for future
                     per-symbol override hooks).
        prices     : full close price list for the symbol, oldest first.
        index_vote : pre-computed macro vote ("trending", "ranging", or None).

        Returns
        -------
        "trending" or "ranging"
        """
        window = prices[-self.regime_window:] if len(prices) > self.regime_window else prices
        return classify_regime(window, index_vote=index_vote)

    def _macro_vote(self) -> Optional[str]:
        """
        Derive the macro index vote for this bar.

        Re-computes from self._index_data on every call so that callers who
        update index_data between bars get fresh macro signals automatically.
        Returns None when no index data is configured.
        """
        if not self._index_data:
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

        Side-effect: updates self._current_regimes.

        Returns
        -------
        (momentum_data, mean_rev_data) — same format as market_data, subsetted.
        """
        momentum_data: Dict = {}
        mean_rev_data: Dict = {}
        self._current_regimes = {}

        for symbol, data in market_data.items():
            prices: List[float] = data.get("prices", [])
            if not prices:
                # No price history — default to momentum (exploratory path)
                regime = "trending"
            else:
                regime = self._classify_symbol(symbol, prices, index_vote)

            self._current_regimes[symbol] = regime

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
            signals.extend(self._momentum.generate_signals(momentum_data))

        if mean_rev_data:
            signals.extend(self._mean_rev.generate_signals(mean_rev_data))

        # Mirror position state so BaseStrategy.get_position() stays current.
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
