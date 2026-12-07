from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

@dataclass
class TradeSignal:
    symbol: str
    action: str  # "buy", "sell", "hold"
    quantity: float
    price: float
    reason: str
    timestamp: datetime
    strategy_family: str = ""
    qty_is_shares: bool = False

class BaseStrategy(ABC):
    """Base class for all trading strategies."""

    # Opt-in flag for Backtester.run(). When True the backtester hands the
    # strategy zero-copy PrefixView series (bar index plus a reference to the
    # full series) instead of a freshly sliced prices[:i+1] list per symbol per
    # bar, which lets the strategy precompute rolling indicators once and read
    # value[i] on bar i. Default False: every strategy that has not opted in
    # (variants, live path callers, tests) keeps receiving plain lists.
    supports_indexed_series: bool = False

    def __init__(self, name: str, config: Dict):
        self.name = name
        self.config = config
        self.trade_history: List[TradeSignal] = []
        self.current_positions: Dict[str, float] = {}  # symbol -> quantity

    @abstractmethod
    def generate_signals(self, market_data: Dict) -> List[TradeSignal]:
        """Given market data, return list of trade signals."""
        pass

    def record_trade(self, signal: TradeSignal):
        self.trade_history.append(signal)
        if signal.action == "buy":
            self.current_positions[signal.symbol] = self.current_positions.get(signal.symbol, 0) + signal.quantity
        elif signal.action == "sell":
            self.current_positions[signal.symbol] = max(0, self.current_positions.get(signal.symbol, 0) - signal.quantity)

    def get_position(self, symbol: str) -> float:
        return self.current_positions.get(symbol, 0.0)


# ----------------------------------------------------------------------
# Indexed-series support (T-TRADER-BT-INDICATOR-CACHE-1)
#
# Backtester.run() used to copy prices[:i+1] for every symbol on every bar and
# every strategy recomputed its indicators from that growing slice, so total
# cost grew with the square of history. The pieces below let a strategy build
# each rolling indicator once over the full series and read value[i] on bar i.
# That is lookahead-free only because every indicator used here is causal:
# the value at index i is a function of bars 0..i and nothing later.
# ----------------------------------------------------------------------


class PrefixView(Sequence):
    """Read-only, zero-copy view of the first ``end`` elements of ``full``.

    Behaves like the list ``full[:end]`` for len(), iteration, integer
    indexing (negative indices count from ``end``) and slicing (a slice
    returns a plain list, so ``view[-20:]`` costs O(20)). ``full`` and
    ``end - 1`` are exposed so a cache-aware strategy can read precomputed
    indicator arrays at the current bar; nothing past ``end`` is reachable
    through the Sequence interface.
    """

    __slots__ = ("full", "end")

    def __init__(self, full: List[float], end: int):
        self.full = full
        self.end = max(0, min(int(end), len(full)))

    def __len__(self) -> int:
        return self.end

    def __getitem__(self, key):
        if isinstance(key, slice):
            start, stop, step = key.indices(self.end)
            if step == 1:
                return self.full[start:stop]
            return [self.full[k] for k in range(start, stop, step)]
        k = key.__index__()
        if k < 0:
            k += self.end
        if k < 0 or k >= self.end:
            raise IndexError("PrefixView index out of range")
        return self.full[k]

    def __iter__(self):
        full = self.full
        for k in range(self.end):
            yield full[k]

    def __eq__(self, other):
        if isinstance(other, (PrefixView, list, tuple)):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"PrefixView(end={self.end}, full_len={len(self.full)})"


def indexed_position(series: Any) -> Optional[Tuple[List[float], int]]:
    """Return (full_series, bar_index) when ``series`` is a non-empty PrefixView.

    None means the caller passed an ordinary list (live path, tests, strategy
    variants) and must compute from the window it was given.
    """
    if isinstance(series, PrefixView) and series.end > 0:
        return series.full, series.end - 1
    return None


def rolling_mean_fresh(values: np.ndarray, window: int) -> np.ndarray:
    """Trailing-window mean; NaN until a full window exists.

    Each output is a fresh mean over its own window (no running add/subtract),
    matching what a one-shot rolling mean over exactly that window returns.
    """
    out = np.full(values.shape[0], np.nan)
    if window >= 1 and values.shape[0] >= window:
        out[window - 1:] = sliding_window_view(values, window).mean(axis=1)
    return out


def rolling_std_fresh(values: np.ndarray, window: int, ddof: int = 1) -> np.ndarray:
    """Trailing-window standard deviation (sample, ddof=1); NaN until a full window."""
    out = np.full(values.shape[0], np.nan)
    if window > ddof and values.shape[0] >= window:
        out[window - 1:] = sliding_window_view(values, window).std(axis=1, ddof=ddof)
    return out


def ewm_mean_array(values: np.ndarray, span: float) -> np.ndarray:
    """Recursive exponential mean (adjust=False) over the full series."""
    return pd.Series(values).ewm(span=span, adjust=False).mean().to_numpy()


class SeriesCache:
    """Per-strategy memo of indicator arrays keyed by (series identity, name).

    Entries hold a reference to the source list so id() cannot be recycled
    while the entry lives, and are dropped if the list's length changes.
    """

    _MAX_SERIES = 4096

    def __init__(self) -> None:
        self._store: Dict[int, Tuple[List[float], int, Dict[Any, Any]]] = {}

    def get(self, full: List[float], key: Any, builder: Callable[[], Any]) -> Any:
        entry = self._store.get(id(full))
        if entry is None or entry[0] is not full or entry[1] != len(full):
            if len(self._store) >= self._MAX_SERIES:
                self._store.clear()
            entry = (full, len(full), {})
            self._store[id(full)] = entry
        memo = entry[2]
        if key not in memo:
            memo[key] = builder()
        return memo[key]

    def array(self, full: List[float]) -> np.ndarray:
        return self.get(full, "__array__", lambda: np.asarray(full, dtype=float))
