#!/usr/bin/env python3
"""
Backtesting Engine for WaldoTrader

Simulates a portfolio using historical price data and a strategy.
Supports dry_run=True (static data) and dry_run=False (Alpaca paper API).

NOTE: pandas-ta archives July 1, 2026. Current code uses pure-pandas indicators; future
migration target: pandas-ta-classic (MIT, 200+ indicators, optional TA-Lib acceleration).
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
import numpy as np
import argparse

from strategies.base import BaseStrategy, PrefixView, TradeSignal
from strategies.meta_sizing import attach_portfolio, mark_to_market_equity
from alpaca_client import AlpacaPaperClient
from logging_utils import WaldoTraderLogger
from trading_calendar import is_trading_day

logger = WaldoTraderLogger("backtest")


def classify_exit_kind(reason: str, is_partial: bool) -> str:
    """Map free-text sell reason + partial flag → shared exit_kind vocabulary.

    Values: full | partial_trim | stop | take_profit | signal | eod | "" (buys).
    """
    r = (reason or "").lower()
    if "end-of-series" in r or "liquidation" in r:
        return "eod"
    if "stop" in r:
        return "stop"
    if "take profit" in r or "take_profit" in r:
        return "take_profit"
    if is_partial:
        return "partial_trim"
    return "signal"


def infer_strategy_family(strategy: Any, reason: str = "") -> str:
    """Best-effort family tag for research forensics (momentum | mean_reversion | unknown)."""
    name = ""
    if strategy is not None:
        name = (
            getattr(strategy, "name", None)
            or getattr(strategy, "__class__", type("x", (), {})).__name__
            or ""
        )
    n = str(name).lower()
    if "momentum" in n and "meta" not in n:
        return "momentum"
    if "mean" in n or "reversion" in n:
        return "mean_reversion"
    # Meta (or unknown leaf): reason heuristics
    r = (reason or "").lower()
    if "oversold" in r or "rsi" in r or "bb lower" in r or "take profit" in r or "stop loss" in r:
        return "mean_reversion"
    if "momentum" in r or "cross" in r or "ma " in r or "breakout" in r:
        return "momentum"
    if "meta" in n:
        return "unknown"
    return "unknown"


@dataclass
class Trade:
    """Record of a completed trade (entry or exit)."""
    symbol: str
    action: str  # "buy" or "sell"
    quantity: float
    price: float
    timestamp: datetime
    pnl: float = 0.0  # Realized P&L for sells
    reason: str = ""
    # Performance-logging fields (TR-PERF-LOG-1a) — additive / backward compatible
    is_partial: bool = False
    qty_remaining: float = 0.0  # position size after this fill (0 if flat)
    exit_kind: str = ""  # sells only; see classify_exit_kind
    strategy_family: str = "unknown"


@dataclass
class Position:
    """Tracks an open position."""
    symbol: str
    quantity: float
    entry_price: float
    entry_time: datetime


@dataclass
class BacktestMetrics:
    """Performance metrics from backtest."""
    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    profit_factor: float = 0.0
    avg_trade_duration: float = 0.0  # in seconds
    total_trades: int = 0
    winning_trades: int = 0
    losing_trades: int = 0
    initial_capital: float = 0.0
    final_capital: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "total_return": self.total_return,
            "sharpe_ratio": self.sharpe_ratio,
            "max_drawdown": self.max_drawdown,
            "win_rate": self.win_rate,
            "profit_factor": self.profit_factor,
            "avg_trade_duration_seconds": self.avg_trade_duration,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "initial_capital": self.initial_capital,
            "final_capital": self.final_capital,
        }


class Backtester:
    """
    Core backtesting engine.

    Takes a strategy instance and historical price data to simulate
    a portfolio and compute performance metrics.
    """

    def __init__(
        self,
        strategy: BaseStrategy,
        dry_run: bool = True,
        initial_capital: float = 10000.0,
        config_path: str = "config/alpaca.json",
        position_size_adjustment: str = "equal",
        dynamic_allocation: str = "equal",
        growth_base: float = 1.0,
        reserve_pct: float = 0.20,
        max_hold_days: int = 0,
    ):
        """
        Initialize the backtester.

        Args:
            strategy: Strategy instance (e.g., MeanReversionStrategy)
            dry_run: If True, use static historical_data dict.
                    If False, fetch live data from Alpaca paper API.
            initial_capital: Starting portfolio value.
            config_path: Path to Alpaca config file (for dry_run=False).
            position_size_adjustment: Per-signal sizing mode.  "equal" (default)
                splits tradeable cash equally across all buy signals.  "atr_based"
                weights each signal inversely by its ATR so higher-volatility
                instruments receive smaller allocations.
            dynamic_allocation: Portfolio-level capital distribution mode.
                "equal" (default): each symbol receives an equal share of total
                capital.  "volatility_based": each symbol's share is
                growth_base plus an inverse-volatility weight, normalised so
                all shares sum to 1.  This sets the capital budget available
                per symbol *before* per-signal position sizing runs.
            growth_base: Base allocation weight added to each symbol's
                inverse-volatility weight when dynamic_allocation="volatility_based"
                (default 1.0).  Higher values shrink the relative impact of
                volatility differences across symbols.
            reserve_pct: Fraction of cash to keep as a floor when sizing
                positions (default 0.20).  Evolvable per variant so strategies
                can discover their own risk budget.
            max_hold_days: Maximum calendar days a position can be held before
                auto-liquidating (0 = disabled).  Evolvable so the research
                loop can penalise zombie positions that never trigger exit rules.
        """
        self.strategy = strategy
        self.dry_run = dry_run
        self.initial_capital = initial_capital
        self.config_path = config_path
        self.position_size_adjustment = position_size_adjustment
        self.dynamic_allocation = dynamic_allocation
        self.growth_base = growth_base
        self.reserve_pct = reserve_pct
        self.max_hold_days = max_hold_days
        self.alpaca_client: Optional[AlpacaPaperClient] = None

        # Internal state
        self.current_capital = initial_capital
        self.positions: Dict[str, Position] = {}  # symbol -> Position
        self.trades: List[Trade] = []
        self.equity_curve: List[float] = [initial_capital]
        self.timestamps: List[datetime] = []

        # Track trade stats for metrics
        self.trade_pnls: List[float] = []
        self.trade_durations: List[float] = []
        self.entry_times: Dict[str, datetime] = {}

        if not dry_run:
            self.alpaca_client = AlpacaPaperClient(config_path)

    def _fetch_historical_from_alpaca(
        self,
        symbols: List[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1Day"
    ) -> Dict[str, Dict]:
        """
        Fetch historical price data from Alpaca paper API.
        
        Args:
            symbols: List of stock symbols.
            start_date: Start of date range.
            end_date: End of date range.
            timeframe: Bar timeframe (e.g., "1Day", "1Hour").
        
        Returns:
            Dict {symbol: {prices: [], volumes: [], timestamps: []}}
        """
        if not self.alpaca_client or not self.alpaca_client.client:
            raise RuntimeError("Alpaca client not connected. Cannot fetch live data.")

        from alpaca.data.historical import StockDataClient
        from alpaca.trading.requests import GetBarsARRequest

        result = {}

        # Create data client
        paper = self.alpaca_client.config.get("paper", {})
        key = paper.get("api_key")
        secret = paper.get("api_secret")

        try:
            stock_client = StockDataClient(api_key=key, secret_key=secret)

            # Fetch stock bars
            request_params = GetBarsARRequest(
                symbol_or_symbols=symbols,
                timeframe=timeframe,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
                limit=1000
            )
            bars = stock_client.get_stock_bars(request_params)

            # Organize by symbol
            for bar in bars:
                symbol = bar.symbol
                if symbol not in result:
                    result[symbol] = {"prices": [], "volumes": [], "timestamps": []}
                result[symbol]["prices"].append(float(bar.close))
                result[symbol]["volumes"].append(float(bar.volume))
                result[symbol]["timestamps"].append(bar.timestamp)

        except Exception as e:
            print(f"Error fetching from Alpaca: {e}")
            raise

        return result

    def _calculate_metrics(self) -> BacktestMetrics:
        """Calculate performance metrics from the backtest run."""
        metrics = BacktestMetrics()
        metrics.initial_capital = self.initial_capital
        # Use the final equity curve value as the definitive portfolio value.
        # current_capital is cash-only; equity_curve[-1] includes realized P&L
        # from the end-of-series liquidation step, so they are equal here.
        # Using equity_curve[-1] is the correct fallback even in edge cases
        # where liquidation did not run (e.g. empty position set).
        final_equity = self.equity_curve[-1] if self.equity_curve else self.current_capital
        metrics.final_capital = final_equity

        # Total return
        if self.initial_capital > 0:
            metrics.total_return = (
                (final_equity - self.initial_capital) / self.initial_capital
            ) * 100  # as percentage

        # Calculate equity returns for Sharpe and drawdown
        if len(self.equity_curve) > 1:
            equity_series = np.array(self.equity_curve)
            returns = np.diff(equity_series) / equity_series[:-1]
            returns = returns[~np.isnan(returns)]  # Remove NaN values

            if len(returns) > 0:
                # Annualized Sharpe Ratio (assuming 252 trading days)
                mean_return = np.mean(returns)
                std_return = np.std(returns)
                if std_return > 0:
                    raw_sharpe = (mean_return / std_return) * np.sqrt(252)
                    # Clamp Sharpe to 50 to prevent inflation from near-zero stdev
                    # (e.g., when equity_curve has near-constant values)
                    if raw_sharpe > 50:
                        logger.warn(
                            f"Sharpe ratio {raw_sharpe:.2f} exceeds sanity cap of 50 "
                            f"(likely near-zero return stdev). Clamping to 50."
                        )
                        metrics.sharpe_ratio = 50.0
                    else:
                        metrics.sharpe_ratio = raw_sharpe

                # Max Drawdown
                cumulative = equity_series / equity_series[0]
                running_max = np.maximum.accumulate(cumulative)
                drawdowns = (cumulative - running_max) / running_max
                metrics.max_drawdown = abs(np.min(drawdowns)) * 100  # as percentage

        # Win rate and profit factor
        if self.trade_pnls:
            winning_pnls = [pnl for pnl in self.trade_pnls if pnl > 0]
            losing_pnls = [pnl for pnl in self.trade_pnls if pnl <= 0]

            metrics.winning_trades = len(winning_pnls)
            metrics.losing_trades = len(losing_pnls)
            metrics.total_trades = len(self.trade_pnls)

            if metrics.total_trades > 0:
                metrics.win_rate = (metrics.winning_trades / metrics.total_trades) * 100

            total_wins = sum(winning_pnls) if winning_pnls else 0
            total_losses = abs(sum(losing_pnls)) if losing_pnls else 0

            if total_losses > 0:
                metrics.profit_factor = total_wins / total_losses
            elif total_wins > 0:
                metrics.profit_factor = float('inf')

        # Average trade duration
        if self.trade_durations:
            metrics.avg_trade_duration = np.mean(self.trade_durations)

        return metrics

    def _process_signal(self, signal: TradeSignal, current_time: datetime):
        """Process a trade signal and update portfolio state."""
        symbol = signal.symbol
        price = signal.price
        quantity = signal.quantity

        if signal.action == "buy":
            # Calculate position size based on available capital
            if quantity <= 0:
                # Auto-calculate quantity based on capital allocation
                allocation = self.current_capital * 0.1  # 10% of capital per trade
                quantity = allocation / price if price > 0 else 0

            cost = quantity * price
            if cost <= self.current_capital:
                # Record entry
                if symbol in self.positions:
                    # Add to existing position (average in)
                    existing = self.positions[symbol]
                    total_qty = existing.quantity + quantity
                    avg_price = (
                        (existing.quantity * existing.entry_price + quantity * price)
                        / total_qty
                    )
                    existing.quantity = total_qty
                    existing.entry_price = avg_price
                else:
                    self.positions[symbol] = Position(
                        symbol=symbol,
                        quantity=quantity,
                        entry_price=price,
                        entry_time=current_time
                    )
                    self.entry_times[symbol] = current_time

                self.current_capital -= cost

                qty_after = (
                    self.positions[symbol].quantity if symbol in self.positions else 0.0
                )
                family = (
                    getattr(signal, "strategy_family", None)
                    or infer_strategy_family(self.strategy, signal.reason)
                )
                if family not in ("momentum", "mean_reversion"):
                    family = infer_strategy_family(self.strategy, signal.reason)
                self.trades.append(Trade(
                    symbol=symbol,
                    action="buy",
                    quantity=quantity,
                    price=price,
                    timestamp=current_time,
                    reason=signal.reason,
                    is_partial=False,
                    qty_remaining=qty_after,
                    exit_kind="",
                    strategy_family=family,
                ))

        elif signal.action == "sell":
            if symbol in self.positions:
                position = self.positions[symbol]
                sell_qty = min(quantity, position.quantity) if quantity > 0 else position.quantity

                if sell_qty > 0:
                    proceeds = sell_qty * price
                    cost_basis = sell_qty * position.entry_price
                    pnl = proceeds - cost_basis

                    # Update capital
                    self.current_capital += proceeds

                    # Update position first so qty_remaining is post-fill
                    position.quantity -= sell_qty
                    qty_remaining = position.quantity if position.quantity > 1e-12 else 0.0
                    is_partial = qty_remaining > 1e-12
                    exit_kind = classify_exit_kind(signal.reason, is_partial)
                    family = (
                        getattr(signal, "strategy_family", None)
                        or infer_strategy_family(self.strategy, signal.reason)
                    )
                    if family not in ("momentum", "mean_reversion"):
                        family = infer_strategy_family(self.strategy, signal.reason)

                    # Record trade
                    self.trades.append(Trade(
                        symbol=symbol,
                        action="sell",
                        quantity=sell_qty,
                        price=price,
                        timestamp=current_time,
                        pnl=pnl,
                        reason=signal.reason,
                        is_partial=is_partial,
                        qty_remaining=qty_remaining,
                        exit_kind=exit_kind,
                        strategy_family=family,
                    ))

                    # Track P&L and duration
                    self.trade_pnls.append(pnl)
                    if symbol in self.entry_times:
                        duration = (current_time - self.entry_times[symbol]).total_seconds()
                        self.trade_durations.append(duration)

                    # Close position book when flat
                    if position.quantity <= 1e-12:
                        del self.positions[symbol]
                        del self.entry_times[symbol]

    def _compute_atr(
        self, prices: List[float], period: int = 14
    ) -> float:
        """Compute the Average True Range (ATR) for a price series.

        Uses a simplified True Range calculation from close-to-close differences
        (no high/low data available in the backtester's price feed).  Returns
        the mean of the last *period* absolute day-over-day price changes.
        Falls back to the last closing price when fewer bars than *period* exist,
        so callers always receive a positive, finite ATR value.

        Args:
            prices: List of closing prices (chronological order).
            period: Lookback window for ATR averaging (default 14).

        Returns:
            ATR value > 0.
        """
        if len(prices) < 2:
            return prices[-1] if prices else 1.0
        series = np.array(prices)
        true_ranges = np.abs(np.diff(series))
        if len(true_ranges) == 0:
            return float(series[-1]) if series.size else 1.0
        window = true_ranges[-period:] if len(true_ranges) >= period else true_ranges
        atr = float(np.mean(window))
        # Guard against zero/negative ATR (e.g. flat synthetic data in tests)
        return atr if atr > 0 else float(series[-1]) if series[-1] > 0 else 1.0

    def _compute_portfolio_budgets(
        self,
        historical_data: Dict[str, Dict],
        lookback: int = 60,
    ) -> Dict[str, float]:
        """Compute per-symbol capital budget fractions for the full backtest.

        Called once at the start of ``run()`` when ``dynamic_allocation`` is
        not "equal".  Returns a dict mapping each symbol to its fractional share
        of total capital (values sum to 1.0).

        "volatility_based" mode:
            weight_i = growth_base + 1/vol_i
            fraction_i = weight_i / sum(weight_j)

        where vol_i is the annualised return standard deviation of the first
        *lookback* bars of the symbol's price history.  Symbols with zero or
        missing price data receive the equal-weight fraction as a fallback so
        they are never silently excluded.

        "equal" mode (and any unknown mode): every symbol receives 1/N.

        Args:
            historical_data: Full price data dict passed to ``run()``.
            lookback: Number of bars used to estimate volatility (default 60).

        Returns:
            Dict[symbol, fraction] where fractions sum to 1.0.
        """
        symbols = list(historical_data.keys())
        n = len(symbols)
        if n == 0:
            return {}

        equal_frac = 1.0 / n

        if self.dynamic_allocation != "volatility_based":
            return {sym: equal_frac for sym in symbols}

        vol_by_sym: Dict[str, float] = {}
        for sym in symbols:
            prices = historical_data[sym].get("prices", [])
            sample = prices[:lookback] if len(prices) >= 2 else prices
            if len(sample) < 2:
                vol_by_sym[sym] = 0.0
                continue
            arr = np.array(sample, dtype=float)
            rets = np.diff(arr) / arr[:-1]
            rets = rets[np.isfinite(rets)]
            vol_by_sym[sym] = float(np.std(rets)) * np.sqrt(252) if len(rets) > 0 else 0.0

        # Build inverse-vol weights; zero/missing vol → equal fallback weight
        valid_inv_vols = [1.0 / v for v in vol_by_sym.values() if v > 0]
        fallback_inv_vol = float(np.mean(valid_inv_vols)) if valid_inv_vols else 1.0

        weights: Dict[str, float] = {}
        for sym in symbols:
            vol = vol_by_sym.get(sym, 0.0)
            inv_vol = (1.0 / vol) if vol > 0 else fallback_inv_vol
            weights[sym] = self.growth_base + inv_vol

        total_weight = sum(weights.values())
        if total_weight <= 0:
            return {sym: equal_frac for sym in symbols}

        fractions = {sym: w / total_weight for sym, w in weights.items()}
        logger.debug(
            "Dynamic portfolio budgets (volatility_based, growth_base=%.2f): %s",
            self.growth_base,
            {s: f"{f:.3f}" for s, f in fractions.items()},
        )
        return fractions

    def _compute_position_size(
        self,
        cash: float,
        n_signals: int,
        reserve_pct: float = 0.20,
        signal_symbols: Optional[List[str]] = None,
        atr_by_symbol: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Return per-signal capital allocation with a cash reserve floor.

        Equal mode (default): divides tradeable cash equally across all
        n_signals so simultaneous buy signals cannot exhaust the portfolio.

        ATR-based mode (position_size_adjustment="atr_based"): allocates
        tradeable cash proportionally to 1/ATR so higher-volatility symbols
        receive smaller positions.  Symbols missing from atr_by_symbol fall
        back to the equal-weight allocation so missing data never silently
        blocks a trade.

        Regime-confidence sizing (MetaStrategy only): when a signal arrives
        with 0 < quantity ≤ 1.0 the caller (run()) treats the quantity as a
        proportional multiplier on this method's equal-weight dollar output.
        That multiplication happens in run(), not here — this method always
        returns the full equal-weight or ATR-weighted dollar allocation per
        symbol.

        Args:
            cash:           Current cash balance.
            n_signals:      Number of simultaneous buy signals this bar.
            reserve_pct:    Fraction of cash to keep as a floor (default 20 %).
            signal_symbols: Ordered list of symbols matching the buy signals.
                            Required for "atr_based" mode; ignored otherwise.
            atr_by_symbol:  Mapping of symbol → ATR value.
                            Required for "atr_based" mode; ignored otherwise.

        Returns:
            Dict mapping symbol → dollar allocation.  For equal mode every
            symbol maps to the same value.  Returns an empty dict if n_signals
            is 0 or cash is non-positive.
        """
        if n_signals <= 0 or cash <= 0:
            return {}

        tradeable = cash * (1.0 - self.reserve_pct)
        symbols = signal_symbols or []

        if (
            self.position_size_adjustment == "atr_based"
            and atr_by_symbol
            and symbols
        ):
            # Compute inverse-ATR weights, normalised to sum to 1.
            inv_atrs_raw: List[Optional[float]] = []
            for sym in symbols:
                atr = atr_by_symbol.get(sym)
                inv_atrs_raw.append(1.0 / atr if atr and atr > 0 else None)

            # Fill missing ATRs with the mean of available values so no symbol
            # is silently excluded when ATR data is absent.
            valid = [w for w in inv_atrs_raw if w is not None]
            fallback = float(np.mean(valid)) if valid else 1.0
            inv_atrs_filled: List[float] = [
                w if w is not None else fallback for w in inv_atrs_raw
            ]

            total_weight = sum(inv_atrs_filled)
            if total_weight > 0:
                allocations = {
                    sym: tradeable * (w / total_weight)
                    for sym, w in zip(symbols, inv_atrs_filled)
                }
                alloc_summary = {s: f"${v:.2f}" for s, v in allocations.items()}
                logger.debug(f"ATR-based sizing: {alloc_summary}")
                return allocations

        # Equal-weight fallback (also the default "equal" path)
        per_signal = tradeable / n_signals
        return {sym: per_signal for sym in symbols} if symbols else {}

    def _compute_position_size_scalar(
        self, cash: float, n_signals: int, reserve_pct: float = 0.20
    ) -> float:
        """Backward-compatible scalar wrapper used by run() equal-weight fast path.

        Kept private; callers inside Backtester use _compute_position_size() directly.
        """
        if n_signals <= 0 or cash <= 0:
            return 0.0
        return (cash * (1.0 - self.reserve_pct)) / n_signals

    def _update_equity(self, current_time: datetime):
        """Update equity curve with current portfolio value."""
        # Calculate unrealized P&L from current positions
        # (This method is currently unused; equity is updated directly in run())
        equity = self.current_capital
        self.equity_curve.append(equity)
        self.timestamps.append(current_time)

    def run(self, historical_data: Dict[str, Dict]) -> Dict[str, Any]:
        """
        Run the backtest.
        
        Args:
            historical_data: Dict of {symbol: {prices: [], volumes: [], timestamps: []}}
        
        Returns:
            Dict with 'metrics' (BacktestMetrics.to_dict()) and 'trades' (list of Trade dicts)
        """
        if not historical_data:
            return {
                "metrics": BacktestMetrics().to_dict(),
                "trades": [],
                "error": "No historical data provided"
            }

        # For dry_run=False, fetch data from Alpaca if not provided
        if not self.dry_run and not historical_data:
            raise RuntimeError(
                "Live mode requires Alpaca API access. "
                "Provide historical_data or check API connectivity."
            )

        # Reset state for fresh run
        self.current_capital = self.initial_capital
        self.positions = {}
        self.trades = []
        self.equity_curve = [self.initial_capital]
        self.timestamps = []
        self.trade_pnls = []
        self.trade_durations = []
        self.entry_times = {}
        self.strategy.current_positions = {}

        # Get all timestamps from data (assuming aligned data)
        all_timestamps = []
        for symbol, data in historical_data.items():
            if "timestamps" in data and data["timestamps"]:
                all_timestamps.extend(data["timestamps"])
        all_timestamps = sorted(set(all_timestamps))

        if not all_timestamps:
            # Use current time for each bar
            all_timestamps = [
                datetime.now() + timedelta(days=i)
                for i in range(
                    max(len(d.get("prices", [])) for d in historical_data.values())
                )
            ]

        # Portfolio-level capital budgets (TR-F5).  Computed once from price
        # history before the bar loop so there is no lookahead bias.  Each
        # symbol gets a fractional share of total capital; the share gates how
        # much of current_capital can be directed at that symbol when sizing buy
        # signals.  "equal" mode (default) assigns 1/N to every symbol; any
        # other mode (currently "volatility_based") uses _compute_portfolio_budgets.
        portfolio_budgets: Dict[str, float] = self._compute_portfolio_budgets(
            historical_data
        )

        # Pre-filter to trading days only (one pass). Avoids calling is_trading_day
        # on every bar inside the hot loop and skips all work for weekends/holidays.
        # This was a major source of overhead after trading_calendar was wired in.
        trading_bars = [
            (orig_i, ts)
            for orig_i, ts in enumerate(all_timestamps)
            if is_trading_day(ts)
        ]

        # Strategies that declare supports_indexed_series get zero-copy
        # PrefixView series (bar index plus a reference to the full series) so
        # they can compute rolling indicators once and read value[i] per bar.
        # Every other strategy keeps receiving a freshly sliced list.
        indexed_series = bool(getattr(self.strategy, "supports_indexed_series", False))

        # Iterate only trading bars. Use orig_i for data slicing (prices lists are
        # aligned to the original all_timestamps).
        for bar_idx, (i, timestamp) in enumerate(trading_bars):

            # Build market data for this timestep
            market_data = {}
            for symbol, data in historical_data.items():
                prices = data.get("prices", [])
                volumes = data.get("volumes", [])

                if i < len(prices):
                    # Historical data up to current point
                    if indexed_series:
                        prices_arg = PrefixView(prices, i + 1)
                        volumes_arg = PrefixView(volumes, i + 1) if volumes else []
                    else:
                        prices_arg = prices[:i+1]
                        volumes_arg = volumes[:i+1] if volumes else []
                    market_data[symbol] = {
                        "prices": prices_arg,
                        "volumes": volumes_arg,
                        "entry_price": (
                            data.get("entry_price") or
                            (prices[0] if prices else 0)
                        ),
                        "bar_time": timestamp,
                    }
                    if indexed_series:
                        market_data[symbol]["bar_index"] = i

                    # Add current position info if we have a position
                    if symbol in self.positions:
                        market_data[symbol]["entry_price"] = self.positions[symbol].entry_price

            pos_qty = {sym: pos.quantity for sym, pos in self.positions.items()}
            bar_equity = mark_to_market_equity(
                self.current_capital, pos_qty, market_data
            )
            market_data = attach_portfolio(
                market_data, self.current_capital, bar_equity
            )

            # Get signals from strategy
            signals = self.strategy.generate_signals(market_data)

            # Pre-size buy signals: divide tradeable capital across all buys on
            # this bar so simultaneous signals don't exhaust the portfolio.
            # "equal" mode: equal split.  "atr_based" mode: 1/ATR weighting.
            #
            # Portfolio budget cap (TR-F5): when dynamic_allocation is active,
            # each symbol's effective capital is capped to its portfolio_budgets
            # fraction of current_capital.  This operates *above* the per-signal
            # sizer — it controls how much total capital is available per symbol
            # before position sizing runs.
            buy_signals = [s for s in signals if s.action == "buy"]
            n_buys = len(buy_signals)
            if n_buys > 0:
                if self.position_size_adjustment == "atr_based":
                    # Compute ATR for each buy-signal symbol using price history
                    # up to the current bar (no lookahead).
                    atr_by_symbol: Dict[str, float] = {}
                    for sig in buy_signals:
                        sym_prices = historical_data.get(sig.symbol, {}).get("prices", [])
                        # _compute_atr only reads the trailing 14 day-over-day
                        # changes (15 prices), so hand it that tail, not a copy
                        # of the whole history.
                        prices_so_far = sym_prices[max(0, i - 14):i + 1] if sym_prices else []
                        atr_by_symbol[sig.symbol] = self._compute_atr(prices_so_far)

                    buy_syms = [s.symbol for s in buy_signals]
                    alloc = self._compute_position_size(
                        self.current_capital,
                        n_buys,
                        signal_symbols=buy_syms,
                        atr_by_symbol=atr_by_symbol,
                    )
                else:
                    per_signal_dollars = self._compute_position_size_scalar(
                        self.current_capital, n_buys
                    )
                    alloc = {s.symbol: per_signal_dollars for s in buy_signals}

                # Apply per-symbol portfolio budget cap when dynamic allocation
                # is active.  The cap is the symbol's fractional budget × the
                # current cash balance — ensures a high-volatility symbol cannot
                # consume more than its allotted share even when many signals fire.
                if self.dynamic_allocation != "equal" and portfolio_budgets:
                    for sym in list(alloc.keys()):
                        budget_frac = portfolio_budgets.get(sym, 1.0 / max(n_buys, 1))
                        cap = self.current_capital * budget_frac
                        alloc[sym] = min(alloc[sym], cap)

                for signal in signals:
                    if signal.action == "buy":
                        if getattr(signal, "qty_is_shares", False) and signal.quantity > 0:
                            # Meta family clips already set a whole-share count.
                            continue
                        if signal.quantity <= 0:
                            # No sizing hint — use full equal-weight allocation.
                            dollars = alloc.get(signal.symbol, 0.0)
                            signal.quantity = (
                                dollars / signal.price if signal.price > 0 else 0.0
                            )
                        elif 0.0 < signal.quantity <= 1.0:
                            # Fractional weight in (0, 1] from MetaStrategy's
                            # regime confidence.  Scale the equal-weight dollar
                            # allocation by this factor so high-confidence
                            # regimes get a full allocation and low-confidence
                            # ones get a proportionally smaller position.
                            dollars = alloc.get(signal.symbol, 0.0) * signal.quantity
                            signal.quantity = (
                                dollars / signal.price if signal.price > 0 else 0.0
                            )

            # Process signals
            for signal in signals:
                self._process_signal(signal, timestamp)

            # Sync strategy's position view with the backtester's actual filled state.
            # Strategies emit buy signals with quantity=0 and the backtester sizes them;
            # without this sync, strategy.get_position() always returns 0, blocking sells.
            self.strategy.current_positions = {
                sym: pos.quantity for sym, pos in self.positions.items()
            }

            # ── Time-based exit: auto-liquidate positions held longer than max_hold_days ──
            if self.max_hold_days > 0:
                for symbol in list(self.positions.keys()):
                    if symbol in self.entry_times:
                        held_days = (timestamp - self.entry_times[symbol]).days
                        if held_days > self.max_hold_days:
                            position = self.positions[symbol]
                            sym_prices = historical_data.get(symbol, {}).get("prices", [])
                            current_price = sym_prices[i] if i < len(sym_prices) else position.entry_price
                            sell_signal = TradeSignal(
                                symbol=symbol,
                                action="sell",
                                quantity=position.quantity,
                                price=current_price,
                                reason=f"max_hold_{held_days}d",
                                timestamp=timestamp,
                            )
                            self._process_signal(sell_signal, timestamp)
                            # Re-sync after processing this exit
                            self.strategy.current_positions = {
                                s: p.quantity for s, p in self.positions.items()
                            }

            # Update equity using the current bar's price (not a frozen final price).
            # Using the final-bar price for all bars is a lookahead bug: positions
            # entered above the terminal price produce permanently negative unrealized
            # P&L, collapsing equity to ~0 even when the portfolio holds real value.
            market_value = 0.0
            for symbol, position in self.positions.items():
                sym_prices = historical_data.get(symbol, {}).get("prices", [])
                # fallback to entry_price (not 0.0) if price data runs out
                current_price = sym_prices[i] if i < len(sym_prices) else position.entry_price
                market_value += position.quantity * current_price

            equity = self.current_capital + market_value
            self.equity_curve.append(equity)
            self.timestamps.append(timestamp)

        # Force-liquidate any positions still open at the end of the series.
        # This converts unrealized P&L into realized cash so that total_return
        # and final_capital reflect the true portfolio value rather than just
        # the cash balance.  Strategies like momentum that rarely sell can
        # otherwise show -100% simply because all capital is deployed.
        final_timestamp = self.timestamps[-1] if self.timestamps else datetime.now()
        for symbol, position in list(self.positions.items()):
            sym_prices = historical_data.get(symbol, {}).get("prices", [])
            # Walk backward to find the last valid (non-NaN) price — yfinance
            # can return today's incomplete bar with NaN OHLC, and using that
            # as the liquidation price cascades NaN through all metrics.
            final_price = position.entry_price  # fallback
            if sym_prices:
                for p in reversed(sym_prices):
                    if p == p:  # NaN is the only value where x != x
                        final_price = p
                        break
            sell_qty = position.quantity
            proceeds = sell_qty * final_price
            pnl = proceeds - (sell_qty * position.entry_price)
            self.current_capital += proceeds
            self.trade_pnls.append(pnl)
            reason = "end-of-series liquidation"
            self.trades.append(Trade(
                symbol=symbol,
                action="sell",
                quantity=sell_qty,
                price=final_price,
                timestamp=final_timestamp,
                pnl=pnl,
                reason=reason,
                is_partial=False,
                qty_remaining=0.0,
                exit_kind=classify_exit_kind(reason, False),
                strategy_family=infer_strategy_family(self.strategy, reason),
            ))
            del self.positions[symbol]
        # Rewrite the final equity point to match the now-realized cash balance
        if self.equity_curve:
            self.equity_curve[-1] = self.current_capital

        # Calculate final metrics
        metrics = self._calculate_metrics()

        # Convert trades to dicts (include TR-PERF-LOG enrichment fields)
        trades_dict = [
            {
                "symbol": t.symbol,
                "action": t.action,
                "quantity": t.quantity,
                "price": t.price,
                "timestamp": t.timestamp.isoformat(),
                "pnl": t.pnl,
                "reason": t.reason,
                "is_partial": t.is_partial,
                "qty_remaining": t.qty_remaining,
                "exit_kind": t.exit_kind,
                "strategy_family": t.strategy_family,
            }
            for t in self.trades
        ]

        return {
            "metrics": metrics.to_dict(),
            "trades": trades_dict,
            "equity_curve": self.equity_curve,
            "timestamps": [t.isoformat() for t in self.timestamps]
        }

    def run_live(
        self,
        symbols: List[str],
        start_date: datetime,
        end_date: datetime,
        timeframe: str = "1Day"
    ) -> Dict[str, Any]:
        """
        Run backtest by fetching live data from Alpaca (dry_run=False).
        
        Args:
            symbols: List of stock symbols.
            start_date: Start date for historical data.
            end_date: End date for historical data.
            timeframe: Bar timeframe (e.g., "1Day", "1Hour").
        
        Returns:
            Dict with 'metrics' and 'trades'.
        """
        historical_data = self._fetch_historical_from_alpaca(
            symbols, start_date, end_date, timeframe
        )
        return self.run(historical_data)


def create_sample_data(
    symbols: List[str] = None,
    days: int = 100,
    start_price: float = 100.0
) -> Dict[str, Dict]:
    """Create sample historical data for dry-run testing."""
    if symbols is None:
        symbols = ["AAPL", "MSFT", "GOOGL"]

    np.random.seed(42)
    data = {}

    for symbol in symbols:
        # Generate random walk prices
        returns = np.random.normal(0.001, 0.02, days)
        prices = [start_price]
        for r in returns:
            prices.append(prices[-1] * (1 + r))

        volumes = np.random.uniform(1e6, 10e6, days).tolist()

        data[symbol] = {
            "prices": prices,
            "volumes": volumes
        }

    return data


def main():
    """Command-line interface for backtester."""
    parser = argparse.ArgumentParser(description="Run backtest on a strategy")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Use static sample data (default: True)"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        default=False,
        help="Fetch data from Alpaca paper API"
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["AAPL", "MSFT", "GOOGL"],
        help="Stock symbols to backtest"
    )
    parser.add_argument(
        "--days",
        type=int,
        default=100,
        help="Number of days of historical data"
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=10000.0,
        help="Initial capital"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/alpaca.json",
        help="Path to Alpaca config"
    )

    args = parser.parse_args()

    # Create strategy
    from strategies.mean_reversion import MeanReversionStrategy

    config = {
        "rsi_period": 14,
        "rsi_oversold": 30,
        "rsi_overbought": 70,
        "bb_length": 20,
        "bb_std": 2.0,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
        "stop_loss_percent": 5.0,
        "take_profit_percent": 8.0
    }

    strategy = MeanReversionStrategy(config)

    # Create backtester
    backtester = Backtester(
        strategy=strategy,
        dry_run=args.dry_run and not args.live,
        initial_capital=args.capital,
        config_path=args.config
    )

    # Run backtest
    if args.live and not args.dry_run:
        from datetime import datetime, timedelta
        end_date = datetime.now()
        start_date = end_date - timedelta(days=args.days)
        result = backtester.run_live(
            symbols=args.symbols,
            start_date=start_date,
            end_date=end_date,
            timeframe="1Day"
        )
    else:
        historical_data = create_sample_data(
            symbols=args.symbols,
            days=args.days
        )
        result = backtester.run(historical_data)

    # Print results
    print("\n" + "="*60)
    print("BACKTEST RESULTS")
    print("="*60)

    metrics = result["metrics"]
    print("\n📊 Performance Metrics:")
    print(f"   Initial Capital:    ${metrics['initial_capital']:,.2f}")
    print(f"   Final Capital:      ${metrics['final_capital']:,.2f}")
    print(f"   Total Return:       {metrics['total_return']:.2f}%")
    print(f"   Sharpe Ratio:       {metrics['sharpe_ratio']:.2f}")
    print(f"   Max Drawdown:       {metrics['max_drawdown']:.2f}%")
    print(f"   Win Rate:           {metrics['win_rate']:.2f}%")
    print(f"   Profit Factor:      {metrics['profit_factor']:.2f}")
    print(f"   Avg Trade Duration: {metrics['avg_trade_duration_seconds']:.1f} seconds")

    print("\n📈 Trade Statistics:")
    print(f"   Total Trades:       {metrics['total_trades']}")
    print(f"   Winning Trades:     {metrics['winning_trades']}")
    print(f"   Losing Trades:      {metrics['losing_trades']}")

    trades = result.get("trades", [])
    print(f"\n📋 Executed Trades ({len(trades)}):")
    for trade in trades[-10:]:  # Show last 10 trades
        print(f"   {trade['timestamp'][:10]} | {trade['action'].upper():4} | "
              f"{trade['symbol']:6} | Qty: {trade['quantity']:6.2f} | "
              f"Price: ${trade['price']:.2f} | P&L: ${trade['pnl']:.2f}")

    print("\n" + "="*60)

    return result


if __name__ == "__main__":
    main()
