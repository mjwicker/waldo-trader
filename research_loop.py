#!/usr/bin/env python3
"""
research_loop.py — Autonomous Strategy Iteration Loop

Inspired by Karpathy's nanochat autoresearch but for trading.
Loads strategy parameter variants, runs backtests, compares to champion,
and iteratively improves the strategy.

Usage:
    CLI:  python research_loop.py --strategy mean_reversion --runs 10
          python research_loop.py --per-candidate --runs 10
    Module: from research_loop import ResearchLoop; loop.run()
             loop.run_per_candidate()  # routes each symbol to its best family
"""

import argparse
import hashlib
import json
import random
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import pandas as pd
import numpy as np

# Local imports
from logging_utils import WaldoTraderLogger, ACTIVITY_LOG_PATH, emit_event  # noqa: E402

# Defaults to logs/activity.md. Name kept as WIKI_LOG_PATH so existing tests can patch it.
WIKI_LOG_PATH = ACTIVITY_LOG_PATH
from prepare import (
    SIMULATED_CAPITAL,
    download_data,
    GROWTH_TICKERS,
    STABLE_TICKERS,
    load_screened_tickers,
)
from regime_classifier import classify_candidates, strategy_family_for_regime
from research.trade_profile import compute_trade_profile

_logger = WaldoTraderLogger("research_loop")

# Constants
VARIANTS_DIR = Path("strategies/variants")
RESULTS_DIR = Path("results")
TSV_DIR = Path("results")
BACKTEST_TIMEOUT_SECONDS = 300  # 5 minutes per backtest run
DEFAULT_STRATEGY = "mean_reversion"

# Keys actually consumed by _build_strategy_instance() per strategy family.
# Variants whose changes dict has zero recognised keys silently collapse to
# default parameters (identical hash to every other such variant).  Filtering
# them out at load time surfaces the problem rather than hiding it.
_RECOGNIZED_KEYS: Dict[str, Set[str]] = {
    "mean_reversion": {
        # bb_length is the key consumed by MeanReversionStrategy (bb_period was a stale alias)
        "rsi_period", "rsi_oversold", "rsi_overbought", "bb_length", "bb_std",
        "macd_fast", "macd_slow", "macd_signal",
        "stop_loss_percent", "take_profit_percent",
        "take_profit",  # alias used by parameter_v1_rsi_25.json
        "volume_confirmation", "min_volume_ratio", "volume_window",
        # Multi-timeframe alignment (TR-F3)
        "multi_timeframe", "timeframes",
        # Execution-layer sizing (TR-F4)
        "position_size_adjustment",
        # Portfolio-level dynamic allocation (TR-F5)
        "dynamic_allocation", "growth_base",
        # Composite-score weights (metric_* variants)
        "weights",
        # Research meta-params (TR-F6): control loop behaviour, not strategy params
        "focus_strategy", "min_improvement",
        # Keltner Channel band type (T-TRADER-KELTNER-1): config-driven alternate
        # to Bollinger, not a separate strategy family. Keep these out of
        # Bollinger-only variant JSONs and vice versa.
        "band_type", "keltner_ema_period", "keltner_atr_period", "keltner_mult",
    },
    "momentum": {
        "fast_ma", "slow_ma", "momentum_period", "min_momentum",
        "atr_period", "volume_sma_period", "exit_cooldown_days",
        "stop_loss_percent",
        # Trail-stop rework (RFC resolved 2026-07-17): expose the gain-retracement
        # trail % and the partial-trim fraction to the research mutation space.
        "trailing_stop_pct", "trim_fraction",
        # Dust floor (T-TRIM-FLOOR-1, 2026-07-24): forces a full close instead
        # of an endless partial trim once the remainder is economically dead.
        "min_position_value",
        # Cross-sectional momentum (T-TRADER-XSMOM-1): rank-the-basket
        # reformulation of naked single-asset momentum, gated to entries only.
        "cross_sectional", "xs_lookback", "xs_top_n",
    },
}


# ──────────────────────────── Composite Score ────────────────────────────────
# Mirrors the formula in autoresearch/run_backtest_experiment.py.
# Defined here (not imported) to avoid a circular import — run_backtest_experiment
# imports _run_real_backtest and _convert_yfinance_to_backtest_format from this module.

# Activity-bonus floor/ceiling (T-TRADER-ENTRY-1): a strategy trading at
# ~1x/year scores near-zero on the activity term; 24+x/year gets full credit.
# These are trade FREQUENCY bounds, not a target — anything at or above the
# ceiling is treated as "active enough", it does not need to trade more.
_ACTIVITY_FLOOR_TRADES_PER_YEAR = 1.0
_ACTIVITY_CEILING_TRADES_PER_YEAR = 24.0


def _activity_factor(trades_per_year: float | None) -> float:
    """Map a trades/year figure to a [0, 1] activity credit.

    Returns 1.0 (full credit, no penalty) when trades_per_year is None — this
    keeps existing call sites that don't have trade-frequency data on hand
    (e.g. legacy index rows without a trade_profile) backward compatible
    instead of silently zeroing their score.
    """
    if trades_per_year is None:
        return 1.0
    span = _ACTIVITY_CEILING_TRADES_PER_YEAR - _ACTIVITY_FLOOR_TRADES_PER_YEAR
    return min(max((trades_per_year - _ACTIVITY_FLOOR_TRADES_PER_YEAR) / span, 0.0), 1.0)


def _composite_score(
    sharpe: float,
    max_drawdown_pct: float,
    profit_factor: float,
    weights: dict[str, float] | None = None,
    win_rate: float = 0.0,
    sortino: float | None = None,
    trades_per_year: float | None = None,
) -> float:
    """
    Composite score for a backtest result.

    Default (no weights): sharpe * (1 - max_drawdown_fraction) * profit_factor
    * activity_factor.

    With weights dict (from variant config "changes.weights"): weighted sum of
    normalized metric components. Each component is scaled to [0, 1] before
    weighting so the weights are meaningful across metrics with different ranges.
    Supported weight keys: "sharpe", "profit_factor", "win_rate",
    "drawdown_penalty", "sortino", "activity". Unknown keys are silently
    ignored.

    Args:
        sharpe: Annualized Sharpe ratio.
        max_drawdown_pct: Max drawdown as a percentage (e.g. 12.5 = 12.5%).
        profit_factor: Total wins / total losses (0.0 if no losing trades).
        weights: Optional dict mapping metric name → weight (should sum to ~1.0).
        win_rate: Fraction of winning trades (0–1). Used only when weights provided.
        sortino: Annualized Sortino ratio. Falls back to sharpe if None.
        trades_per_year: Trade frequency (from trade_profile's "trades_per_year",
            the field already computed by compute_trade_profile()). None means
            "unknown" — treated as full activity credit for backward
            compatibility (T-TRADER-ENTRY-1: added so the composite score
            stops rewarding strategies that generate ~0 trades/year with the
            "fewer trades → lower drawdown → higher score" loophole; see
            _activity_factor).

    Returns:
        Composite score >= 0.0. Returns 0.0 for degenerate inputs.
    """
    if sharpe <= 0:
        return 0.0
    dd_fraction = min(max(max_drawdown_pct, 0.0), 100.0) / 100.0
    pf_capped = min(profit_factor, 10.0) if profit_factor != float("inf") else 10.0
    if pf_capped <= 0:
        return 0.0

    activity = _activity_factor(trades_per_year)

    if not weights:
        # Default multiplicative formula — backward compatible, now gated by
        # the activity factor so a never-trades variant can't win on an
        # inflated profit_factor/near-zero drawdown alone (T-TRADER-ENTRY-1).
        return max(sharpe * (1.0 - dd_fraction) * pf_capped * activity, 0.0)

    # Weighted-sum path: normalize each metric to [0, 1] then apply weights.
    # Sharpe/Sortino capped at 3.0 ("excellent" threshold); PF normalized to 10.
    effective_sortino = sortino if sortino is not None else sharpe
    components: dict[str, float] = {
        "sharpe": min(max(sharpe, 0.0), 3.0) / 3.0,
        "profit_factor": pf_capped / 10.0,
        "win_rate": min(max(win_rate, 0.0), 1.0),
        "drawdown_penalty": 1.0 - dd_fraction,
        "sortino": min(max(effective_sortino, 0.0), 3.0) / 3.0,
        "activity": activity,
    }
    score = sum(weights.get(k, 0.0) * v for k, v in components.items())
    return max(score, 0.0)


# ======================= REAL BACKTEST ENGINE =======================
# Uses the actual Backtester from backtest.py with yfinance historical data.

def _convert_yfinance_to_backtest_format(market_data_df: Dict) -> Dict[str, Dict]:
    """
    Convert yfinance DataFrame dict to Backtester format.
    
    yfinance returns: {symbol: DataFrame with columns [Open, High, Low, Close, Volume, Adj Close]}
    Backtester expects: {symbol: {prices: [], volumes: [], timestamps: []}}
    """
    result = {}
    for symbol, df in market_data_df.items():
        if df is None or df.empty:
            continue
        timestamps = []
        if isinstance(df.index, pd.DatetimeIndex):
            timestamps = df.index.tolist()
        elif 'Date' in df.columns:
            timestamps = pd.to_datetime(df['Date']).tolist()
        
        close_col = 'Close' if 'Close' in df.columns else ('Adj Close' if 'Adj Close' in df.columns else df.columns[0])
        closes = df[close_col].tolist() if close_col in df.columns else []
        volumes = df['Volume'].tolist() if 'Volume' in df.columns else [1.0] * len(closes)
        
        result[symbol] = {
            "prices": [float(c) for c in closes],
            "volumes": [float(v) for v in volumes],
            "timestamps": timestamps  # Keep as pd.Timestamp objects for Backtester
        }
    return result


def _build_strategy_instance(variant_config: Dict):
    """Build a strategy instance from variant config."""
    strategy_name = variant_config.get("strategy", "mean_reversion")
    changes = variant_config.get("changes", {})

    # TR-4: meta-strategy genome → MetaStrategy (full portfolio router)
    if strategy_name == "meta" or isinstance(variant_config.get("meta_config"), dict):
        from strategies.meta import MetaStrategy
        from strategies.meta_config import normalize_meta_config

        raw_meta = variant_config.get("meta_config")
        if not isinstance(raw_meta, dict):
            # Allow flat meta knobs in changes for lightweight tests
            raw_meta = changes if changes else {}
        return MetaStrategy(normalize_meta_config(raw_meta))
    
    if strategy_name == "momentum" or "fast_ma" in changes or "slow_ma" in changes:
        from strategies.momentum import MomentumStrategy
        config = {
            "fast_ma": changes.get("fast_ma", 50),
            "slow_ma": changes.get("slow_ma", 200),
            "momentum_period": changes.get("momentum_period", 20),
            "min_momentum": changes.get("min_momentum", 1.05),
            "volume_sma_period": changes.get("volume_sma_period", 20),
            "atr_period": changes.get("atr_period", 14),
            # stop_loss_percent was already listed in _RECOGNIZED_KEYS but never
            # actually threaded through here — a variant's stop_loss_percent
            # mutation silently had no effect, always falling back to
            # MomentumStrategy's class default (8.0). Fixed alongside adding
            # trailing_stop_pct/trim_fraction so the new params don't repeat
            # the same silent-no-op gap (2026-07-17).
            "stop_loss_percent": changes.get("stop_loss_percent", 8.0),
            "trailing_stop_pct": changes.get("trailing_stop_pct", 5.0),
            "trim_fraction": changes.get("trim_fraction", 0.4),
            # Dust floor (T-TRIM-FLOOR-1, 2026-07-24): below this remaining
            # $ value, a trim converts to a full close instead of decaying
            # the position toward zero forever.
            "min_position_value": changes.get("min_position_value", 5.0),
            # Cross-sectional momentum (T-TRADER-XSMOM-1) — threaded through
            # here or these keys silently no-op, same failure mode as
            # stop_loss_percent's history noted above.
            "cross_sectional": changes.get("cross_sectional", False),
            "xs_lookback": changes.get("xs_lookback", 20),
            "xs_top_n": changes.get("xs_top_n", 5),
        }
        return MomentumStrategy(config)
    else:
        from strategies.mean_reversion import MeanReversionStrategy
        config = {
            "rsi_period": changes.get("rsi_period", 14),
            "rsi_oversold": changes.get("rsi_oversold", 30),
            "rsi_overbought": changes.get("rsi_overbought", 70),
            "bb_length": changes.get("bb_length", 20),
            "bb_std": changes.get("bb_std", 2.0),
            "macd_fast": changes.get("macd_fast", 12),
            "macd_slow": changes.get("macd_slow", 26),
            "macd_signal": changes.get("macd_signal", 9),
            "stop_loss_percent": changes.get("stop_loss_percent", 5.0),
            "take_profit_percent": changes.get("take_profit_percent", 8.0),
            "volume_confirmation": changes.get("volume_confirmation", False),
            "min_volume_ratio": changes.get("min_volume_ratio", 1.5),
            "volume_window": changes.get("volume_window", 20),
            # Multi-timeframe alignment (TR-F3)
            "multi_timeframe": changes.get("multi_timeframe", False),
            "timeframes": changes.get("timeframes", ["daily"]),
            # Keltner Channel band type (T-TRADER-KELTNER-1) — see _RECOGNIZED_KEYS
            # comment above; threaded through here or these keys silently no-op,
            # same failure mode as stop_loss_percent's history noted above.
            "band_type": changes.get("band_type", "bollinger"),
            "keltner_ema_period": changes.get("keltner_ema_period", 20),
            "keltner_atr_period": changes.get("keltner_atr_period", 10),
            "keltner_mult": changes.get("keltner_mult", 2.0),
        }
        return MeanReversionStrategy(config)


def _run_walk_forward_split(
    variant_config: Dict, hist_data: Dict[str, Dict], train_frac: float = 0.7
) -> Dict[str, Any]:
    """Anchored train/test split for walk-forward validation (T-TRADER-WALKFWD-1).

    Not a lookahead-bias fix — Backtester.run() already processes bars
    strictly sequentially (see backtest.py). This checks something different:
    whether a variant's already-chosen parameters (mutation/exploration already
    happens at the ResearchLoop iteration level, not here) hold up on a later,
    genuinely unseen chunk of history, the same "build/tune on an older chunk,
    test on a newer chunk" idea from the external mass-backtest research that
    motivated this.

    Builds a FRESH strategy instance and a FRESH Backtester per split —
    MomentumStrategy keeps per-symbol state (entry_prices/peak_prices/
    last_exit_time) across bars that Backtester.run() does NOT reset (it only
    resets its own state and strategy.current_positions), so reusing one
    strategy object across both splits would leak in-sample state into the
    out-of-sample run.

    Single anchored split, not multi-fold rolling — real cached history is
    ~1250 bars/symbol (5y CSVs), so a 70/30 split leaves ~375 test bars, thin
    enough that this is a sanity gate, not a precise score.
    """
    from backtest import Backtester

    train_data: Dict[str, Dict] = {}
    test_data: Dict[str, Dict] = {}
    for symbol, data in hist_data.items():
        prices = data.get("prices", [])
        n = len(prices)
        if n < 20:  # too short to split into two meaningful halves
            continue
        split_idx = int(n * train_frac)
        if split_idx < 10 or (n - split_idx) < 10:
            continue
        train_data[symbol] = {
            "prices": prices[:split_idx],
            "volumes": data.get("volumes", [])[:split_idx],
            "timestamps": data.get("timestamps", [])[:split_idx],
        }
        test_data[symbol] = {
            "prices": prices[split_idx:],
            "volumes": data.get("volumes", [])[split_idx:],
            "timestamps": data.get("timestamps", [])[split_idx:],
        }

    changes = variant_config.get("changes", {})

    def _score(split_data: Dict[str, Dict]) -> Optional[float]:
        if not split_data:
            return None
        strategy = _build_strategy_instance(variant_config)
        bt = Backtester(
            strategy=strategy,
            dry_run=True,
            initial_capital=SIMULATED_CAPITAL,
            position_size_adjustment=changes.get("position_size_adjustment", "equal"),
            dynamic_allocation=changes.get("dynamic_allocation", "equal"),
            growth_base=float(changes.get("growth_base", 1.0)),
        )
        result = bt.run(split_data)
        return result.get("metrics", {}).get("sharpe_ratio", 0.0)

    is_sharpe = _score(train_data)
    oos_sharpe = _score(test_data)

    is_oos_ratio = None
    if is_sharpe is not None and oos_sharpe is not None and is_sharpe != 0:
        is_oos_ratio = oos_sharpe / is_sharpe

    return {"is_sharpe": is_sharpe, "oos_sharpe": oos_sharpe, "is_oos_ratio": is_oos_ratio}


def _bootstrap_stress_test(
    trades: List[Dict[str, Any]], n_resamples: int = 500, seed: int = 42
) -> Dict[str, Any]:
    """Post-hoc robustness check via trade-P&L reshuffling — no backtest re-run
    needed (T-TRADER-BOOTSTRAP-1).

    Resamples the realized trade P&L sequence with replacement `n_resamples`
    times, rebuilds a cumulative equity path from SIMULATED_CAPITAL for each
    resample, and reports outcome percentiles across resamples. Mirrors the
    external mass-backtest research methodology that motivated this: reshuffle
    realized trades to see whether a result depended on the one lucky sequence
    the market actually produced, or holds up across alternate orderings too.

    Caveat: operates on realized trade P&L only, not the per-bar equity curve
    Backtester._calculate_metrics uses for its own Sharpe/max-drawdown — a
    bootstrap Sharpe here would not be directly comparable to result["sharpe"].
    Report percentile outcomes (terminal return, drawdown) instead of a
    bootstrap Sharpe, and treat this as an additive robustness signal, not a
    replacement for the existing composite_score.
    """
    pnls = [t.get("pnl", 0.0) for t in trades if t.get("action") == "sell"]
    if not pnls:
        return {
            "bootstrap_n": 0,
            "bootstrap_p05_return_pct": None,
            "bootstrap_prob_loss": None,
            "bootstrap_median_max_drawdown_pct": None,
        }

    rng = random.Random(seed)
    n = len(pnls)
    terminal_returns: List[float] = []
    max_drawdowns: List[float] = []
    for _ in range(n_resamples):
        equity = SIMULATED_CAPITAL
        peak = equity
        max_dd = 0.0
        for _i in range(n):
            equity += pnls[rng.randrange(n)]
            peak = max(peak, equity)
            if peak > 0:
                max_dd = max(max_dd, (peak - equity) / peak)
        terminal_returns.append((equity - SIMULATED_CAPITAL) / SIMULATED_CAPITAL * 100.0)
        max_drawdowns.append(max_dd * 100.0)

    terminal_returns.sort()
    max_drawdowns.sort()
    p05_idx = max(0, int(0.05 * n_resamples) - 1)
    median_idx = n_resamples // 2

    return {
        "bootstrap_n": n_resamples,
        "bootstrap_p05_return_pct": round(terminal_returns[p05_idx], 4),
        "bootstrap_prob_loss": round(sum(1 for r in terminal_returns if r < 0) / n_resamples, 4),
        "bootstrap_median_max_drawdown_pct": round(max_drawdowns[median_idx], 4),
    }


def _run_real_backtest(
    variant_config: Dict, market_data: Dict, run_id: str, walk_forward: bool = False
) -> Dict[str, Any]:
    """Run a real backtest using the Backtester class.

    walk_forward=True additionally runs the anchored train/test split
    (_run_walk_forward_split) — off by default so it doesn't add cost to
    every existing call site; see the WaldoTrader thread's plan for why this
    is opt-in rather than always-on (roughly 2x the backtest cost per call,
    which multiplies across a 16-iteration x N-variant sweep). Bootstrap
    stress-testing (_bootstrap_stress_test) is always run when trades exist —
    it's cheap (pure resampling of an already-computed trade list, no new
    backtest), so there's no reason to gate it.
    """
    try:
        from backtest import Backtester

        hist_data = _convert_yfinance_to_backtest_format(market_data)
        
        if not hist_data:
            return {
                "run_id": run_id,
                "strategy": variant_config.get("strategy", "unknown"),
                "params_hash": _hash_params(variant_config.get("changes", {})),
                "timestamp": datetime.now().isoformat(),
                "status": "error",
                "error": "No market data available"
            }
        
        strategy = _build_strategy_instance(variant_config)
        changes = variant_config.get("changes", {})
        position_size_adjustment = changes.get("position_size_adjustment", "equal")
        dynamic_allocation = changes.get("dynamic_allocation", "equal")
        growth_base = float(changes.get("growth_base", 1.0))
        backtester = Backtester(
            strategy=strategy,
            dry_run=True,
            initial_capital=SIMULATED_CAPITAL,
            position_size_adjustment=position_size_adjustment,
            dynamic_allocation=dynamic_allocation,
            growth_base=growth_base,
        )
        result = backtester.run(hist_data)
        
        metrics = result.get("metrics", {})
        trades = result.get("trades", [])
        
        win_trades = [t for t in trades if t.get("pnl", 0) > 0]
        loss_trades = [t for t in trades if t.get("pnl", 0) <= 0]
        total_wins = sum(t.get("pnl", 0) for t in win_trades)
        total_losses = abs(sum(t.get("pnl", 0) for t in loss_trades))
        profit_factor = total_wins / total_losses if total_losses > 0 else float('inf')
        win_rate = len(win_trades) / len(trades) if trades else 0.0
        
        equity_curve = result.get("equity_curve", [SIMULATED_CAPITAL])
        equity_timestamps = result.get("timestamps", [])

        # Hash meta_config when present so TR-4 genomes are identifiable in indexes.
        hash_payload = (
            variant_config.get("meta_config")
            if isinstance(variant_config.get("meta_config"), dict)
            else variant_config.get("changes", {})
        )

        # BacktestMetrics.to_dict uses avg_trade_duration_seconds (not avg_trade_duration).
        avg_dur = metrics.get(
            "avg_trade_duration_seconds",
            metrics.get("avg_trade_duration", 0.0),
        )
        trade_profile = compute_trade_profile(trades)

        # Bootstrap stress test (T-TRADER-BOOTSTRAP-1): always run when trades
        # exist — cheap, pure resampling of the trade list already computed
        # above, no new backtest. See _bootstrap_stress_test docstring for why
        # this is not directly comparable to `sharpe` above.
        bootstrap = _bootstrap_stress_test(trades) if trades else {
            "bootstrap_n": 0,
            "bootstrap_p05_return_pct": None,
            "bootstrap_prob_loss": None,
            "bootstrap_median_max_drawdown_pct": None,
        }

        # Walk-forward validation (T-TRADER-WALKFWD-1): opt-in only — see
        # _run_real_backtest docstring for the cost rationale.
        walk_forward_result = (
            _run_walk_forward_split(variant_config, hist_data) if walk_forward else {
                "is_sharpe": None, "oos_sharpe": None, "is_oos_ratio": None,
            }
        )

        return {
            "run_id": run_id,
            "strategy": variant_config.get("strategy", "unknown"),
            "params_hash": _hash_params(hash_payload or {}),
            "timestamp": datetime.now().isoformat(),
            "capital": SIMULATED_CAPITAL,
            "final_value": equity_curve[-1] if equity_curve else SIMULATED_CAPITAL,
            "total_return": metrics.get("total_return", 0.0),
            "sharpe": metrics.get("sharpe_ratio", 0.0),
            "max_drawdown": metrics.get("max_drawdown", 0.0),
            "profit_factor": profit_factor,
            "win_rate": win_rate,
            "num_trades": len(trades),
            "avg_trade_duration": avg_dur,
            "equity_curve": equity_curve,
            "equity_timestamps": equity_timestamps,
            "trades": trades,
            "trade_profile": trade_profile,
            "variant_config": variant_config,
            "status": "completed",
            **bootstrap,
            **walk_forward_result,
        }
    except Exception as e:
        import traceback
        return {
            "run_id": run_id,
            "strategy": variant_config.get("strategy", "unknown"),
            "params_hash": _hash_params(variant_config.get("changes", {})),
            "timestamp": datetime.now().isoformat(),
            "status": "error",
            "error": str(e),
            "traceback": traceback.format_exc()
        }

def _hash_params(params: Dict) -> str:
    """Create a short hash of parameters for identification."""
    param_str = json.dumps(params, sort_keys=True)
    return hashlib.md5(param_str.encode()).hexdigest()[:8]


def _compute_per_symbol_scores(trades: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Compute per-symbol trade statistics from a portfolio backtest's trades list.

    Groups sell trades by symbol and computes win_rate, profit_factor, and net_pnl
    for each.  Used only for analysis logging — scoring always uses the
    portfolio-level Sharpe from the combined equity curve (TR-1).

    Args:
        trades: List of trade dicts from Backtester.run() (each has 'symbol',
                'action', and 'pnl' keys).

    Returns:
        Dict mapping symbol → {num_trades, win_rate, profit_factor, net_pnl}.
        Returns an empty dict if trades is empty or None.
    """
    if not trades:
        return {}

    symbol_pnls: Dict[str, List[float]] = {}
    for trade in trades:
        if trade.get("action") != "sell":
            continue
        sym = trade.get("symbol")
        if not sym:
            continue
        symbol_pnls.setdefault(sym, []).append(float(trade.get("pnl", 0.0)))

    per_sym: Dict[str, Dict[str, Any]] = {}
    for symbol, pnls in symbol_pnls.items():
        if not pnls:
            continue
        wins = [p for p in pnls if p > 0]
        losses = [p for p in pnls if p <= 0]
        total_wins = sum(wins)
        total_losses = abs(sum(losses))
        if total_losses > 0:
            pf: float = total_wins / total_losses
        elif total_wins > 0:
            pf = float("inf")
        else:
            pf = 0.0
        per_sym[symbol] = {
            "num_trades": len(pnls),
            "win_rate": len(wins) / len(pnls),
            "profit_factor": pf,
            "net_pnl": sum(pnls),
        }
    return per_sym


# ======================= BACKTEST WRAPPER WITH TIMEOUT =======================

def run_backtest_with_timeout(
    variant_config: Dict,
    market_data: Dict,
    run_id: str,
    timeout: int = BACKTEST_TIMEOUT_SECONDS
) -> Tuple[Dict[str, Any], bool]:
    """Run real backtest with a fixed time budget."""
    from concurrent.futures import TimeoutError
    
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_run_real_backtest, variant_config, market_data, run_id)
        try:
            result = future.result(timeout=timeout)
            return result, True
        except TimeoutError:
            return {
                "run_id": run_id,
                "strategy": variant_config.get("strategy", "unknown"),
                "params_hash": _hash_params(variant_config.get("changes", {})),
                "timestamp": datetime.now().isoformat(),
                "status": "timeout",
                "error": f"Backtest exceeded {timeout}s timeout"
            }, False


# ======================= RESEARCH LOOP =======================

class ResearchLoop:
    """
    Autonomous research loop for strategy iteration.

    Loads variants, runs backtests, compares to champion,
    and logs results for human review.
    """

    # ── Run-time guard constants ──────────────────────────────────────────
    _DEFAULT_MAX_RUNS = 50        # hard cap for --runs in full mode (run_meta/run_per_candidate only)
    _DEFAULT_MAX_GRID = 200       # max auto-generated grid variants

    # run()'s preserve/explore/exploit schedule (TR-x, 2026-07-25). Fixed counts,
    # not a proportion of --runs: preserve is a single deterministic rerun per
    # variant (results are byte-identical every time since no RNG is used in
    # that mode — 10 reps was pure recompute waste, not more information).
    # explore/exploit trimmed from 10/30 to keep total backtests (schedule x
    # variants) within reach of consumer-grade hardware. --runs/--max-runs do
    # NOT affect run() any more; they still apply to run_meta()/run_per_candidate().
    _PRESERVE_RUNS = 1
    _EXPLORE_RUNS = 5
    _EXPLOIT_RUNS = 10

    def __init__(
        self,
        strategy_name: str = DEFAULT_STRATEGY,
        runs: int = 10,
        champion_threshold: float = 0.0,
        output_dir: Path = RESULTS_DIR,
        max_runs: int = _DEFAULT_MAX_RUNS,
        max_grid_variants: int = _DEFAULT_MAX_GRID,
    ):
        self.strategy_name = strategy_name
        self._max_grid_variants = max_grid_variants
        self.champion_threshold = champion_threshold
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # Cap runs to prevent duration creep from high --runs values
        if runs > max_runs:
            print(
                f"WARNING: --runs={runs} exceeds max_runs cap of {max_runs}. "
                f"Capping at {max_runs} runs to prevent duration creep."
            )
            self.runs = max_runs
        else:
            self.runs = runs

        # State
        self.champion_score = self._load_champion_score()
        self.run_history: List[Dict] = []
        self.market_data: Dict = {}

        # Timestamp for this research session
        self.session_id = datetime.now().strftime("%Y%m%d")

        # Trade count guard
        self.trade_count_threshold = self._compute_trade_count_threshold()

        # Adaptive mutation bounds — loaded from disk, updated each sweep
        self.exploit_scale, self.explore_scale = self._load_mutation_bounds()
        
    def _load_champion_score(self) -> float:
        """Load the current champion's composite score.

        Returns composite_score when present (primary).  Falls back to
        portfolio_sharpe (added in TR-1) for pre-TR-1 champion files, then to
        1.0 when neither field exists.
        """
        champion_file = self.output_dir / "current_champion.json"
        if champion_file.exists():
            try:
                with open(champion_file) as f:
                    data = json.load(f)
                return (
                    data.get("composite_score")
                    or data.get("portfolio_sharpe")
                    or 1.0
                )
            except Exception:
                _logger.error(
                    "Failed to load champion score from %s — using default 1.0",
                    champion_file,
                    exc_info=True,
                )
        return 1.0  # Default baseline

    def _load_champion_meta_config(self, champion_file: Optional[Path] = None) -> Optional[Dict]:
        """Load TR-4 meta_config genome from a champion file (or legacy wrap).

        Defaults to the inter-strategy live file (current_champion.json);
        pass meta's own intra-strategy file to seed run_meta()'s search from
        its own best-ever genome instead of whatever's currently live.
        """
        from strategies.meta_config import meta_config_from_champion

        champion_file = champion_file or (self.output_dir / "current_champion.json")
        if not champion_file.exists():
            return None
        try:
            with open(champion_file) as f:
                data = json.load(f)
            return meta_config_from_champion(data)
        except Exception:
            _logger.error(
                "Failed to load champion meta_config from %s",
                champion_file,
                exc_info=True,
            )
            return None

    def _mutate_meta_config_for_run(
        self,
        base_meta: Dict,
        iteration: int,
        mode: str,
    ) -> Dict:
        """Mutate a meta-config genome (TR-4) using exploit/explore/preserve scales."""
        import random

        from strategies.meta_config import mutate_meta_config, normalize_meta_config

        if mode == "preserve":
            return normalize_meta_config(base_meta)

        scale = self.exploit_scale if mode == "exploit" else self.explore_scale
        seed = (iteration * 2_654_435_761) ^ (hash("meta") & 0xFFFFFFFF)
        rng = random.Random(seed & 0xFFFFFFFF)
        return mutate_meta_config(base_meta, scale=scale, rng=rng, mode=mode)

    def run_meta(self) -> Dict[str, Any]:
        """
        TR-4: Evolve meta-config against portfolio composite score.

        Runs the full multi-symbol book through MetaStrategy for each mutated
        meta-config. Keep/discard uses portfolio Sharpe → composite_score.
        Champion file gains a ``meta_config`` field when a new best is found.

        Does not modify scheduled_research.py or coding_agent.py.
        """
        from strategies.meta_config import (
            default_meta_config,
            normalize_meta_config,
            variant_from_meta_config,
        )

        schedule = (
            ["preserve"] * self._PRESERVE_RUNS
            + ["explore"] * self._EXPLORE_RUNS
            + ["exploit"] * self._EXPLOIT_RUNS
        )

        print(f"\n{'='*60}")
        print("RESEARCH LOOP — TR-4 Meta-Config Evolution")
        print(f"Champion Score: {self.champion_score:.3f}")
        print(
            f"Total Iterations: {len(schedule)}  "
            f"(preserve={self._PRESERVE_RUNS}, explore={self._EXPLORE_RUNS}, exploit={self._EXPLOIT_RUNS})"
        )
        if self.runs != len(schedule):
            print(f"  Note: --runs={self.runs} is ignored by run_meta() — iteration count is fixed by the schedule above.")
        print(f"{'='*60}\n")

        self._load_market_data()
        if not self.market_data:
            return {
                "strategy": "meta",
                "total_runs": 0,
                "keep_count": 0,
                "discard_count": 0,
                "crash_count": 0,
                "all_results": [],
                "error": "no market data",
            }

        print(f"Loaded {len(self.market_data)} symbols for meta portfolio backtest\n")

        # Intra-strategy: meta grows from its OWN best-ever genome, not from
        # whatever strategy currently happens to be live (which may not even
        # be a meta champion — see _intra_champion_file docstring).
        intra_meta_file = self._intra_champion_file(strategy="meta")
        intra_champion_score = self._load_intra_champion_score(strategy="meta")
        base_meta = self._load_champion_meta_config(champion_file=intra_meta_file) or default_meta_config()
        live_meta = normalize_meta_config(base_meta)
        run_best_score = intra_champion_score

        # Inter-strategy: the cross-family live score, tracked separately so
        # promotion to current_champion.json only happens when meta beats
        # whichever strategy is currently live, same "one at a time" rule as run().
        inter_champion_score = self.champion_score

        all_results: List[Dict] = []
        keep_count = discard_count = crash_count = 0

        for i, mode in enumerate(schedule):
            candidate_meta = self._mutate_meta_config_for_run(live_meta, i, mode)
            variant = variant_from_meta_config(
                candidate_meta, name=f"meta_genome_{i}_{mode}"
            )
            run_id = f"meta_{self.session_id}_{i}_{mode}"

            try:
                result = self._run_backtest_for_portfolio(
                    self.market_data, variant, i + 1, "meta"
                )
                # Ensure run_id / strategy identity for champion write
                result["run_id"] = result.get("run_id") or run_id
                result["strategy"] = "meta"
                result["variant_config"] = variant
                result["meta_config"] = candidate_meta

                score = result.get("composite_score") or 0.0
                if result.get("status") in ("timeout", "crash", "error"):
                    crash_count += 1
                elif score > run_best_score * (1 + self.champion_threshold) or (
                    self.champion_threshold == 0.0 and score > run_best_score
                ):
                    result["status"] = "keep"
                    keep_count += 1
                    run_best_score = score
                    live_meta = candidate_meta
                    self._update_intra_champion(result, strategy="meta")
                    if score > inter_champion_score:
                        self._update_champion(result)
                        inter_champion_score = score
                else:
                    result["status"] = "discard"
                    discard_count += 1

                all_results.append(result)
                self._save_json_result(result)
            except Exception as exc:
                _logger.error("TR-4 meta run %s failed: %s", i, exc, exc_info=True)
                crash_count += 1
                all_results.append(
                    {
                        "run_id": run_id,
                        "strategy": "meta",
                        "status": "crash",
                        "error": str(exc),
                        "composite_score": 0.0,
                    }
                )

        # Adaptive bounds: any keep this sweep counts as champion progress
        self._save_mutation_bounds(new_champion=bool(keep_count))

        summary = {
            "strategy": "meta",
            "total_runs": len(all_results),
            "keep_count": keep_count,
            "discard_count": discard_count,
            "crash_count": crash_count,
            "all_results": all_results,
            "champion_score": run_best_score,
            "final_meta_config": live_meta,
        }
        self._print_structured_summary(summary)
        self._log_to_wiki(summary)
        print(
            f"\nTR-4 meta evolution done — keep={keep_count} discard={discard_count} "
            f"crash={crash_count} intra-champion={run_best_score:.4f}"
        )
        return summary

    def _load_champion_params(self) -> Optional[Dict]:
        """Load the current champion's parameter dict for use as mutation base.

        Returns the 'params' dict from current_champion.json, or None if the
        file is missing or malformed.  Callers must handle None gracefully.
        """
        champion_file = self.output_dir / "current_champion.json"
        if champion_file.exists():
            try:
                with open(champion_file) as f:
                    data = json.load(f)
                return data.get("params") or data.get("changes") or None
            except Exception:
                pass
        return None

    # ── Adaptive mutation bound defaults and limits ───────────────────────
    _EXPLOIT_SCALE_DEFAULT = 0.15
    _EXPLORE_SCALE_DEFAULT = 0.50
    _SCALE_STEP = 0.05        # how much to grow/shrink each sweep
    _EXPLOIT_SCALE_MIN = 0.05
    _EXPLOIT_SCALE_MAX = 0.50
    _EXPLORE_SCALE_MIN = 0.20
    _EXPLORE_SCALE_MAX = 1.00

    def _load_mutation_bounds(self) -> tuple[float, float]:
        """Load exploit/explore scales from disk; return defaults if not found."""
        bounds_file = self.output_dir / "mutation_bounds.json"
        if bounds_file.exists():
            try:
                with open(bounds_file) as f:
                    data = json.load(f)
                return float(data["exploit_scale"]), float(data["explore_scale"])
            except Exception:
                pass
        return self._EXPLOIT_SCALE_DEFAULT, self._EXPLORE_SCALE_DEFAULT

    def _save_mutation_bounds(self, new_champion: bool) -> None:
        """Adjust and persist exploit/explore scales based on whether a new champion was found.

        Shrinks both bounds by _SCALE_STEP when a champion was found (refine the
        winning region); grows them when no champion was found (break out and explore).
        Both values are clamped to their configured min/max to prevent collapse or explosion.
        """
        step = self._SCALE_STEP
        if new_champion:
            self.exploit_scale = max(self._EXPLOIT_SCALE_MIN, self.exploit_scale - step)
            self.explore_scale = max(self._EXPLORE_SCALE_MIN, self.explore_scale - step)
        else:
            self.exploit_scale = min(self._EXPLOIT_SCALE_MAX, self.exploit_scale + step)
            self.explore_scale = min(self._EXPLORE_SCALE_MAX, self.explore_scale + step)

        bounds_file = self.output_dir / "mutation_bounds.json"
        with open(bounds_file, "w") as f:
            json.dump(
                {"exploit_scale": round(self.exploit_scale, 4),
                 "explore_scale": round(self.explore_scale, 4)},
                f, indent=2,
            )
        print(
            f"Mutation bounds updated ({'↓ new champion' if new_champion else '↑ no champion'}): "
            f"exploit=±{self.exploit_scale:.0%}  explore=±{self.explore_scale:.0%}"
        )

    def _mutate_variant(
        self,
        variant: Dict,
        iteration: int,
        variant_idx: int,
        champion_params: Optional[Dict],
        mode: str,
    ) -> Dict:
        """Return a deep-copied variant with mutated numeric parameters.

        Three modes implement an evolutionary parameter search:

        preserve — return the base config unchanged.  Used as a stable
            benchmark (run() calls this once per variant, not repeatedly —
            the result is deterministic so reruns add no information) so
            champion comparisons remain
            anchored to a known reference point.

        exploit — mutate ±exploit_scale around the current champion's parameters.
            Refines the best-known region of parameter space.  Scale shrinks
            when champions are found regularly, grows when they are not.

        explore — mutate ±explore_scale around the static base variant.
            Discovers new regions of parameter space that exploitation
            cannot reach from the current champion.  Scale moves with exploit.

        Seed is deterministic from (variant name × iteration × idx) so runs
        are reproducible and mutation diffs show up cleanly in audit logs.

        Args:
            variant:         Base variant dict loaded from variants/
            iteration:       0-based iteration index within the run loop
            variant_idx:     0-based position in the variants list
            champion_params: Parameter dict from current_champion.json, or None
            mode:            'preserve' | 'exploit' | 'explore'

        Returns:
            New variant dict with mutated 'changes' and a name suffixed by
            the iteration index.
        """
        import copy
        import random

        mutated = copy.deepcopy(variant)
        changes = mutated["changes"]

        if mode != "preserve":
            # exploit mutates around champion; explore mutates around base
            base = (champion_params or changes) if mode == "exploit" else changes
            scale = self.exploit_scale if mode == "exploit" else self.explore_scale

            # Deterministic seed: unique per (variant, name, iteration, idx) triple.
            # Use a large prime multiplier for iteration so small iteration deltas
            # (e.g. 2→3→4) produce well-separated seeds and avoid accidental
            # post-floor collisions across consecutive exploit iterations.
            name_hash = hash(variant.get("name", "")) & 0xFFFFFFFF
            seed = name_hash ^ (iteration * 2_654_435_761) ^ (variant_idx * 97)
            rng = random.Random(seed & 0xFFFFFFFF)

            # Momentum floors (used inside the dedup loop so post-clamp values
            # are compared — prevents floor-induced collapse to the same value)
            strategy_for_floor = mutated.get("strategy", "")

            for k, v in changes.items():
                if isinstance(v, (int, float)):
                    base_val = base.get(k, v)
                    # 5 % numeric dedup guard: re-roll if the post-clamp value
                    # lands within ±5 % of the base value.  Check is performed
                    # after integer rounding and momentum floors so that
                    # floor-induced collisions (e.g. multiple iterations all
                    # clamped to 1.02) trigger a re-roll rather than silently
                    # producing duplicate param sets.  Up to 8 attempts;
                    # deterministic because we draw from the same RNG sequence.
                    clamped: int | float = v  # initialised; overwritten on first attempt
                    for _attempt in range(8):
                        factor = 1.0 + rng.uniform(-scale, scale)
                        new_v = base_val * factor
                        # Apply the same clamps as the final storage step so
                        # the dedup comparison uses the real stored value.
                        if isinstance(v, int):
                            clamped = max(1, int(round(new_v)))
                        else:
                            clamped = max(abs(v) * 0.10, new_v)
                        # Apply momentum floors inside the loop
                        if strategy_for_floor == "momentum":
                            if k == "min_momentum":
                                clamped = max(1.02, clamped)
                            elif k == "exit_cooldown_days":
                                clamped = max(3, int(clamped))
                            elif k == "fast_ma":
                                clamped = max(self._FAST_MA_FLOOR, int(clamped))
                            elif k == "slow_ma":
                                clamped = max(self._SLOW_MA_FLOOR, int(clamped))
                            elif k == "momentum_period":
                                clamped = max(self._MOMENTUM_PERIOD_FLOOR, int(clamped))
                        elif strategy_for_floor == "mean_reversion":
                            if k == "bb_length":
                                clamped = max(self._BB_LENGTH_FLOOR, int(clamped))
                            elif k == "bb_std":
                                clamped = max(self._BB_STD_FLOOR, clamped)
                            elif k == "keltner_ema_period":
                                clamped = max(self._KELTNER_EMA_PERIOD_FLOOR, int(clamped))
                            elif k == "keltner_mult":
                                clamped = max(self._KELTNER_MULT_FLOOR, clamped)
                        if base_val == 0:
                            break  # can't meaningfully dedup against zero
                        if abs(clamped - base_val) / abs(base_val) >= 0.05:
                            break  # moved far enough — accept
                    changes[k] = clamped
                # Non-numeric values (strings, bools) pass through unchanged

        # ── Momentum sanity floors ────────────────────────────────────────────
        # Champion params can sit in a signal-overproducing region (low
        # min_momentum / short exit_cooldown_days).  When all exploit variants
        # anchor to such a champion the backtest explodes to 1000+ trades.
        # Enforce hard floors on the two parameters that gate trade frequency so
        # every mutated variant stays in a structurally sane range regardless of
        # what the champion won with.
        strategy = mutated.get("strategy", "")
        if strategy == "momentum":
            if "min_momentum" in changes:
                changes["min_momentum"] = max(1.02, changes["min_momentum"])
            if "exit_cooldown_days" in changes:
                # int floor of 3 days prevents whipsaw-driven trade explosion
                changes["exit_cooldown_days"] = max(3, int(changes["exit_cooldown_days"]))
            if "fast_ma" in changes:
                changes["fast_ma"] = max(self._FAST_MA_FLOOR, int(changes["fast_ma"]))
            if "momentum_period" in changes:
                changes["momentum_period"] = max(
                    self._MOMENTUM_PERIOD_FLOOR, int(changes["momentum_period"])
                )
            if "slow_ma" in changes:
                # Applied LAST (after fast_ma settles above) so the ratio
                # relationship is checked against the final fast_ma value,
                # not a pre-floor one.
                min_slow = max(
                    self._SLOW_MA_FLOOR,
                    int(changes.get("fast_ma", 0) * self._SLOW_MA_FAST_MA_RATIO),
                )
                changes["slow_ma"] = max(min_slow, int(changes["slow_ma"]))
        elif strategy == "mean_reversion":
            # Same trade-frequency exposure as the momentum floors above —
            # bb_length/bb_std gate how often the Bollinger-band signal fires.
            if "bb_length" in changes:
                changes["bb_length"] = max(self._BB_LENGTH_FLOOR, int(changes["bb_length"]))
            if "bb_std" in changes:
                changes["bb_std"] = max(self._BB_STD_FLOOR, changes["bb_std"])
            # Keltner equivalents — only meaningful on band_type="keltner"
            # variants, but harmless to apply unconditionally (Bollinger
            # variants don't carry these keys, so the `in changes` guard
            # is a no-op for them).
            if "keltner_ema_period" in changes:
                changes["keltner_ema_period"] = max(
                    self._KELTNER_EMA_PERIOD_FLOOR, int(changes["keltner_ema_period"])
                )
            if "keltner_mult" in changes:
                changes["keltner_mult"] = max(self._KELTNER_MULT_FLOOR, changes["keltner_mult"])

        mutated["name"] = f"{variant.get('name', 'variant')}_{iteration}"
        return mutated

    def _compute_trade_count_threshold(self) -> int:
        """
        Compute the trade count threshold from recent results.

        Scans the last 10 TSV result files (by date), collects num_trades
        from each row, computes mean of means, and uses that as the threshold.
        Falls back to hard cap of 200 if fewer than 3 prior runs exist.

        Returns:
            int: The trade count threshold (max 200).
        """
        trade_counts = []

        # Find all TSV files in results directory
        tsv_files = sorted(
            self.output_dir.glob("backtest_*.tsv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )[:10]  # Last 10 files

        for tsv_file in tsv_files:
            try:
                df = pd.read_csv(tsv_file, sep="\t")
                if "win_rate" in df.columns:
                    # Only consider rows with valid trade data
                    trade_counts.append(df["run_id"].notna().sum())
            except Exception:
                pass

        # Calculate mean or use hard cap
        if len(trade_counts) >= 3:
            # Extract actual trade count values from JSON results instead
            # since TSV doesn't have trade_count field
            trade_count_values = self._extract_trade_counts_from_json()
            if len(trade_count_values) >= 3:
                threshold = int(np.mean(trade_count_values)) * 2  # Allow 2x mean
                return min(threshold, 200)  # Cap at 200

        return 200  # Hard cap fallback

    def _extract_trade_counts_from_json(self) -> List[int]:
        """
        Extract num_trades from recent JSON result files.

        Reads the last 10 sweeps worth of results and collects trade counts.

        Returns:
            List[int]: List of trade counts from completed runs.
        """
        trade_counts = []

        # Find all JSON result files
        json_files = sorted(
            self.output_dir.glob("backtest_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )[:200]  # Last 200 files (roughly last 10-20 sweeps)

        for json_file in json_files:
            try:
                with open(json_file) as f:
                    result = json.load(f)
                    if "num_trades" in result and result.get("status") == "completed":
                        trade_counts.append(result["num_trades"])
            except Exception:
                pass

        return trade_counts
    
    # ── TR-F6: Research meta-params ──────────────────────────────────────────

    def _extract_meta_params(self, variants: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Read focus_strategy and min_improvement from variant changes dicts.

        Scans all variants in order and returns the first non-default value found
        for each meta-param.  Falls back to defaults ("all", 0.0) if no variant
        specifies them.

        Args:
            variants: Loaded variant configs (as returned by _load_variants).

        Returns:
            Dict with keys "focus_strategy" (str) and "min_improvement" (float).
        """
        focus_strategy: str = "all"
        min_improvement: float = 0.0

        for v in variants:
            changes = v.get("changes", {})
            if "focus_strategy" in changes and focus_strategy == "all":
                focus_strategy = str(changes["focus_strategy"])
            if "min_improvement" in changes and min_improvement == 0.0:
                try:
                    min_improvement = float(changes["min_improvement"])
                except (TypeError, ValueError):
                    _logger.error(
                        f"focus_strategy: invalid min_improvement value {changes['min_improvement']!r}"
                        f" in variant {v.get('name', '?')!r} — using 0.0",
                        exc_info=True,
                    )

        return {"focus_strategy": focus_strategy, "min_improvement": min_improvement}

    def _historical_scores_by_hash(self) -> Dict[str, List[float]]:
        """Read composite scores from per-session JSONL index files grouped by params_hash.

        Scans all index_*.jsonl files in output_dir (last 20 by mtime to bound I/O).
        Each line contributes a composite score computed from its sharpe/drawdown/
        profit_factor fields (the index does not store composite_score directly).

        Returns:
            Mapping of params_hash → list[float] of composite scores across runs.
        """
        index_files = sorted(
            self.output_dir.glob("index_*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:20]

        scores_by_hash: Dict[str, List[float]] = {}

        for index_file in index_files:
            try:
                with open(index_file) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:  # noqa: silently skip malformed JSONL lines
                            continue

                        ph = row.get("params_hash")
                        if not ph:
                            continue

                        # Recompute composite score from stored metrics
                        sharpe = float(row.get("sharpe") or 0.0)
                        drawdown = float(row.get("max_drawdown") or 0.0)
                        pf_raw = row.get("profit_factor", 0.0)
                        try:
                            pf = float(pf_raw) if pf_raw not in (None, "Infinity", float("inf")) else 10.0
                        except (TypeError, ValueError):  # noqa: non-numeric profit_factor (e.g. "Infinity" string) → 0.0
                            pf = 0.0

                        score = _composite_score(
                            sharpe=sharpe,
                            max_drawdown_pct=drawdown,
                            profit_factor=pf,
                            trades_per_year=row.get("trades_per_year"),
                        )
                        scores_by_hash.setdefault(ph, []).append(score)
            except Exception:
                _logger.error(
                    f"Failed to read index file {index_file} for variance scoring",
                    exc_info=True,
                )

        return scores_by_hash

    def _apply_focus_strategy(
        self, variants: List[Dict[str, Any]], focus_strategy: str
    ) -> List[Dict[str, Any]]:
        """Reorder variants according to focus_strategy.

        "all" (default) — round-robin; returns variants unchanged.

        "high_variance" — sort descending by variance of historical composite
            scores (most volatile candidates first).  Variants with no history
            are ranked by their params_hash deterministically so ordering is
            stable across runs without history.  This surfaces candidates that
            are inconsistent performers — high variance signals either a
            fragile parameter region (interesting for pruning) or an
            under-sampled one (interesting for further testing).

        Unknown values fall back to "all" with a warning log.

        Args:
            variants:       Loaded variant configs.
            focus_strategy: Value from _extract_meta_params.

        Returns:
            Reordered (or unchanged) list — original list is not mutated.
        """
        if focus_strategy == "all":
            return list(variants)

        if focus_strategy != "high_variance":
            _logger.warn(
                f"Unknown focus_strategy {focus_strategy!r} — falling back to 'all'"
            )
            return list(variants)

        # Build hash → params_hash map for each variant so we can look up history.
        scores_map = self._historical_scores_by_hash()

        def _variance(v: Dict[str, Any]) -> float:
            ph = _hash_params(v.get("changes", {}))
            scores = scores_map.get(ph, [])
            if len(scores) < 2:
                # No history: rank after known variants, stable via hash string
                return -1.0
            mean = sum(scores) / len(scores)
            return sum((s - mean) ** 2 for s in scores) / len(scores)

        sorted_variants = sorted(variants, key=_variance, reverse=True)
        _logger.info(
            f"focus_strategy=high_variance: reordered {len(sorted_variants)} variants by historical score variance"
        )
        return sorted_variants

    def _load_variants(self) -> List[Dict]:
        """Load all strategy variants for the specified strategy.

        Filtering uses the explicit 'strategy' field in each variant JSON.
        Files without a 'strategy' field are skipped to avoid cross-strategy
        contamination (e.g. mean_reversion metric files being loaded as
        momentum variants and producing identical default-parameter backtests).
        """
        variants = []

        for variant_file in VARIANTS_DIR.glob("*.json"):
            try:
                with open(variant_file) as f:
                    config = json.load(f)

                # Require explicit strategy field — no filename inference.
                # Variants without 'strategy' are ambiguous; skip them so they
                # don't silently collapse to default parameters.
                if "strategy" not in config:
                    print(f"  Skipping {variant_file.name}: no 'strategy' field (add one to include it)")
                    continue

                # Filter to the requested strategy only
                if config.get("strategy") != self.strategy_name:
                    continue

                # Skip variants whose changes keys are all unrecognised by the
                # target strategy — they would silently collapse to default
                # parameters and share a hash with every other such variant.
                changes = config.get("changes", {})
                recognized = _RECOGNIZED_KEYS.get(self.strategy_name, set())
                if recognized and changes and not any(k in recognized for k in changes):
                    print(
                        f"  Skipping {variant_file.name}: no recognised parameter "
                        f"keys for '{self.strategy_name}' "
                        f"(got: {list(changes.keys())[:3]})"
                    )
                    continue

                config["_source_file"] = str(variant_file)
                variants.append(config)
            except Exception as e:
                print(f"Warning: Could not load {variant_file}: {e}")

        # ── Grid-fallback guard ─────────────────────────────────────────
        # Separate two cases:
        #   A) No JSON files exist at all        → controlled grid generation
        #   B) JSON files exist but none passed   → warn + minimal fallback
        #      (prevents 3888-variant grid explosion when all files have
        #       zero recognized parameter keys)
        if not variants:
            files_found = list(VARIANTS_DIR.glob("*.json"))
            if files_found:
                print(
                    f"WARNING: {len(files_found)} JSON variant files found in "
                    f"{VARIANTS_DIR} but NONE passed filtering for "
                    f"'{self.strategy_name}'. All were either missing "
                    f"'strategy' field or had zero recognized parameter keys. "
                    f"Using baseline defaults only — grid generation suppressed "
                    f"to prevent duration creep."
                )
                # Return a single baseline variant instead of an exploding grid
                variants = [{
                    "name": f"{self.strategy_name}_baseline_fallback",
                    "strategy": self.strategy_name,
                    "changes": {},
                    "description": (
                        "Minimal fallback variant — no recognized JSON "
                        "variants were found; grid generation suppressed."
                    ),
                }]
            else:
                # No files at all — generate a controlled parameter grid
                print(
                    f"No variant files found for '{self.strategy_name}', "
                    f"generating parameter grid (max {self._max_grid_variants})"
                )
                variants = self._create_default_variants()

                # ── Grid cap enforcement ──────────────────────────────────
                if len(variants) > self._max_grid_variants:
                    print(
                        f"  WARNING: Grid generated {len(variants)} variants — "
                        f"truncating to {self._max_grid_variants} to prevent "
                        f"duration creep."
                    )
                    variants = variants[:self._max_grid_variants]

        return variants
    
    def _create_default_variants(self) -> List[Dict]:
        """Create default variants for testing when no variant files exist.

        Generates a strategy-appropriate parameter grid.  Each grid uses axes
        that actually affect the target strategy so variants produce distinct
        backtest results rather than all collapsing to default parameters.
        """
        variants = []
        variant_idx = 1

        if self.strategy_name == "momentum":
            # Momentum axes: MA pair, momentum period, threshold, cooldown
            fast_slow_pairs = [(5, 20), (10, 50), (20, 100), (30, 90), (50, 200)]
            momentum_periods = [10, 20, 30]
            min_momentum_values = [1.02, 1.05, 1.08]
            cooldown_days = [2, 5]

            for fast_ma, slow_ma in fast_slow_pairs:
                for momentum_period in momentum_periods:
                    for min_momentum in min_momentum_values:
                        for cooldown in cooldown_days:
                            variant = {
                                "name": f"momentum_grid_{variant_idx}",
                                "strategy": "momentum",
                                "changes": {
                                    "fast_ma": fast_ma,
                                    "slow_ma": slow_ma,
                                    "momentum_period": momentum_period,
                                    "min_momentum": min_momentum,
                                    "exit_cooldown_days": cooldown,
                                },
                                "description": f"Auto-generated momentum variant {variant_idx}: fast={fast_ma}, slow={slow_ma}, period={momentum_period}, threshold={min_momentum}"
                            }
                            variants.append(variant)
                            variant_idx += 1
        else:
            # Mean reversion axes.
            # Post-PDT-removal (Alpaca paper, June 4 2026): short stop/take-profit values
            # and tighter BB bands are now included.  These were previously avoided because
            # the 4-trades-in-5-days PDT simulation penalised high-frequency roundtrips.
            # The 200-trades/run sanity guard still applies as a post-hoc backstop —
            # any variant that fires more than 200 trades is caught by
            # _validate_trade_count() and marked crash. Structural pre-dispatch floors
            # on bb_length/bb_std (see _BB_LENGTH_FLOOR/_BB_STD_FLOOR, applied in
            # _mutate_variant) now also stop degenerate values before a backtest runs
            # at all (TR-PARAM-BOUNDS-1, 2026-07-20).
            rsi_oversold_range = [20, 25, 30, 35, 40, 45]
            bb_length_range = [10, 15, 20]          # shorter periods → faster reversion signal
            bb_std_range = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
            stop_loss_range = [1.5, 2.0, 3.0, 5.0, 8.0, 12.0]
            take_profit_range = [2.0, 3.0, 5.0, 10.0, 15.0, 20.0]

            for rsi_oversold in rsi_oversold_range:
                for bb_length in bb_length_range:
                    for bb_std in bb_std_range:
                        for stop_loss in stop_loss_range:
                            for take_profit in take_profit_range:
                                variant = {
                                    "name": f"mean_rev_grid_{variant_idx}",
                                    "strategy": self.strategy_name,
                                    "changes": {
                                        "rsi_oversold": rsi_oversold,
                                        "bb_length": bb_length,
                                        "bb_std": bb_std,
                                        "stop_loss_percent": stop_loss,
                                        "take_profit_percent": take_profit,
                                    },
                                    "description": (
                                        f"Auto-generated mean_reversion variant {variant_idx} "
                                        f"(post-PDT sweep)"
                                    ),
                                }
                                variants.append(variant)
                                variant_idx += 1

        return variants
    
    def _load_market_data(self) -> Dict:
        """Load market data for backtesting.

        Prefers screener + trend_finder JSON universe (``load_screened_tickers``).
        Falls back to hardcoded GROWTH/STABLE constants when those files are
        missing/stale (same policy as live_executor).
        """
        if not self.market_data:
            print("Loading market data...")
            self.market_data = {}
            try:
                growth, stable = load_screened_tickers()
                print(
                    f"  Universe from screener/trend: "
                    f"{len(growth)} growth + {len(stable)} stable"
                )
            except Exception:
                _logger.error(
                    "load_screened_tickers failed — using GROWTH/STABLE constants",
                    exc_info=True,
                )
                growth, stable = list(GROWTH_TICKERS), list(STABLE_TICKERS)
            tickers = list(dict.fromkeys([*growth, *stable]))  # stable order, dedupe
            self.market_data.update(download_data(tickers))
        return self.market_data
    
    def _compute_sweep_metrics(self, all_results: list, variants: list) -> dict:
        """Compute elapsed time aggregates and variant source composition for a sweep.

        Used to surface duration creep, slow backtests, and grid size explosions
        in structured summaries and wiki audit lines.
        """
        elapsed = [r.get("elapsed_seconds", 0.0) for r in all_results if isinstance(r.get("elapsed_seconds"), (int, float))]
        total = sum(elapsed)
        avg = total / len(elapsed) if elapsed else 0
        max_e = max(elapsed) if elapsed else 0
        p95 = sorted(elapsed)[int(0.95 * len(elapsed))] if elapsed else 0
        json_cnt = sum(1 for v in variants if v.get("_source_file"))
        grid_cnt = len(variants) - json_cnt
        return {
            "total_elapsed": total,
            "avg_elapsed": avg,
            "max_elapsed": max_e,
            "p95_elapsed": p95,
            "variants_json": json_cnt,
            "variants_grid": grid_cnt,
        }
    
    def _append_index_row(self, result: Dict[str, Any]) -> None:
        """Append a compact summary row to the per-session JSONL index.

        Every run (keep, discard, crash) gets one line in the index so the
        auditor can reconstruct sweep history without loading full JSON files.
        Full JSON is reserved for champion-worthy runs only (see _save_json_result).

        Index file: results/index_YYYYMMDD.jsonl (one JSON object per line).
        """
        status = result.get("status", "unknown")
        # Prefer precomputed trade_profile; rebuild from trades[] if missing (legacy paths).
        tp = result.get("trade_profile")
        if not isinstance(tp, dict):
            tp = compute_trade_profile(result.get("trades") or [])
            result["trade_profile"] = tp
        row = {
            "run_id": result.get("run_id", ""),
            "strategy": result.get("strategy", ""),
            "params_hash": result.get("params_hash", ""),
            "timestamp": result.get("timestamp", ""),
            "sharpe": result.get("sharpe", 0.0),
            "max_drawdown": result.get("max_drawdown", 0.0),
            "win_rate": result.get("win_rate", 0.0),
            "profit_factor": result.get("profit_factor", 0.0),
            "total_return": result.get("total_return", 0.0),
            "num_trades": result.get("num_trades", 0),
            "elapsed_seconds": result.get("elapsed_seconds", 0.0),
            "status": status,
            "error": result.get("error", "") if status in ("crash", "error", "timeout") else "",
            # TR-PERF-LOG-1b: composite + trade_profile scalars (no full trades[])
            "composite_score": result.get("composite_score", 0.0),
            "n_buys": tp.get("n_buys", 0),
            "n_sells": tp.get("n_sells", 0),
            "n_partial_sells": tp.get("n_partial_sells", 0),
            "median_hold_days": tp.get("median_hold_days"),
            "pct_holds_lt_2d": tp.get("pct_holds_lt_2d"),
            "trades_per_year": tp.get("trades_per_year"),
            # T-TRADER-WALKFWD-1 / T-TRADER-BOOTSTRAP-1: None when walk_forward
            # wasn't requested for this run (opt-in, see _run_real_backtest) or
            # when there were no trades to bootstrap — visible here rather than
            # computed and discarded, per the observability rule that new
            # validation signals must actually surface in sweep history.
            "is_sharpe": result.get("is_sharpe"),
            "oos_sharpe": result.get("oos_sharpe"),
            "is_oos_ratio": result.get("is_oos_ratio"),
            "bootstrap_p05_return_pct": result.get("bootstrap_p05_return_pct"),
            "bootstrap_prob_loss": result.get("bootstrap_prob_loss"),
            "bootstrap_median_max_drawdown_pct": result.get("bootstrap_median_max_drawdown_pct"),
        }
        index_path = self.output_dir / f"index_{self.session_id}.jsonl"
        with open(index_path, "a") as f:
            f.write(json.dumps(row) + "\n")

    def _save_json_result(self, result: Dict) -> Path:
        """Save full result JSON — champion-only writes.

        Only "keep" results get a full JSON file written.  All other statuses
        (discard, crash, timeout, degenerate) are summarised in the per-session
        JSONL index via _append_index_row() instead, which is called by the
        run loop unconditionally.  This reduces write volume from O(all runs)
        to O(champion runs).

        Returns the path that was written (for logging), or a virtual path for
        non-champion runs that were intentionally skipped.
        """
        status = result.get("status", "unknown")
        run_id = result["run_id"]

        # Always write a compact summary row to the index
        self._append_index_row(result)

        if status != "keep":
            # Non-champion: index row is sufficient — skip full JSON write
            return self.output_dir / f"(index only) {run_id}"

        filename = f"backtest_{self.session_id}_{run_id}.json"
        filepath = self.output_dir / filename

        # Convert any non-serializable objects
        serializable_result = self._make_serializable(result)

        with open(filepath, "w") as f:
            json.dump(serializable_result, f, indent=2, default=str)

        return filepath
    
    def _save_tsv_result(self, results: List[Dict]) -> Path:
        """Append results to TSV file."""
        filename = f"backtest_{self.session_id}.tsv"
        filepath = self.output_dir / filename
        
        # Define columns
        columns = [
            "run_id", "strategy", "params_hash", "sharpe", "max_dd",
            "win_rate", "profit_factor", "total_return", "status",
            # T-TRADER-WALKFWD-1 / T-TRADER-BOOTSTRAP-1: empty string when not
            # applicable (walk_forward opt-in not requested, or no trades to
            # bootstrap) rather than silently omitted — see _append_index_row.
            "oos_sharpe", "is_oos_ratio", "bootstrap_p05_return_pct", "bootstrap_prob_loss",
        ]

        # Check if file exists to determine if we need header
        file_exists = filepath.exists()

        def _fmt_opt(v: Any) -> str:
            return f"{v:.4f}" if isinstance(v, (int, float)) else ""

        with open(filepath, 'a') as f:
            if not file_exists:
                f.write("\t".join(columns) + "\n")

            for result in results:
                row = [
                    result.get("run_id", ""),
                    result.get("strategy", ""),
                    result.get("params_hash", ""),
                    f"{result.get('sharpe', 0):.4f}",
                    f"{result.get('max_drawdown', 0):.4f}",
                    f"{result.get('win_rate', 0):.4f}",
                    f"{result.get('profit_factor', 0):.4f}",
                    f"{result.get('total_return', 0):.4f}",
                    result.get("status", "unknown"),
                    _fmt_opt(result.get("oos_sharpe")),
                    _fmt_opt(result.get("is_oos_ratio")),
                    _fmt_opt(result.get("bootstrap_p05_return_pct")),
                    _fmt_opt(result.get("bootstrap_prob_loss")),
                ]
                f.write("\t".join(row) + "\n")
        
        return filepath
    
    def _make_serializable(self, obj: Any) -> Any:
        """Convert objects to JSON-serializable format."""
        if isinstance(obj, pd.Series):
            return obj.tolist()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(i) for i in obj]
        elif isinstance(obj, datetime):
            return obj.isoformat()
        else:
            return obj
    
    # Hard sanity bound — trade counts above this *were* treated as a
    # signal-generation bug (2026-05-01: 829-trade capital wipe).  Different
    # root causes (param explosion vs bounce/churn vs accounting bugs) need
    # different fixes; a flat cutoff also false-positives multi-name meta books.
    #
    # 2026-07-22: ENFORCE_TRADE_COUNT_SANITY default False — observe whether
    # high trade counts return; if they do, investigate cause (hypersensitivity /
    # double-count / threshold bounce) rather than re-arming a blunt axe.
    ENFORCE_TRADE_COUNT_SANITY = False
    _HARD_SANITY_TRADE_BOUND = 200

    # ── Structural mutation floors (TR-PARAM-BOUNDS-1, 2026-07-20) ──────────
    # Pre-dispatch floors on the parameters that actually drive trade
    # frequency.  Root-caused from the 2026-07-19 momentum sweep (67% crash
    # rate on the hard sanity bound above, observed counts up to 4,793
    # trades): min_momentum/exit_cooldown_days were already floored, but
    # fast_ma/slow_ma/momentum_period were not — a mutation that lands
    # fast_ma at 1-2 makes the crossover fire almost every bar.
    #
    # Values checked against results/current_champion.json (2026-07-21):
    # live momentum champion is fast_ma=41, slow_ma=115, momentum_period=28.
    # Every floor below sits far under those numbers, so the floors constrain
    # only degenerate mutations — they cannot clip the known-good champion.
    _FAST_MA_FLOOR = 3
    _SLOW_MA_FLOOR = 10
    _SLOW_MA_FAST_MA_RATIO = 2.0  # slow_ma must be >= fast_ma * ratio
    _MOMENTUM_PERIOD_FLOOR = 5
    # Mean-reversion side has the same exposure (see grid comment near the
    # mean-reversion variant generator) — bb_length/bb_std gate how often
    # the Bollinger-band signal fires.
    _BB_LENGTH_FLOOR = 5
    _BB_STD_FLOOR = 0.5
    # Keltner Channel floors (T-TRADER-KELTNER-1) — same trade-frequency
    # exposure as bb_length/bb_std above: a too-short EMA or too-tight
    # multiplier makes the band-touch signal fire almost every bar.
    _KELTNER_EMA_PERIOD_FLOOR = 5
    _KELTNER_MULT_FLOOR = 0.5

    def _validate_trade_count(self, result: Dict) -> str:
        """
        Validate trade count is within acceptable bounds.

        When ENFORCE_TRADE_COUNT_SANITY is False (default 2026-07-22), this is a
        no-op so high multi-name trade counts are not hard-crashed. Re-enable
        and investigate root cause if explosion-style runs reappear.

        When True: hard bound + dynamic threshold (see class attrs).
        """
        if not self.ENFORCE_TRADE_COUNT_SANITY:
            return ""

        num_trades = result.get("num_trades", 0)

        if num_trades > self._HARD_SANITY_TRADE_BOUND:
            error_msg = (
                f"Trade count {num_trades} exceeds hard sanity bound "
                f"({self._HARD_SANITY_TRADE_BOUND}).  This indicates a "
                f"signal-generation bug — check parameter explosion.  "
                f"Run ID: {result.get('run_id', 'unknown')}"
            )
            raise AssertionError(error_msg)

        trade_count_values = self._extract_trade_counts_from_json()
        if len(trade_count_values) == 0:
            return ""

        if num_trades > self.trade_count_threshold:
            error_msg = (
                f"Trade count explosion detected: {num_trades} trades exceed "
                f"threshold of {self.trade_count_threshold}. "
                f"This may indicate a signal-generation bug. "
                f"Run ID: {result.get('run_id', 'unknown')}"
            )
            raise AssertionError(error_msg)

        return ""

    def _validate_params_pre_dispatch(self, variant: Dict[str, Any]) -> str:
        """
        Pure-arithmetic re-check of a variant's final 'changes' dict against the
        same structural floors _mutate_variant enforces (TR-PARAM-BOUNDS-1).

        No backtest is run here. This exists as defense-in-depth so a variant
        that reaches _run_single_iteration with a floor-violating param — e.g.
        one loaded straight from variants/*.json rather than produced by
        _mutate_variant, or a floor added here later but missed there — is
        rejected before a full backtest burns 8-10s, instead of relying solely
        on the post-hoc _validate_trade_count() check after the backtest
        completes.  _validate_trade_count remains unchanged as the final
        backstop; this only shifts the common case earlier.

        Args:
            variant: Variant dict with 'strategy' and 'changes' keys.

        Returns:
            str: Always "" (pass) — mirrors _validate_trade_count's contract.

        Raises:
            AssertionError: If a structural floor is violated.
        """
        strategy = variant.get("strategy", "")
        changes = variant.get("changes", {})

        if strategy == "momentum":
            fast_ma = changes.get("fast_ma")
            slow_ma = changes.get("slow_ma")
            momentum_period = changes.get("momentum_period")

            if fast_ma is not None and fast_ma < self._FAST_MA_FLOOR:
                raise AssertionError(
                    f"fast_ma={fast_ma} below structural floor {self._FAST_MA_FLOOR}"
                )
            if slow_ma is not None and slow_ma < self._SLOW_MA_FLOOR:
                raise AssertionError(
                    f"slow_ma={slow_ma} below structural floor {self._SLOW_MA_FLOOR}"
                )
            if (
                fast_ma is not None
                and slow_ma is not None
                and slow_ma < fast_ma * self._SLOW_MA_FAST_MA_RATIO
            ):
                raise AssertionError(
                    f"slow_ma={slow_ma} below required ratio "
                    f"({self._SLOW_MA_FAST_MA_RATIO}x fast_ma={fast_ma})"
                )
            if (
                momentum_period is not None
                and momentum_period < self._MOMENTUM_PERIOD_FLOOR
            ):
                raise AssertionError(
                    f"momentum_period={momentum_period} below structural floor "
                    f"{self._MOMENTUM_PERIOD_FLOOR}"
                )
        elif strategy == "mean_reversion":
            bb_length = changes.get("bb_length")
            bb_std = changes.get("bb_std")

            if bb_length is not None and bb_length < self._BB_LENGTH_FLOOR:
                raise AssertionError(
                    f"bb_length={bb_length} below structural floor {self._BB_LENGTH_FLOOR}"
                )
            if bb_std is not None and bb_std < self._BB_STD_FLOOR:
                raise AssertionError(
                    f"bb_std={bb_std} below structural floor {self._BB_STD_FLOOR}"
                )

            keltner_ema_period = changes.get("keltner_ema_period")
            keltner_mult = changes.get("keltner_mult")

            if (
                keltner_ema_period is not None
                and keltner_ema_period < self._KELTNER_EMA_PERIOD_FLOOR
            ):
                raise AssertionError(
                    f"keltner_ema_period={keltner_ema_period} below structural floor "
                    f"{self._KELTNER_EMA_PERIOD_FLOOR}"
                )
            if keltner_mult is not None and keltner_mult < self._KELTNER_MULT_FLOOR:
                raise AssertionError(
                    f"keltner_mult={keltner_mult} below structural floor "
                    f"{self._KELTNER_MULT_FLOOR}"
                )

        return ""

    def _determine_status(
        self, result: Dict, weights: dict[str, float] | None = None
    ) -> str:
        """Determine if result should be kept or discarded based on composite score.

        Args:
            result:  Backtest result dict.
            weights: Optional scoring weights from variant config "changes.weights".
                     When provided, _composite_score uses a normalized weighted-sum
                     formula instead of the default multiplicative formula.
        """
        if result.get("status") in ["timeout", "crash", "error"]:
            return "crash"

        # Detect structurally degenerate runs: all buys, no sells, no round-trips.
        # win_rate=0 + profit_factor=inf + trades>0 is the exact signature of the
        # position-tracking desync bug (strategy never sees position > 0 → never sells).
        num_trades = result.get("num_trades", 0)
        win_rate = result.get("win_rate", 0.0)
        profit_factor = result.get("profit_factor", 0.0)
        if num_trades > 0 and win_rate == 0.0 and profit_factor == float("inf"):
            return "degenerate"

        # Compute composite score — use variant weights when available.
        # trades_per_year (T-TRADER-ENTRY-1) comes from trade_profile, already
        # computed by compute_trade_profile() in _run_real_backtest — this is
        # the activity signal that keeps a never-trades variant from winning
        # promotion purely on an inflated profit_factor / near-zero drawdown.
        score = _composite_score(
            sharpe=result.get("sharpe", 0.0),
            max_drawdown_pct=result.get("max_drawdown", 0.0),
            profit_factor=result.get("profit_factor", 0.0),
            weights=weights,
            win_rate=win_rate,
            sortino=result.get("sortino"),
            trades_per_year=(result.get("trade_profile") or {}).get("trades_per_year"),
        )
        result["composite_score"] = score

        # Keep if beats champion threshold.
        # When champion_threshold == 0.0 (default), accept any improvement.
        # When champion_threshold > 0.0 (e.g. min_improvement=0.05), require the score
        # to exceed champion_score * (1 + champion_threshold) — results that beat the
        # champion by less than the threshold are discarded rather than kept as
        # "competitive".  This prevents marginal improvements from displacing the
        # champion when a minimum improvement bar has been explicitly configured.
        if score > self.champion_score * (1 + self.champion_threshold):
            return "keep"
        elif self.champion_threshold == 0.0 and score > self.champion_score:
            return "keep"  # Still keep if it's competitive (default threshold only)
        else:
            return "discard"
    
    def _run_single_iteration(self, variant: Dict, iteration: int) -> Dict:
        """Run a single backtest iteration."""
        run_id = f"{variant.get('name', 'unknown')}_{iteration}_{uuid.uuid4().hex[:6]}"

        # Pre-dispatch structural floor check (TR-PARAM-BOUNDS-1) — pure
        # arithmetic, no backtest.  Rejects the same class of degenerate
        # params _validate_trade_count would eventually catch, but before a
        # full backtest is run.  Reuses the "crash" status (rather than a new
        # "rejected" status) so it participates in the existing crash-count /
        # ALERT / BT_CRASH aggregation paths unchanged; the "Pre-dispatch
        # rejection:" error prefix keeps it distinguishable in logs/index rows.
        try:
            self._validate_params_pre_dispatch(variant)
        except AssertionError as e:
            elapsed = 0.0
            result = {
                "run_id": run_id,
                "strategy": variant.get("strategy", ""),
                "status": "crash",
                "error": f"Pre-dispatch rejection: {e}",
                "elapsed_seconds": elapsed,
                "num_trades": 0,
            }
            print(f"  → Rejected {run_id} pre-dispatch: {e}")
            return result

        print(f"  → Running {run_id}...")
        start_time = time.time()

        # Run backtest with timeout
        result, completed = run_backtest_with_timeout(
            variant,
            self.market_data,
            run_id,
            timeout=BACKTEST_TIMEOUT_SECONDS
        )

        elapsed = time.time() - start_time

        if completed:
            # Validate trade count before determining status
            try:
                self._validate_trade_count(result)
            except AssertionError as e:
                result["status"] = "crash"
                result["error"] = str(e)
                result["elapsed_seconds"] = elapsed
                print(f"    ✗ {str(e)}")
                return result

            result["status"] = self._determine_status(
                result, weights=variant.get("changes", {}).get("weights")
            )
            result["elapsed_seconds"] = elapsed
            num_signals = len(result.get("trades", []))
            params_hash = result.get("params_hash", "unknown")
            print(f"    ✓ Completed in {elapsed:.1f}s | Sharpe: {result.get('sharpe', 0):.3f} | Trades: {num_signals} | Signals: {result.get('num_signals_generated', 0)} | Hash: {params_hash} | Status: {result['status']}")
        else:
            result["status"] = "crash"
            result["elapsed_seconds"] = elapsed
            print(f"    ✗ Timeout after {elapsed:.1f}s")

        return result
    
    def run(self) -> Dict[str, Any]:
        """
        Run the autonomous research loop.
        
        Returns:
            Summary dict with all results and statistics
        """
        schedule = (
            ["preserve"] * self._PRESERVE_RUNS
            + ["explore"] * self._EXPLORE_RUNS
            + ["exploit"] * self._EXPLOIT_RUNS
        )

        print(f"\n{'='*60}")
        print(f"RESEARCH LOOP — Strategy: {self.strategy_name}")
        print(f"Champion Score: {self.champion_score:.3f}")
        print(
            f"Total Iterations: {len(schedule)}  "
            f"(preserve={self._PRESERVE_RUNS}, explore={self._EXPLORE_RUNS}, exploit={self._EXPLOIT_RUNS})"
        )
        if self.runs != len(schedule):
            print(f"  Note: --runs={self.runs} is ignored by run() — iteration count is fixed by the schedule above.")
        print(f"{'='*60}\n")

        # Load variants
        variants = self._load_variants()
        print(f"Loaded {len(variants)} variants")

        # TR-F6: Extract meta-params (focus_strategy, min_improvement) from variant configs.
        # These govern loop behaviour, not strategy parameters.
        meta = self._extract_meta_params(variants)
        focus_strategy = meta["focus_strategy"]
        min_improvement = meta["min_improvement"]

        if focus_strategy != "all" or min_improvement != 0.0:
            print(
                f"Meta-params: focus_strategy={focus_strategy!r}, "
                f"min_improvement={min_improvement}"
            )

        # Apply focus_strategy: reorder candidate pool before the sweep begins.
        variants = self._apply_focus_strategy(variants, focus_strategy)

        # Apply min_improvement: override champion_threshold for this run.
        # champion_threshold is the fractional improvement required to keep a result
        # (score > champion_score * (1 + champion_threshold)).  min_improvement maps
        # directly to this threshold.
        saved_threshold = self.champion_threshold
        if min_improvement != 0.0:
            self.champion_threshold = min_improvement

        # Load market data
        self._load_market_data()
        print(f"Loaded {len(self.market_data)} symbols of market data\n")

        # Track results
        all_results = []
        keep_count = 0
        discard_count = 0
        crash_count = 0

        # Evolutionary search state — compared/mutated against this strategy's
        # OWN intra-strategy champion, not the inter-strategy live one (which
        # may belong to another strategy and shares none of this strategy's
        # parameter keys — exploit mode would silently degrade to explore
        # against it). champion params updated mid-run when a result beats
        # the current intra-strategy best, so exploit mutations home in on
        # the winning region.
        intra_champion_score = self._load_intra_champion_score()
        champion_params = self._load_intra_champion_params()
        run_best_score = intra_champion_score

        # Run iterations — mode comes from the fixed schedule built above
        # (preserve first, so the benchmark check runs before the budget is
        # spent on explore/exploit; order otherwise doesn't matter since each
        # mode's mutations are independent of iteration position).
        for i, mode in enumerate(schedule):
            print(f"\n--- Iteration {i+1}/{len(schedule)} [{mode}] ---")

            for v_idx, variant in enumerate(variants):
                # Diversity guard: in exploit mode force the first variant per
                # iteration to use explore (own-changes base) rather than the
                # shared champion base.  When champion params sit in a
                # signal-overproducing region this breaks the contagion so at
                # least one variant each round stays structurally independent.
                effective_mode = mode
                if mode == "exploit" and v_idx == 0:
                    effective_mode = "explore"

                mutated = self._mutate_variant(variant, i, v_idx, champion_params, effective_mode)
                result = self._run_single_iteration(mutated, i + 1)
                all_results.append(result)

                # Update counts
                if result["status"] == "keep":
                    keep_count += 1
                elif result["status"] == "discard":
                    discard_count += 1
                else:
                    crash_count += 1

                # Update in-run champion for exploit mutations
                result_score = result.get("composite_score") or 0.0
                if result_score > run_best_score:
                    run_best_score = result_score
                    champion_params = dict(mutated["changes"])

                # Save JSON result (champion-only; others get an index row)
                json_path = self._save_json_result(result)
                if result["status"] == "keep":
                    print(f"    Saved: {json_path.name}")

        # Restore champion_threshold that may have been overridden by min_improvement (TR-F6)
        self.champion_threshold = saved_threshold

        # POST-LOOP RELABEL: replace per-iteration keep/discard labels with a
        # relative-percentile label so at least the top quartile of each sweep
        # is preserved regardless of whether any result beats the all-time champion.
        # Crash statuses are left untouched; champion promotion logic (below) is
        # unaffected because it uses composite_score directly, not status.
        completed_scores = [
            r.get("composite_score", 0.0)
            for r in all_results
            if r["status"] != "crash"
        ]
        if completed_scores:
            cutoff = float(np.percentile(completed_scores, 75))
            for r in all_results:
                if r["status"] == "crash":
                    continue
                r["status"] = "keep" if r.get("composite_score", 0.0) >= cutoff else "discard"

        # Recompute tallies from relabeled statuses
        keep_count = sum(1 for r in all_results if r["status"] == "keep")
        discard_count = sum(1 for r in all_results if r["status"] == "discard")
        crash_count = sum(1 for r in all_results if r["status"] == "crash")

        # Save TSV summary
        tsv_path = self._save_tsv_result(all_results)
        print(f"\n{'='*60}")
        print("Research loop complete!")
        print(f"Results saved to: {tsv_path}")
        print(f"Summary: {keep_count} keep, {discard_count} discard, {crash_count} crash")

        # Find best result by composite score
        completed_results = [r for r in all_results if r["status"] != "crash"]
        if completed_results:
            best = max(completed_results, key=lambda r: r.get("composite_score", 0))
            print(
                f"Best Score: {best.get('composite_score', 0):.4f} "
                f"(Sharpe={best.get('sharpe', 0):.3f}, run_id: {best.get('run_id')})"
            )

            # Intra-strategy champion: this strategy's own best-ever, judged
            # against its own history (fair comparison — same parameter keys, same scale).
            best_score = best.get("composite_score", 0)
            found_new_intra_champion = best_score > intra_champion_score
            if found_new_intra_champion:
                print(
                    f"New intra-strategy champion for {self.strategy_name}! Score "
                    f"{best_score:.4f} > {intra_champion_score:.4f}"
                )
                self._update_intra_champion(best)

                # Inter-strategy promotion: one strategy live at a time, same as
                # before — promote only if this also beats whichever strategy is
                # currently live (self.champion_score, from the inter-strategy file).
                if best_score > self.champion_score:
                    print(
                        f"New inter-strategy (live) champion! {self.strategy_name} score "
                        f"{best_score:.4f} > current live score {self.champion_score:.4f}"
                    )
                    self._update_champion(best)
                else:
                    print(
                        f"Intra-strategy improvement only — {best_score:.4f} does not beat "
                        f"current live score {self.champion_score:.4f}; not promoted."
                    )

            # Adaptive mutation bounds: shrink when we found a champion (refine),
            # grow when we didn't (escape local optima). Based on INTRA-strategy
            # progress — a strategy that's behind live but still improving against
            # its own history should still refine its search, not treat every run as a miss.
            self._save_mutation_bounds(new_champion=found_new_intra_champion)

        # Compute sweep cost metrics (elapsed + variant composition) for observability
        metrics = self._compute_sweep_metrics(all_results, variants)

        # Return summary
        summary = {
            "session_id": self.session_id,
            "strategy": self.strategy_name,
            "total_runs": len(schedule),
            "variants_tested": len(variants),
            "variant_sources": {"json": metrics["variants_json"], "grid": metrics["variants_grid"]},
            "timing": metrics,
            "all_results": all_results,
            "keep_count": keep_count,
            "discard_count": discard_count,
            "crash_count": crash_count,
            "champion_score": self.champion_score,
            "tsv_path": str(tsv_path),
            # TR-F6: meta-params applied this run (for audit trail)
            "focus_strategy": focus_strategy,
            "min_improvement": min_improvement,
        }

        # Print structured summary for cron log hygiene
        self._print_structured_summary(summary)

        # Log to project activity log (not Wiki/log.md — ops noise stays in-repo)
        self._log_to_wiki(summary)

        return summary
    
    def _load_variants_for_family(self, family: str) -> List[Dict]:
        """Return variants belonging to *family* ("momentum" or "mean_reversion").

        Temporarily swaps self.strategy_name so the existing _load_variants()
        filtering logic is reused without duplication.
        """
        original = self.strategy_name
        self.strategy_name = family
        try:
            return self._load_variants()
        finally:
            self.strategy_name = original

    def _run_backtest_for_symbol(
        self,
        symbol: str,
        symbol_data: Dict,
        variant: Dict,
        iteration: int,
    ) -> Dict:
        """Run a single backtest for one symbol using one variant config.

        Builds a market_data dict containing only *symbol* so the backtest is
        scoped to that instrument.
        """
        run_id = f"{symbol}_{variant.get('name', 'unknown')}_{iteration}_{uuid.uuid4().hex[:6]}"
        start_time = time.time()

        single_symbol_data = {symbol: symbol_data}
        result, completed = run_backtest_with_timeout(
            variant, single_symbol_data, run_id, timeout=BACKTEST_TIMEOUT_SECONDS
        )

        elapsed = time.time() - start_time
        result["symbol"] = symbol

        if completed:
            # Validate trade count before determining status
            try:
                self._validate_trade_count(result)
            except AssertionError as e:
                result["status"] = "crash"
                result["error"] = str(e)
                result["elapsed_seconds"] = elapsed
                return result

            result["status"] = self._determine_status(
                result, weights=variant.get("changes", {}).get("weights")
            )
            result["elapsed_seconds"] = elapsed
        else:
            result["status"] = "crash"
            result["elapsed_seconds"] = elapsed

        return result

    def _run_backtest_for_portfolio(
        self,
        portfolio_data: Dict[str, Any],
        variant: Dict[str, Any],
        iteration: int,
        family: str,
    ) -> Dict[str, Any]:
        """Run a single backtest across the full portfolio for one variant config.

        Passes all symbols in *portfolio_data* to Backtester.run() in one call so
        the engine computes a single combined equity curve.  Portfolio Sharpe (from
        that combined curve) is used as the optimization target — not the best
        per-symbol Sharpe.

        Args:
            portfolio_data: Full market_data dict for the family (all symbols).
            variant:        Variant config dict (strategy + changes).
            iteration:      1-based iteration index (for run_id labelling).
            family:         Strategy family name ("momentum" or "mean_reversion").

        Returns:
            Standard result dict compatible with _determine_status / _save_json_result.
        """
        run_id = (
            f"portfolio_{family}_{variant.get('name', 'unknown')}"
            f"_{iteration}_{uuid.uuid4().hex[:6]}"
        )
        start_time = time.time()

        result, completed = run_backtest_with_timeout(
            variant, portfolio_data, run_id, timeout=BACKTEST_TIMEOUT_SECONDS
        )

        elapsed = time.time() - start_time
        # Tag the result with the set of symbols so logs remain auditable.
        symbols_list = list(portfolio_data.keys())
        result["symbols"] = symbols_list
        # "symbol" (singular) keeps backward compatibility with result-scanning
        # code that predates the portfolio path (e.g. existing tests and the
        # _update_champion logging helper).  When only one instrument is in the
        # portfolio the value is unambiguous; when multiple, we use the family
        # name so callers that do regime lookups get a clear miss rather than a
        # silent wrong answer.
        result["symbol"] = symbols_list[0] if len(symbols_list) == 1 else family

        if completed:
            try:
                self._validate_trade_count(result)
            except AssertionError as e:
                result["status"] = "crash"
                result["error"] = str(e)
                result["elapsed_seconds"] = elapsed
                return result

            result["status"] = self._determine_status(
                result, weights=variant.get("changes", {}).get("weights")
            )
            result["elapsed_seconds"] = elapsed

            # Compute per-symbol sub-scores from the combined trades list (TR-1).
            # These are for analysis/logging only — scoring uses the portfolio-level
            # Sharpe from the combined equity curve, not any per-symbol value.
            per_sym = _compute_per_symbol_scores(result.get("trades", []))
            result["per_symbol_scores"] = per_sym
            if per_sym:
                scores_str = {
                    s: (
                        f"pf={v['profit_factor']:.2f} "
                        f"wr={v['win_rate']:.0%} "
                        f"pnl={v['net_pnl']:.2f}"
                    )
                    for s, v in per_sym.items()
                }
                _logger.info(f"Per-symbol scores [{family}]: {scores_str}")
        else:
            result["status"] = "crash"
            result["elapsed_seconds"] = elapsed

        return result

    def run_per_candidate(self) -> Dict[str, Any]:
        """
        Per-candidate strategy-family sweep.

        Pre-pass: profiles each instrument's price history (Hurst exponent,
        ADX, return autocorrelation) and routes it to the appropriate strategy
        family.  Trending instruments run momentum variants; ranging instruments
        run mean_reversion variants.

        Returns a summary dict compatible with run().
        """
        schedule = (
            ["preserve"] * self._PRESERVE_RUNS
            + ["explore"] * self._EXPLORE_RUNS
            + ["exploit"] * self._EXPLOIT_RUNS
        )

        print(f"\n{'='*60}")
        print("RESEARCH LOOP — Per-Candidate Family Selector")
        print(f"Champion Score: {self.champion_score:.3f}")
        print(
            f"Iterations per family: {len(schedule)}  "
            f"(preserve={self._PRESERVE_RUNS}, explore={self._EXPLORE_RUNS}, exploit={self._EXPLOIT_RUNS})"
        )
        if self.runs != len(schedule):
            print(f"  Note: --runs={self.runs} is ignored by run_per_candidate() — iteration count is fixed by the schedule above.")
        print(f"{'='*60}\n")

        # ── 1. Load all market data ──────────────────────────────────────
        self._load_market_data()
        print(f"Loaded {len(self.market_data)} symbols\n")

        # ── 2. Regime pre-pass ──────────────────────────────────────────
        print("Classifying instrument regimes...")
        regimes = classify_candidates(self.market_data)

        trending_symbols = [s for s, r in regimes.items() if r == "trending"]
        ranging_symbols  = [s for s, r in regimes.items() if r == "ranging"]

        print(f"  Trending ({len(trending_symbols)}): {trending_symbols}")
        print(f"  Ranging  ({len(ranging_symbols)}):  {ranging_symbols}\n")

        # ── 3. Load variants per family ──────────────────────────────────
        momentum_variants     = self._load_variants_for_family("momentum")
        mean_rev_variants     = self._load_variants_for_family("mean_reversion")

        print(f"Momentum variants: {len(momentum_variants)}")
        print(f"Mean-reversion variants: {len(mean_rev_variants)}\n")

        # TR-F6: Extract meta-params from both families combined; apply to sweep.
        all_loaded_variants = momentum_variants + mean_rev_variants
        meta = self._extract_meta_params(all_loaded_variants)
        focus_strategy = meta["focus_strategy"]
        min_improvement = meta["min_improvement"]

        if focus_strategy != "all" or min_improvement != 0.0:
            print(
                f"Meta-params: focus_strategy={focus_strategy!r}, "
                f"min_improvement={min_improvement}"
            )

        momentum_variants = self._apply_focus_strategy(momentum_variants, focus_strategy)
        mean_rev_variants = self._apply_focus_strategy(mean_rev_variants, focus_strategy)

        # Override champion_threshold with min_improvement for this run.
        saved_threshold = self.champion_threshold
        if min_improvement != 0.0:
            self.champion_threshold = min_improvement

        # ── 4. Split market data by family ───────────────────────────────
        # Build a per-family portfolio dict so each Backtester.run() call
        # receives all instruments routed to that family in one shot.
        # An instrument with no data is silently excluded (same guard as before).
        momentum_portfolio: Dict = {}
        mean_rev_portfolio: Dict = {}
        for symbol, regime in regimes.items():
            symbol_data = self.market_data.get(symbol)
            if symbol_data is None or (hasattr(symbol_data, "empty") and symbol_data.empty):
                print(f"  Skipping {symbol}: no data")
                continue
            family = strategy_family_for_regime(regime)
            if family == "momentum":
                momentum_portfolio[symbol] = symbol_data
            else:
                mean_rev_portfolio[symbol] = symbol_data

        print(
            f"Portfolio split — momentum: {list(momentum_portfolio.keys())}, "
            f"mean_reversion: {list(mean_rev_portfolio.keys())}\n"
        )

        # ── 5. Run backtests — one full-portfolio call per variant ────────
        all_results: List[Dict] = []
        keep_count = discard_count = crash_count = 0

        # Evolutionary search state shared across both families
        champion_params = self._load_champion_params()
        live_champion_score = self.champion_score

        # Sweep each family independently; variants are scored on portfolio Sharpe.
        for family, portfolio_data, variants in (
            ("momentum", momentum_portfolio, momentum_variants),
            ("mean_reversion", mean_rev_portfolio, mean_rev_variants),
        ):
            if not portfolio_data:
                print(f"No instruments routed to {family} — skipping family.")
                continue
            if not variants:
                print(f"No variants loaded for {family} — skipping family.")
                continue

            print(f"\n── Family: {family} ({len(portfolio_data)} symbols) ──")

            for i, mode in enumerate(schedule):
                for v_idx, variant in enumerate(variants):
                    effective_mode = mode
                    if mode == "exploit" and v_idx == 0:
                        effective_mode = "explore"

                    mutated = self._mutate_variant(
                        variant, i, v_idx, champion_params, effective_mode
                    )
                    # Single full-portfolio backtest — scores on combined equity curve
                    result = self._run_backtest_for_portfolio(
                        portfolio_data, mutated, i + 1, family
                    )
                    all_results.append(result)

                    if result["status"] == "keep":
                        keep_count += 1
                    elif result["status"] == "discard":
                        discard_count += 1
                    else:
                        crash_count += 1

                    # Update in-run champion using portfolio composite score
                    result_score = result.get("composite_score") or 0.0
                    if result_score > live_champion_score:
                        live_champion_score = result_score
                        champion_params = dict(mutated["changes"])

                    sharpe_str = (
                        f"{result.get('sharpe', 0):.3f}"
                        if result["status"] not in ("crash", "timeout")
                        else "n/a"
                    )
                    error_str = (
                        f" err={result.get('error', '')[:80]}"
                        if result["status"] in ("crash", "timeout", "error") and result.get("error")
                        else ""
                    )
                    print(
                        f"  [{family}] {mutated.get('name', '?')} iter={i+1} [{effective_mode}] "
                        f"PortfolioSharpe={sharpe_str} status={result['status']}{error_str}"
                    )
                    self._save_json_result(result)

        # Restore champion_threshold that may have been overridden by min_improvement (TR-F6)
        self.champion_threshold = saved_threshold

        # ── 6. Save TSV + champion update ────────────────────────────────
        tsv_path = self._save_tsv_result(all_results)

        completed = [r for r in all_results if r["status"] not in ("crash", "timeout", "error")]
        best = max(completed, key=lambda r: r.get("composite_score", 0)) if completed else None

        print(f"\n{'='*60}")
        print("Per-candidate sweep complete!")
        print(f"Results: {keep_count} keep / {discard_count} discard / {crash_count} crash")

        if best:
            symbols_str = ",".join(best.get("symbols") or [best.get("symbol", "?")])
            print(
                f"Best: Score={best.get('composite_score', 0):.4f}  "
                f"PortfolioSharpe={best.get('sharpe', 0):.3f}  "
                f"symbols=[{symbols_str}]  "
                f"run_id={best.get('run_id', '?')}"
            )
            if best.get("composite_score", 0) > self.champion_score:
                print(
                    f"New champion! Score {best.get('composite_score', 0):.4f} "
                    f"> {self.champion_score:.4f}"
                )
                self._update_champion(best)

        # Compute sweep cost metrics using the per-family variant lists (identical to run())
        variants = momentum_variants + mean_rev_variants
        metrics = self._compute_sweep_metrics(all_results, variants)

        summary = {
            "session_id": self.session_id,
            "mode": "per_candidate",
            "regimes": regimes,
            "momentum_portfolio": list(momentum_portfolio.keys()),
            "mean_rev_portfolio": list(mean_rev_portfolio.keys()),
            "total_runs": len(schedule),
            "variants_tested": len(variants),
            "variant_sources": {"json": metrics["variants_json"], "grid": metrics["variants_grid"]},
            "timing": metrics,
            "all_results": all_results,
            "keep_count": keep_count,
            "discard_count": discard_count,
            "crash_count": crash_count,
            "champion_score": self.champion_score,
            "tsv_path": str(tsv_path),
            "strategy": "per_candidate_sweep",  # For logging
            # TR-F6: meta-params applied this run (for audit trail)
            "focus_strategy": focus_strategy,
            "min_improvement": min_improvement,
        }

        # Print structured summary for cron log hygiene
        self._print_structured_summary(summary)

        # Log to project activity log (not Wiki/log.md — ops noise stays in-repo)
        self._log_to_wiki(summary)

        return summary

    def _build_champion_payload(self, result: Dict) -> Dict:
        """Build the champion JSON payload from a run result. Shared by the
        live (global) and local (per-strategy) champion writers."""
        variant_cfg = result.get("variant_config") or {}
        # TR-4: prefer explicit meta_config on the result, else from variant.
        meta_cfg = result.get("meta_config")
        if meta_cfg is None and isinstance(variant_cfg.get("meta_config"), dict):
            meta_cfg = variant_cfg.get("meta_config")

        # Leaf params: for meta champions store empty changes; for leaf keep changes.
        if result.get("strategy") == "meta" and meta_cfg is not None:
            params_payload: Dict = {}
        else:
            params_payload = variant_cfg.get("changes", {}) or {}

        champion_data = {
            "version": f"v{self.session_id}-promoted",
            "strategy": result.get("strategy"),
            "params": params_payload,
            # portfolio_sharpe is the primary sort/promote field (TR-1):
            # the Sharpe ratio computed from the combined portfolio equity curve.
            "portfolio_sharpe": result.get("sharpe"),
            # "sharpe" retained for backward compatibility with pre-TR-1 tooling.
            "sharpe": result.get("sharpe"),
            "max_drawdown": result.get("max_drawdown"),
            "win_rate": result.get("win_rate"),
            "profit_factor": result.get("profit_factor"),
            "total_return": result.get("total_return"),
            "composite_score": result.get("composite_score") or _composite_score(
                sharpe=result.get("sharpe", 0.0),
                max_drawdown_pct=result.get("max_drawdown", 0.0),
                profit_factor=result.get("profit_factor", 0.0),
                trades_per_year=(result.get("trade_profile") or {}).get("trades_per_year"),
            ),
            # per_symbol_scores: analysis breakdown from _compute_per_symbol_scores (TR-1).
            # Empty dict for champions promoted from the single-stock path (run()).
            "per_symbol_scores": result.get("per_symbol_scores", {}),
            "run_id": result.get("run_id"),
            "last_updated": datetime.now().isoformat()
        }
        # TR-4: persist full meta genome when present
        if meta_cfg is not None:
            from strategies.meta_config import normalize_meta_config

            champion_data["meta_config"] = normalize_meta_config(meta_cfg)

        return champion_data

    def _intra_champion_file(self, strategy: Optional[str] = None) -> Path:
        """Intra-strategy champion file — current_champion_{strategy}.json.

        Each strategy family (mean_reversion, momentum, meta) is compared and
        mutated against its OWN history here, never against another family's
        score/params (those aren't comparable — different parameter keys/shape,
        see _mutate_variant's exploit-mode dedup). This is what run()/run_meta()
        read and write to grow independently. current_champion.json (no suffix)
        is the separate inter-strategy champion — the single file live_executor.py
        reads, updated only when a strategy's intra champion also beats whichever
        strategy currently holds that cross-family comparison (see run()/run_meta()).

        strategy defaults to self.strategy_name, but callers running a family
        that doesn't use strategy_name for its own identity (run_meta() leaves
        strategy_name at an inert leaf value — see scheduled_research.py) must
        pass it explicitly to avoid colliding with that leaf's own file.
        """
        return self.output_dir / f"current_champion_{strategy or self.strategy_name}.json"

    def _load_intra_champion_score(self, strategy: Optional[str] = None) -> float:
        """Load a strategy's own intra-strategy champion score (see _intra_champion_file)."""
        intra_file = self._intra_champion_file(strategy)
        if intra_file.exists():
            try:
                with open(intra_file) as f:
                    data = json.load(f)
                return data.get("composite_score") or data.get("portfolio_sharpe") or 1.0
            except Exception:
                _logger.error(
                    "Failed to load intra-strategy champion score from %s — using default 1.0",
                    intra_file,
                    exc_info=True,
                )
        return 1.0

    def _load_intra_champion_params(self, strategy: Optional[str] = None) -> Optional[Dict]:
        """Load a strategy's own intra-strategy champion params, for exploit-mode
        mutation. Leaf strategies only — meta's genome lives under 'meta_config',
        not 'params'; see _load_champion_meta_config."""
        intra_file = self._intra_champion_file(strategy)
        if intra_file.exists():
            try:
                with open(intra_file) as f:
                    data = json.load(f)
                return data.get("params") or data.get("changes") or None
            except Exception:
                pass
        return None

    def _update_intra_champion(self, result: Dict, strategy: Optional[str] = None) -> None:
        """Write a strategy's own intra-strategy champion file (self-improvement,
        not necessarily promoted to the inter-strategy live file — see run()/run_meta())."""
        intra_file = self._intra_champion_file(strategy)
        champion_data = self._build_champion_payload(result)
        with open(intra_file, 'w') as f:
            json.dump(champion_data, f, indent=2)
        print(f"Intra-strategy champion updated ({champion_data.get('strategy')}): {intra_file}")
        try:
            emit_event(
                "INTRA_CHAMPION_OK",
                job="research_loop",
                severity="INFO",
                message=f"intra-strategy champion improved for {champion_data.get('strategy')}",
                run_id=champion_data.get("run_id"),
                metrics={
                    "strategy": champion_data.get("strategy"),
                    "composite_score": champion_data.get("composite_score"),
                },
            )
        except Exception:
            pass

    def _update_champion(self, result: Dict):
        """Update the inter-strategy (live) champion file (current_champion.json)
        — the one live_executor.py reads. Called for real promotions only; see
        run()/run_meta() for the intra-vs-inter comparison that decides whether
        to call this."""
        champion_file = self.output_dir / "current_champion.json"
        champion_data = self._build_champion_payload(result)

        with open(champion_file, 'w') as f:
            json.dump(champion_data, f, indent=2)

        print(f"Champion updated: {champion_file}")

        # Ops event + sparse HMAC lifecycle seal
        try:
            emit_event(
                "PROMOTE_OK",
                job="research_loop",
                severity="INFO",
                message=f"champion promoted {champion_data.get('version')}",
                champion=champion_data.get("version"),
                run_id=champion_data.get("run_id"),
                metrics={
                    "strategy": champion_data.get("strategy"),
                    "composite_score": champion_data.get("composite_score"),
                    "sharpe": champion_data.get("sharpe"),
                },
            )
        except Exception:
            pass
        try:
            from security.lifecycle import try_append_lifecycle
            try_append_lifecycle(
                "STRATEGY_PROMOTED",
                {
                    "version": champion_data.get("version"),
                    "strategy": champion_data.get("strategy"),
                    "run_id": champion_data.get("run_id"),
                    "composite_score": champion_data.get("composite_score"),
                    "sharpe": champion_data.get("sharpe"),
                },
                job="research_loop",
            )
        except Exception:
            pass

    def _print_structured_summary(self, summary: Dict[str, Any]):
        """
        Print a structured summary with key metrics for cron log hygiene.

        Includes: backtest counts, Sharpe statistics, trade volume stats, and anomaly flags.
        """
        all_results = summary.get("all_results", [])
        if not all_results:
            return

        completed = [r for r in all_results if r.get("status") not in ("crash", "timeout", "error")]
        crashed = [r for r in all_results if r.get("status") in ("crash", "timeout", "error")]

        # Backtest count summary
        print(f"\n{'='*60}")
        print("STRUCTURED SUMMARY")
        print(f"{'='*60}")
        print("Backtest Counts:")
        print(f"  Completed: {len(completed)}")
        print(f"  Crashed/Timeout: {len(crashed)}")
        print(f"  Total: {len(all_results)}")

        # Sharpe ratio statistics
        sharpes = [r.get("sharpe", 0) for r in completed]
        if sharpes:
            sharpe_min = min(sharpes)
            sharpe_max = max(sharpes)
            sharpe_mean = sum(sharpes) / len(sharpes)
            sharpe_std = (sum((x - sharpe_mean) ** 2 for x in sharpes) / len(sharpes)) ** 0.5

            print("\nSharpe Ratio Range:")
            print(f"  Min: {sharpe_min:.3f}")
            print(f"  Max: {sharpe_max:.3f}")
            print(f"  Mean: {sharpe_mean:.3f}")
            print(f"  StdDev: {sharpe_std:.3f}")

        # Trade volume statistics
        trades = [r.get("num_trades", 0) for r in completed]
        if trades:
            trades_min = min(trades)
            trades_max = max(trades)
            trades_mean = sum(trades) / len(trades)

            print("\nTrade Volume Stats:")
            print(f"  Min Trades: {trades_min}")
            print(f"  Max Trades: {trades_max}")
            print(f"  Avg Trades: {trades_mean:.1f}")

        # Timing / Sweep Cost (inserted after Trade Volume Stats, before Anomalies)
        timing = summary.get("timing", {}) or {}
        sources = summary.get("variant_sources", {}) or {}
        total_b = len(all_results)
        tot_e = timing.get("total_elapsed", 0.0)
        avg_e = timing.get("avg_elapsed", 0.0)
        max_e = timing.get("max_elapsed", 0.0)
        p95_e = timing.get("p95_elapsed", 0.0)
        v_m = summary.get("variants_tested", 0)
        v_a = sources.get("json", 0)
        v_b = sources.get("grid", 0)
        print("\nTiming / Sweep Cost:")
        print(f"  Total backtests: {total_b}")
        print(f"  Total elapsed: {tot_e:.1f}s")
        print(f"  Avg per backtest: {avg_e:.1f}s")
        print(f"  Max: {max_e:.1f}s   p95: {p95_e:.1f}s")
        print(f"  Variants: {v_m} (JSON files: {v_a}, auto-generated grid: {v_b})")

        # Anomaly flags
        anomalies = []

        # Check for excessively high trade counts (>200) — warn with profile, do not crash
        excessive_trades = [r for r in completed if r.get("num_trades", 0) > 200]
        if excessive_trades:
            worst = max(excessive_trades, key=lambda r: r.get("num_trades", 0))
            tp = worst.get("trade_profile") or {}
            if not tp and worst.get("trades"):
                tp = compute_trade_profile(worst.get("trades") or [])
            anomalies.append(
                f"HIGH_TRADE_COUNT: {len(excessive_trades)} strategies with >200 trades "
                f"(worst n={worst.get('num_trades')}, "
                f"median_hold_days={tp.get('median_hold_days')}, "
                f"pct_holds_lt_2d={tp.get('pct_holds_lt_2d')}, "
                f"n_partial_sells={tp.get('n_partial_sells')})"
            )

        # Check for Sharpe cliffs (big gaps between runs)
        if len(sharpes) > 1:
            sharpe_diffs = [abs(sharpes[i] - sharpes[i-1]) for i in range(1, len(sharpes))]
            large_jumps = [d for d in sharpe_diffs if d > 3.0]
            if large_jumps:
                anomalies.append(f"SHARPE_CLIFF: {len(large_jumps)} transitions with >3.0 Sharpe jump")

        # Check for zero Sharpes (degenerate runs)
        zero_sharpe = [r for r in completed if r.get("sharpe", 0) == 0]
        if zero_sharpe:
            anomalies.append(f"ZERO_SHARPE: {len(zero_sharpe)} completed runs with Sharpe=0")

        if anomalies:
            print("\nAnomalies Detected:")
            for anomaly in anomalies:
                print(f"  ⚠️ {anomaly}")
        else:
            print("\nAnomalies: none")

        print(f"{'='*60}\n")

    def _log_to_wiki(self, summary: Dict[str, Any]):
        """
        Prepend a summary line to the project activity log after sweep completes
        (logs/activity.md — newest-first). Kept name for test compatibility.

        Format: ## [YYYY-MM-DD] waldo-trader | backtest | sweep —
                strategy: X, runs: N, best_sharpe: Y.YY, avg_trades: Z, status: OK/ALERT

        Status is OK if all runs completed; ALERT if any crashes, timeouts, or degenerate.
        """
        all_results = summary.get("all_results", [])

        if not all_results:
            return  # Nothing to log if no results

        # Calculate best_sharpe
        completed_results = [r for r in all_results if r.get("status") not in ("crash", "timeout", "error", "degenerate")]
        best_sharpe = max(
            (r.get("sharpe", 0) for r in completed_results),
            default=0.0
        )

        # Calculate avg_trades
        all_trades = [r.get("num_trades", 0) for r in all_results if r.get("status") not in ("crash", "timeout", "error")]
        avg_trades = sum(all_trades) / len(all_trades) if all_trades else 0

        # Determine status
        crash_count = sum(1 for r in all_results if r.get("status") in ("crash", "timeout", "error", "degenerate"))
        status = "ALERT" if crash_count > 0 else "OK"

        # Get strategy name
        strategy = summary.get("strategy", "unknown")
        num_runs = summary.get("total_runs", 0)

        # Extract new sweep cost fields (graceful fallback if absent)
        variants = summary.get("variants_tested", 0)
        sources = summary.get("variant_sources", {}) or {}
        grid_g = sources.get("grid", 0)
        timing = summary.get("timing", {}) or {}
        avg_el = timing.get("avg_elapsed", 0.0)
        tot_el = timing.get("total_elapsed", 0.0)

        # Format log line
        today = datetime.now().strftime("%Y-%m-%d")
        log_line = (
            f"## [{today}] waldo-trader | backtest | sweep — "
            f"strategy: {strategy}, runs: {num_runs}, best_sharpe: {best_sharpe:.2f}, "
            f"avg_trades: {avg_trades:.0f}, variants: {variants} (grid:{grid_g}), avg_elapsed: {avg_el:.1f}s, total_elapsed: {tot_el:.1f}s, status: {status}\n"
        )

        # WIKI_LOG_PATH defaults to logs/activity.md; tests may patch it.
        try:
            target = WIKI_LOG_PATH
            target.parent.mkdir(parents=True, exist_ok=True)
            existing_content = target.read_text(encoding="utf-8") if target.exists() else ""
            target.write_text(log_line + existing_content, encoding="utf-8")
            print(f"Logged to activity log: {log_line.strip()}")
        except Exception as e:
            print(f"Warning: Could not write activity log: {e}")

        # Structured ops event (events.jsonl) — machine-readable twin of activity line
        try:
            for r in all_results:
                st = r.get("status")
                if st in ("crash", "timeout", "error", "degenerate"):
                    code = {
                        "crash": "BT_CRASH",
                        "timeout": "BT_TIMEOUT",
                        "degenerate": "BT_DEGENERATE",
                        "error": "BT_CRASH",
                    }.get(st, "BT_CRASH")
                    emit_event(
                        code,
                        job="research_loop",
                        severity="WARN",
                        message=f"{strategy} run status={st}",
                        run_id=r.get("run_id"),
                        metrics={"status": st, "sharpe": r.get("sharpe"), "num_trades": r.get("num_trades")},
                    )
            emit_event(
                "SWEEP_SUMMARY",
                job="research_loop",
                severity="WARN" if status == "ALERT" else "INFO",
                message=log_line.strip().lstrip("# ").strip(),
                metrics={
                    "status": status,
                    "strategy": strategy,
                    "runs": num_runs,
                    "best_sharpe": best_sharpe,
                    "avg_trades": avg_trades,
                    "variants": variants,
                    "crash_count": crash_count,
                },
            )
        except Exception as e:
            print(f"Warning: Could not emit sweep event: {e}")


# ======================= CRON INSTALLER =======================

_CRON_TAG = "# waldo-trader autoresearch"
_CRON_WRAPPER = Path(__file__).parent / "run_loop_cron.sh"


def _install_cron() -> int:
    """
    Install (or replace) the daily cron entry for the autoresearch loop.

    Schedule: 09:30 America/New_York on weekdays (Mon–Fri).
    Cron itself has no timezone awareness, so we set TZ in the entry.
    The entry is tagged with _CRON_TAG so it can be replaced idempotently.
    Returns 0 on success, 1 on error.
    """
    import subprocess

    repo_dir = Path(__file__).parent.resolve()
    log_dir = repo_dir / "logs"
    log_dir.mkdir(exist_ok=True)

    # Build the cron line.
    # TZ= sets the clock used by cron for *this entry* on systems that support
    # per-entry TZ (vixie-cron / fcron / systemd-cron all do).
    # The wrapper handles locking to prevent overlapping runs.
    wrapper = str(_CRON_WRAPPER)
    cron_line = (
        f"TZ=America/New_York 30 9 * * 1-5 {wrapper} {_CRON_TAG}"
    )

    # Read existing crontab (may be empty)
    result = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    existing_lines: list[str]
    if result.returncode == 0:
        existing_lines = result.stdout.splitlines()
    else:
        # No crontab yet — start fresh
        existing_lines = []

    # Remove any previous waldo-trader entry
    filtered = [ln for ln in existing_lines if _CRON_TAG not in ln]

    # Append new entry
    filtered.append(cron_line)
    new_crontab = "\n".join(filtered) + "\n"

    install = subprocess.run(
        ["crontab", "-"],
        input=new_crontab,
        capture_output=True,
        text=True,
    )
    if install.returncode != 0:
        print(f"ERROR: crontab install failed: {install.stderr.strip()}")
        return 1

    print("Cron entry installed:")
    print(f"  {cron_line}")
    print(f"  Logs → {log_dir}/cron_loop_YYYYMMDD.log")
    print("Verify with:  crontab -l")
    return 0


# ======================= CLI INTERFACE =======================

def main():
    parser = argparse.ArgumentParser(
        description="Autonomous Strategy Research Loop",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python research_loop.py --strategy mean_reversion --runs 10
  python research_loop.py --strategy momentum --runs 5
  python research_loop.py --strategy mean_reversion --runs 3  # Quick test
        """
    )
    
    parser.add_argument(
        "--strategy",
        type=str,
        default=DEFAULT_STRATEGY,
        help=f"Strategy to research (default: {DEFAULT_STRATEGY})"
    )
    
    parser.add_argument(
        "--runs",
        type=int,
        default=10,
        help="Number of iterations to run (default: 10)"
    )
    
    parser.add_argument(
        "--max-runs",
        type=int,
        default=ResearchLoop._DEFAULT_MAX_RUNS,
        help="Hard cap for --runs to prevent duration creep (default: 50)"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Output directory for results (default: results)"
    )
    
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick mode: fewer iterations for testing"
    )

    parser.add_argument(
        "--per-candidate",
        action="store_true",
        dest="per_candidate",
        help=(
            "Per-candidate mode: profile each instrument's regime (Hurst, ADX, "
            "autocorrelation) and route it to momentum or mean_reversion variants "
            "automatically.  Ignores --strategy."
        )
    )

    parser.add_argument(
        "--meta",
        action="store_true",
        dest="meta",
        help=(
            "TR-4 meta-config evolution: mutate MetaStrategy knobs (C·σ gate, "
            "confidence floor, size scale, …) and score full-portfolio composite."
        )
    )

    parser.add_argument(
        "--install-cron",
        action="store_true",
        dest="install_cron",
        help=(
            "Install (or update) the daily cron entry that fires this loop at 09:30 "
            "America/New_York.  Writes logs to logs/cron_loop_YYYYMMDD.log.  "
            "Idempotent — safe to run multiple times."
        )
    )

    args = parser.parse_args()

    # --install-cron: wire the daily scheduled trigger and exit
    if args.install_cron:
        return _install_cron()

    # Quick mode adjustments
    runs = 3 if args.quick else args.runs

    # Create and run the research loop
    loop = ResearchLoop(
        strategy_name=args.strategy,
        runs=runs,
        max_runs=args.max_runs,
        output_dir=args.output_dir
    )

    try:
        if args.meta:
            summary = loop.run_meta()
        elif args.per_candidate:
            summary = loop.run_per_candidate()
        else:
            summary = loop.run()

        print("\nFinal Summary:")
        print(f"  Strategy: {summary['strategy']}")
        print(f"  Total Runs: {summary['total_runs']}")
        print(f"  Kept: {summary['keep_count']}, Discarded: {summary['discard_count']}, Crashed: {summary['crash_count']}")

        return 0
    except KeyboardInterrupt:
        print("\n\nResearch loop interrupted by user")
        return 1
    except Exception as e:
        print(f"\n\nError in research loop: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
