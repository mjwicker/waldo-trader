#!/usr/bin/env python3
"""
Trading AutoResearch - prepare.py
Core data utilities and ticker configuration.
AI coding agents should still avoid editing strategy logic here, but the ticker
lists and screener integration are intentionally modifiable by the main agent.
"""

import time

import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
import json
from dataclasses import dataclass
from typing import Dict, List

# ========================= CONFIG =========================
SIMULATED_CAPITAL = 100_000.0
CHAMPION_ALLOCATION = 0.5  # 50% Champion, 50% Experimental Lab
DATA_CACHE_DIR = Path("data")
DATA_MAX_AGE_HOURS = 20   # refresh cache if older than this (covers weekends: Fri→Mon = 72h)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)
DATA_CACHE_DIR.mkdir(exist_ok=True, parents=True)

_SCREENED_DATA_DIR = Path("waldotrader_data")
_SCREENED_MAX_AGE_SECONDS = 8 * 86_400  # 8 days

# Default tickers for different segments (used as fallback by load_screened_tickers)
GROWTH_TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AMD"]
STABLE_TICKERS = ["AAPL", "MSFT", "JNJ", "PG", "KO"]

def load_screened_tickers() -> tuple[list[str], list[str]]:
    """
    Return ``(growth_tickers, stable_tickers)`` sourced from the screener and
    trend-finder JSON outputs.

    Falls back to the hardcoded ``GROWTH_TICKERS`` / ``STABLE_TICKERS`` constants
    when either file is:
      - missing (screener / trend finder have never run)
      - unreadable (parse error or truncated write)
      - older than 8 days (stale — screener is weekly, so 8 days catches a missed run)
    """
    stable_file = _SCREENED_DATA_DIR / "stable_candidates.json"
    trend_file  = _SCREENED_DATA_DIR / "trend_candidates.json"
    now = time.time()

    stable: list[str] | None = None
    if stable_file.exists() and (now - stable_file.stat().st_mtime) < _SCREENED_MAX_AGE_SECONDS:
        try:
            with stable_file.open() as fh:
                data = json.load(fh)
            stable = [s["symbol"] for s in data.get("stocks", [])]
        except Exception as exc:
            print(f"[WARN] load_screened_tickers: could not read stable_candidates.json: {exc}")

    growth: list[str] | None = None
    if trend_file.exists() and (now - trend_file.stat().st_mtime) < _SCREENED_MAX_AGE_SECONDS:
        try:
            with trend_file.open() as fh:
                data = json.load(fh)
            growth = [c["symbol"] for c in data.get("candidates", [])]
        except Exception as exc:
            print(f"[WARN] load_screened_tickers: could not read trend_candidates.json: {exc}")

    if stable is None:
        print("[INFO] load_screened_tickers: stable_candidates.json missing/stale — using STABLE_TICKERS")
        stable = STABLE_TICKERS

    if growth is None:
        print("[INFO] load_screened_tickers: trend_candidates.json missing/stale — using GROWTH_TICKERS")
        growth = GROWTH_TICKERS

    return growth, stable


@dataclass
class ExperimentResult:
    experiment_id: str
    level: str
    timestamp: str
    capital: float
    final_value: float
    total_return: float
    sharpe: float
    max_drawdown: float
    profit_factor: float
    win_rate: float
    composite_score: float
    metadata: Dict

_FETCH_LOG_PATH = _SCREENED_DATA_DIR / "market_data_fetch_log.jsonl"
_DOWNLOAD_MAX_ATTEMPTS = 3
_DOWNLOAD_BACKOFF_BASE_S = 0.5


def _frame_usable(df) -> bool:
    """True if df looks like non-empty OHLCV usable for strategy/backtest."""
    if df is None:
        return False
    try:
        if getattr(df, "empty", True):
            return False
        return len(df) > 0
    except Exception:
        return False


def _read_cache_csv(cache_file: Path):
    """Load a cached CSV; return None on failure or empty."""
    try:
        df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if df.index.name != "Date":
            df.index.name = "Date"
        return df if _frame_usable(df) else None
    except Exception:
        return None


def _append_fetch_log(record: dict) -> None:
    """Append one JSONL attempt record. Never raises."""
    try:
        _FETCH_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with _FETCH_LOG_PATH.open("a") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
    except Exception:
        pass


def _emit_market_data_event(code: str, message: str, **metrics) -> None:
    try:
        from logging_utils import emit_event
        emit_event(
            code,
            job="download_data",
            severity="WARN" if code != "MARKET_DATA_FAIL" else "ERROR",
            message=message,
            metrics=metrics or None,
        )
    except Exception:
        pass


def download_data(tickers: List[str], period: str = "5y") -> Dict:
    """Download historical OHLCV for tickers with cache, retry, and empty-guard.

    Per-symbol isolation: one bad ticker does not abort the batch.
    Never overwrites a non-empty cache with an empty Yahoo response
    (``cache_action=keep_stale``). Returns ``{ticker: DataFrame}`` for symbols
    that resolved to usable bars (missing keys = failed after retries).
    """
    data: Dict = {}
    max_age_seconds = DATA_MAX_AGE_HOURS * 3600

    for ticker in tickers:
        cache_file = DATA_CACHE_DIR / f"{ticker}_{period}.csv"
        existing = _read_cache_csv(cache_file) if cache_file.exists() else None
        cache_fresh = (
            existing is not None
            and cache_file.exists()
            and (time.time() - cache_file.stat().st_mtime) < max_age_seconds
        )

        if cache_fresh:
            data[ticker] = existing
            _append_fetch_log({
                "ts": time.time(),
                "symbol": ticker,
                "period": period,
                "source": "cache",
                "attempt": 0,
                "ok": True,
                "rows": len(existing),
                "last_bar_date": str(existing.index[-1]) if len(existing) else None,
                "latency_ms": 0,
                "error_class": None,
                "error_msg": None,
                "cache_action": "use_fresh",
            })
            continue

        last_err_class = None
        last_err_msg = None
        got: object | None = None

        for attempt in range(1, _DOWNLOAD_MAX_ATTEMPTS + 1):
            t0 = time.time()
            try:
                df = yf.download(ticker, period=period, progress=False)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                latency_ms = int((time.time() - t0) * 1000)
                if _frame_usable(df):
                    try:
                        df.to_csv(cache_file)
                        cache_action = "write"
                    except Exception as wexc:
                        cache_action = f"write_fail:{type(wexc).__name__}"
                    data[ticker] = df
                    got = df
                    _append_fetch_log({
                        "ts": time.time(),
                        "symbol": ticker,
                        "period": period,
                        "source": "yfinance",
                        "attempt": attempt,
                        "ok": True,
                        "rows": len(df),
                        "last_bar_date": str(df.index[-1]) if len(df) else None,
                        "latency_ms": latency_ms,
                        "error_class": None,
                        "error_msg": None,
                        "cache_action": cache_action,
                    })
                    break

                last_err_class = "EmptyFrame"
                last_err_msg = "yfinance returned empty frame"
                _append_fetch_log({
                    "ts": time.time(),
                    "symbol": ticker,
                    "period": period,
                    "source": "yfinance",
                    "attempt": attempt,
                    "ok": False,
                    "rows": 0,
                    "last_bar_date": None,
                    "latency_ms": latency_ms,
                    "error_class": last_err_class,
                    "error_msg": last_err_msg,
                    "cache_action": "none",
                })
                if attempt < _DOWNLOAD_MAX_ATTEMPTS:
                    _emit_market_data_event(
                        "MARKET_DATA_RETRY",
                        f"{ticker}: empty frame attempt {attempt}",
                        symbol=ticker, attempt=attempt,
                    )
                    time.sleep(_DOWNLOAD_BACKOFF_BASE_S * (2 ** (attempt - 1)))
            except Exception as exc:
                latency_ms = int((time.time() - t0) * 1000)
                last_err_class = type(exc).__name__
                last_err_msg = str(exc)[:300]
                _append_fetch_log({
                    "ts": time.time(),
                    "symbol": ticker,
                    "period": period,
                    "source": "yfinance",
                    "attempt": attempt,
                    "ok": False,
                    "rows": 0,
                    "last_bar_date": None,
                    "latency_ms": latency_ms,
                    "error_class": last_err_class,
                    "error_msg": last_err_msg,
                    "cache_action": "none",
                })
                if attempt < _DOWNLOAD_MAX_ATTEMPTS:
                    _emit_market_data_event(
                        "MARKET_DATA_RETRY",
                        f"{ticker}: {last_err_class} attempt {attempt}",
                        symbol=ticker, attempt=attempt, error_class=last_err_class,
                    )
                    time.sleep(_DOWNLOAD_BACKOFF_BASE_S * (2 ** (attempt - 1)))

        if got is not None:
            continue

        # Fall back to last-good cache rather than poisoning with empty
        if existing is not None:
            data[ticker] = existing
            _append_fetch_log({
                "ts": time.time(),
                "symbol": ticker,
                "period": period,
                "source": "cache",
                "attempt": _DOWNLOAD_MAX_ATTEMPTS,
                "ok": True,
                "rows": len(existing),
                "last_bar_date": str(existing.index[-1]) if len(existing) else None,
                "latency_ms": 0,
                "error_class": last_err_class,
                "error_msg": last_err_msg,
                "cache_action": "keep_stale",
            })
            _emit_market_data_event(
                "MARKET_DATA_STALE_FALLBACK",
                f"{ticker}: keep_stale after failed refresh",
                symbol=ticker,
                error_class=last_err_class,
            )
        else:
            _append_fetch_log({
                "ts": time.time(),
                "symbol": ticker,
                "period": period,
                "source": "yfinance",
                "attempt": _DOWNLOAD_MAX_ATTEMPTS,
                "ok": False,
                "rows": 0,
                "last_bar_date": None,
                "latency_ms": 0,
                "error_class": last_err_class,
                "error_msg": last_err_msg,
                "cache_action": "missing",
            })
            _emit_market_data_event(
                "MARKET_DATA_FAIL",
                f"{ticker}: no usable bars after {_DOWNLOAD_MAX_ATTEMPTS} attempts",
                symbol=ticker,
                error_class=last_err_class,
            )

    return data

def calculate_metrics(equity_curve: pd.Series) -> Dict:
    """Calculate standard trading metrics from equity curve."""
    returns = equity_curve.pct_change().dropna()
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0
    
    if len(returns) < 2:
        return {"error": "Insufficient data"}
    
    sharpe = returns.mean() / returns.std() * np.sqrt(252) if returns.std() != 0 else 0.0
    
    # Max drawdown
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = drawdown.min()
    
    # Simple profit factor and win rate (needs improvement later)
    winning_days = returns[returns > 0]
    losing_days = returns[returns < 0]
    profit_factor = winning_days.sum() / abs(losing_days.sum()) if len(losing_days) > 0 else float('inf')
    win_rate = len(winning_days) / len(returns) if len(returns) > 0 else 0.0
    
    return {
        "total_return": float(total_return),
        "sharpe": float(sharpe),
        "max_drawdown": float(max_drawdown),
        "profit_factor": float(profit_factor),
        "win_rate": float(win_rate),
    }

def calculate_composite_score(metrics: Dict, weights: Dict = None) -> float:
    """Custom composite success metric - this is one of the levels that can evolve."""
    if weights is None:
        weights = {
            "sharpe": 0.25,
            "profit_factor": 0.20,
            "win_rate": 0.15,
            "drawdown_penalty": 0.40
        }
    
    score = 0.0
    score += weights.get("sharpe", 0.25) * min(metrics.get("sharpe", 0.0), 3.0)  # cap at 3.0
    score += weights.get("profit_factor", 0.20) * min(metrics.get("profit_factor", 1.0), 5.0)
    score += weights.get("win_rate", 0.15) * metrics.get("win_rate", 0.0)
    
    # Drawdown penalty (inverted)
    dd = abs(metrics.get("max_drawdown", 0.0))
    score += weights.get("drawdown_penalty", 0.40) * (1.0 - min(dd, 0.5) * 2)
    
    return float(score)

def save_result(result: ExperimentResult):
    """Save experiment result to disk."""
    filepath = RESULTS_DIR / f"{result.experiment_id}.json"
    with open(filepath, 'w') as f:
        json.dump(result.__dict__, f, indent=2, default=str)
    print(f"Result saved: {result.experiment_id} | Composite: {result.composite_score:.4f}")

print("✅ prepare.py loaded - Trading AutoResearch framework ready.")
print(f"Simulated Capital: ${SIMULATED_CAPITAL:,.0f} | Champion Alloc: {CHAMPION_ALLOCATION*100}%")
