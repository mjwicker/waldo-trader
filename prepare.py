#!/usr/bin/env python3
"""
Trading AutoResearch - prepare.py
Core data utilities and ticker configuration.
AI coding agents should still avoid editing strategy logic here, but the ticker
lists and screener integration are intentionally modifiable by the main agent.
"""

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ========================= CONFIG =========================
SIMULATED_CAPITAL = 100_000.0
CHAMPION_ALLOCATION = 0.5  # 50% Champion, 50% Experimental Lab
DATA_CACHE_DIR = Path("data")
DATA_MAX_AGE_HOURS = 20   # refresh cache if older than this (covers weekends: Fri→Mon = 72h)
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True, parents=True)
DATA_CACHE_DIR.mkdir(exist_ok=True, parents=True)

# Sharpe annualization floors (TR-SHARPE-FLOOR-1).
# n>=30 is the textbook large-sample floor (CLT rule of thumb). Lo (2002),
# "The Statistics of Sharpe Ratios," shows sampling error is about
# sqrt((1 + 0.5*SR^2)/n); fewer than ~6 weeks of daily returns cannot
# support sqrt(252) annualization.
_MIN_SHARPE_OBS = 30
# Non-zero return days as a trade-activity proxy. A handful of identical
# blips on an otherwise flat curve is what produced the 580–1340 Sharpes.
_MIN_SHARPE_NONZERO = 10
# 0.5% annualized volatility as a daily-variance floor:
# daily_std = 0.005 / sqrt(252) ≈ 3.15e-4, variance ≈ 9.92e-8.
# Below that the equity curve is numerically flat (the exp_* artifacts all
# had max_drawdown=0.0). This is a numerical floor, not a performance filter:
# 0.5% ann. vol is below cash-like T-bill ranges in most regimes.
_MIN_ANNUALIZED_VOL = 0.005
_MIN_RETURNS_VARIANCE = (_MIN_ANNUALIZED_VOL / float(np.sqrt(252.0))) ** 2

_SCREENED_DATA_DIR = Path("waldotrader_data")
_SCREENED_MAX_AGE_SECONDS = 8 * 86_400  # 8 days

# Default tickers for different segments (used as fallback by load_screened_tickers)
GROWTH_TICKERS = ["SPY", "QQQ", "NVDA", "TSLA", "AMD"]
STABLE_TICKERS = ["AAPL", "MSFT", "JNJ", "PG", "KO"]

UNIVERSE_ENV = "WALDO_TRADER_UNIVERSE"
UNIVERSE_MODES = ("capped", "full", "screened")
_universe_logger = logging.getLogger("waldotrader.universe")
_last_universe_line: str | None = None


def universe_mode() -> str:
    """Universe mode from WALDO_TRADER_UNIVERSE (default ``capped``).

    An unknown value raises ValueError: a typo in a systemd drop-in must stop
    the run, not silently fall back to the capped list.
    """
    mode = os.environ.get(UNIVERSE_ENV, "").strip().lower() or "capped"
    if mode not in UNIVERSE_MODES:
        raise ValueError(
            f"{UNIVERSE_ENV}={mode!r} is not valid; expected one of {', '.join(UNIVERSE_MODES)}"
        )
    return mode


def has_usable_5y_cache(symbol: str, cache_dir: Path | None = None) -> bool:
    """True when ``{cache_dir}/{symbol}_5y.csv`` exists with data rows (more than a header)."""
    path = (cache_dir if cache_dir is not None else DATA_CACHE_DIR) / f"{symbol}_5y.csv"
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        with path.open() as fh:
            fh.readline()
            return bool(fh.readline().strip())
    except OSError:
        return False


def full_universe_symbols(data_dir: Path | None = None) -> list[str]:
    """Every symbol the screener scored: index members cache plus BlackRock cache.

    Stable order, deduped. Missing or unreadable files raise: the full mode must
    not quietly shrink to a partial universe.
    """
    base = data_dir if data_dir is not None else _SCREENED_DATA_DIR
    with (base / "index_members_cache.json").open() as fh:
        members = [row["symbol"] for row in json.load(fh)]
    blackrock: list[str] = []
    br_file = base / "blackrock_sector_cache.json"
    if br_file.exists():
        with br_file.open() as fh:
            blackrock = list(json.load(fh))
    return list(dict.fromkeys([*members, *blackrock]))


def _screened_full_symbols(data_dir: Path) -> tuple[list[str], list[str]]:
    """(trend, stable) symbols from the uncapped ``*_full.json`` screener archives."""
    with (data_dir / "stable_candidates_full.json").open() as fh:
        stable = [s["symbol"] for s in json.load(fh).get("stocks", [])]
    with (data_dir / "trend_candidates_full.json").open() as fh:
        growth = [c["symbol"] for c in json.load(fh).get("candidates", [])]
    return growth, stable


def _log_universe_counts(mode: str, universe: int, cached: int, skipped: int) -> None:
    """One clear line per distinct (mode, counts) so repeated calls do not spam the log."""
    global _last_universe_line
    line = f"UNIVERSE mode={mode} universe={universe} cached={cached} skipped_no_5y_cache={skipped}"
    if line == _last_universe_line:
        return
    _last_universe_line = line
    print(f"[INFO] {line}")
    _universe_logger.info(line)


def _load_uncapped(mode: str) -> tuple[list[str], list[str]]:
    """``full`` / ``screened``: symbols with a usable 5y cache; never downloads."""
    if mode == "full":
        all_syms = full_universe_symbols()
        growth_all, stable_all = list(all_syms), []
    else:
        growth_all, stable_all = _screened_full_symbols(_SCREENED_DATA_DIR)
        all_syms = list(dict.fromkeys([*growth_all, *stable_all]))
    cached = {s for s in all_syms if has_usable_5y_cache(s)}
    _log_universe_counts(mode, len(all_syms), len(cached), len(all_syms) - len(cached))
    return [s for s in growth_all if s in cached], [s for s in stable_all if s in cached]


def load_screened_tickers() -> tuple[list[str], list[str]]:
    """Return ``(growth_tickers, stable_tickers)`` for the mode in WALDO_TRADER_UNIVERSE.

    ``capped`` (default) reads today's live capped files, see ``_load_capped``.
    ``full`` and ``screened`` read the uncapped universe and keep only symbols
    with a usable ``data/{SYMBOL}_5y.csv``. Unknown mode raises ValueError.
    """
    mode = universe_mode()
    if mode == "capped":
        return _load_capped()
    return _load_uncapped(mode)


def _load_capped() -> tuple[list[str], list[str]]:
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
    metadata: dict

_FETCH_LOG_PATH = _SCREENED_DATA_DIR / "market_data_fetch_log.jsonl"
_DOWNLOAD_MAX_ATTEMPTS = 3
_DOWNLOAD_BACKOFF_BASE_S = 0.5


def _drop_incomplete_bars(df: "pd.DataFrame") -> "pd.DataFrame":
    """Drop rows where Close is NaN (incomplete trading day — market hasn't opened/closed yet).

    yfinance returns today's row with NaN OHLC when the market hasn't closed.
    These rows poison force-liquidation in Backtester.run() and cascade NaN
    through total_return, max_drawdown, and composite_score.
    """
    if df is None or getattr(df, "empty", True):
        return df
    close_col = "Close" if "Close" in df.columns else "Adj Close"
    if close_col not in df.columns:
        return df
    df = df[df[close_col].notna()].copy()
    return df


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


def download_data(tickers: list[str], period: str = "5y", cache_only: bool = False) -> dict:
    """Download historical OHLCV for tickers with cache, retry, and empty-guard.

    Per-symbol isolation: one bad ticker does not abort the batch.
    Never overwrites a non-empty cache with an empty Yahoo response
    (``cache_action=keep_stale``). Returns ``{ticker: DataFrame}`` for symbols
    that resolved to usable bars (missing keys = failed after retries).

    If ``cache_only=True``: skip network calls entirely and use cache (fresh or stale)
    if available. Missing cache files for a ticker are omitted from the result
    (no network fallback, no error raised — offline-safe structural mode for tests).
    """
    data: dict = {}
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
            data[ticker] = _drop_incomplete_bars(existing)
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

        # If cache_only mode: use stale cache if available, or skip this ticker entirely
        if cache_only:
            if existing is not None:
                data[ticker] = _drop_incomplete_bars(existing)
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
                    "cache_action": "use_stale",
                })
            else:
                # No cache available in cache_only mode — skip this ticker
                _append_fetch_log({
                    "ts": time.time(),
                    "symbol": ticker,
                    "period": period,
                    "source": "cache",
                    "attempt": 0,
                    "ok": False,
                    "rows": 0,
                    "last_bar_date": None,
                    "latency_ms": 0,
                    "error_class": "MissingCache",
                    "error_msg": "cache_only mode and no cached file found",
                    "cache_action": "skip",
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
                    data[ticker] = _drop_incomplete_bars(df)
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
            data[ticker] = _drop_incomplete_bars(existing)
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

def _host_uptime_s() -> float | None:
    """Seconds since boot from /proc/uptime. None when the file is missing."""
    try:
        with open("/proc/uptime", encoding="utf-8") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return None


def _emit_sharpe_floor(
    *,
    n_obs: int,
    n_nonzero: int,
    variance: float,
    std: float,
    reason: str,
) -> None:
    """Ops event when Sharpe is withheld. emit_event never raises."""
    from logging_utils import emit_event

    uptime_s = _host_uptime_s()
    emit_event(
        "SHARPE_FLOOR_TRIGGERED",
        job="prepare",
        severity="WARN",
        message=(
            f"Sharpe withheld ({reason}): n_obs={n_obs} n_nonzero={n_nonzero} "
            f"var={variance:.3e}"
        ),
        metrics={
            "n_obs": n_obs,
            "n_nonzero": n_nonzero,
            "variance": variance if np.isfinite(variance) else None,
            "std": std if np.isfinite(std) else None,
            "host_uptime_s": uptime_s,
            # Cheap interrupted-session hint: a recent reboot is the 2026-08-19
            # unclean-reboot class of incident, not proof of one.
            "possible_interrupted_session": bool(
                uptime_s is not None and uptime_s < 3600.0
            ),
        },
    )


def _sharpe_floor_reason(
    n_obs: int,
    n_nonzero: int,
    variance: float,
    std: float,
) -> str | None:
    """Return a floor reason, or None if annualized Sharpe may be computed."""
    if n_obs < _MIN_SHARPE_OBS:
        return "n_obs"
    if n_nonzero < _MIN_SHARPE_NONZERO:
        return "n_nonzero"
    if not np.isfinite(std) or not np.isfinite(variance):
        return "non_finite_std"
    if std == 0.0 or variance < _MIN_RETURNS_VARIANCE:
        return "variance"
    return None


def calculate_metrics(equity_curve: pd.Series) -> dict:
    """Calculate standard trading metrics from equity curve.

    Sharpe is annualized daily-return mean/std * sqrt(252). Below the
    sample-size or variance floor the ratio is withheld (``sharpe is None``,
    ``sharpe_status="insufficient_data"``) rather than returned as 0.0 or as
    the raw explosive value. 0.0 means "measured no excess return"; None
    means "not enough variation to know."
    """
    returns = equity_curve.pct_change().dropna()
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1.0

    if len(returns) < 2:
        return {"error": "Insufficient data", "sharpe": None, "sharpe_status": "insufficient_data"}

    # Max drawdown
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    max_drawdown = drawdown.min()

    # Simple profit factor and win rate (needs improvement later)
    winning_days = returns[returns > 0]
    losing_days = returns[returns < 0]
    profit_factor = winning_days.sum() / abs(losing_days.sum()) if len(losing_days) > 0 else float('inf')
    win_rate = len(winning_days) / len(returns) if len(returns) > 0 else 0.0

    n_obs = len(returns)
    n_nonzero = int((returns != 0).sum())
    std = float(returns.std())
    variance = float(returns.var())

    floor_reason = _sharpe_floor_reason(n_obs, n_nonzero, variance, std)
    sharpe: float | None
    sharpe_status: str | None = None
    if floor_reason is None:
        sharpe_raw = float(returns.mean() / std * np.sqrt(252))
        if not np.isfinite(sharpe_raw):
            floor_reason = "non_finite_sharpe"
            sharpe = None
            sharpe_status = "insufficient_data"
            _emit_sharpe_floor(
                n_obs=n_obs,
                n_nonzero=n_nonzero,
                variance=variance,
                std=std,
                reason=floor_reason,
            )
        else:
            sharpe = sharpe_raw
    else:
        sharpe = None
        sharpe_status = "insufficient_data"
        _emit_sharpe_floor(
            n_obs=n_obs,
            n_nonzero=n_nonzero,
            variance=variance,
            std=std,
            reason=floor_reason,
        )

    out: dict = {
        "total_return": float(total_return),
        "sharpe": sharpe,
        "max_drawdown": float(max_drawdown),
        "profit_factor": float(profit_factor),
        "win_rate": float(win_rate),
    }
    if sharpe_status is not None:
        out["sharpe_status"] = sharpe_status
    return out

def calculate_composite_score(metrics: dict, weights: dict = None) -> float:
    """Custom composite success metric - this is one of the levels that can evolve."""
    if weights is None:
        weights = {
            "sharpe": 0.25,
            "profit_factor": 0.20,
            "win_rate": 0.15,
            "drawdown_penalty": 0.40
        }

    raw_sharpe = metrics.get("sharpe")
    try:
        sharpe_val = float(raw_sharpe) if raw_sharpe is not None else None
    except (TypeError, ValueError):
        sharpe_val = None
    if sharpe_val is None or not np.isfinite(sharpe_val):
        sharpe_component = 0.0
    else:
        sharpe_component = min(sharpe_val, 3.0)

    score = 0.0
    score += weights.get("sharpe", 0.25) * sharpe_component  # cap at 3.0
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
