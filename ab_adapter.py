"""A/B adapter for WaldoTrader (T-TRADER-AB-HARNESS-1).

Implements the contract in Wiki/scripts/ab/README.md (T-AB-CORE-1) so the shared
launcher (Wiki/scripts/ab/ab_run.py) can compare MeanReversion arms on the 5-year
price cache with the last year held out. The adapter REPORTS ONLY: it never
writes champion files and never changes the champion.

Arms. Six arms = scale-in mode x stop mode:

    scale_in_mode  fixed | percentile        (T-TRADER-SCALEIN-LADDER-1, v0.5.45)
    stop           entry | trough/recent | trough/lowest   (T-TRADER-STOP-ANCHOR-1, v0.5.46)

`fixed_entry` (the shipped behavior) is the baseline every other arm is compared
against, so the paired difference against it is the primary result. The
max_position_slots cap is set explicitly, and to the same value, on EVERY arm
(Michael, 2026-10-14), so the paired difference isolates the scale-in / stop
mechanism rather than raw exposure. The value equals the strategy's own default
(2.0); it is pinned here so a later default change cannot silently skew the arms.

Split. Years 1 to 4 choose R (trough_recovery_pct), H (trough_recovery_bars) and
x (trough_stop_buffer_pct) from the fixed GRID below; entry-stop arms have nothing
to choose. Year 5 (the 365 days ending at the latest cached bar) is held out and
scored once, with the chosen values. Selection runs on `train_series(...)`, which
physically drops every bar at or after the held-out boundary, so selection code
cannot read the held-out year even by accident. Scoring then replays the full
series (the strategy needs earlier bars as indicator history) and measures only
the held-out slice of the equity curve.

Selection objective. Each grid point is scored by the mean per-symbol total return
over years 1 to 4, the same quantity as the pre-registered primary metric, so the
thing optimized is the thing reported. Ties go to the earliest grid point.

Config path. Arm configs are plain dicts handed straight to MeanReversionStrategy
(via experiment_runner._strategy_from_variant, whose base_config.update(changes)
forwards every key) and run through backtest.Backtester. This is NOT the
research_loop variant factory, which forwards only whitelisted keys
(_RECOGNIZED_KEYS) and would drop the new flags.

Import rule. The launcher imports this module in its own process, where the repo
is not on sys.path, so project modules (backtest, experiment_runner) are imported
lazily inside functions. Module scope is stdlib only.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import statistics
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterator

logger = logging.getLogger("waldotrader.ab_adapter")

_REPO = Path(__file__).resolve().parent

SPLIT_NAME = "5y-cache-last-year-holdout"

# Metrics are pre-registered here and the FIRST entry is the primary metric the
# launcher compares (locked by the launcher; it has no override). Units: total
# return and max drawdown in percent (the Backtester's own convention), Sharpe
# annualized with 252 bars, trades = sell fills in the window (partials
# included), stop_exits = sell fills whose exit_kind is "stop".
SPEC: dict[str, Any] = {
    "project": "waldotrader",
    "metrics": ["total_return", "sharpe", "max_drawdown", "trades", "stop_exits"],
    "unit": "one symbol's backtest over the held-out year (year 5)",
    "split": SPLIT_NAME,
}

# Pinned equal on every arm; see module docstring.
MAX_POSITION_SLOTS = 2.0
# Each symbol is backtested alone with this starting capital, so units are
# independent and can be paired by symbol.
INITIAL_CAPITAL = 10_000.0
HOLDOUT_DAYS = 365
# A "5-year cache" symbol must reach back at least this many days before the
# latest cached bar (5 x 365 minus a month of slack for listing-date drift).
MIN_HISTORY_DAYS = 1795
TRADING_DAYS_PER_YEAR = 252
SHARPE_CAP = 50.0  # same clamp as Backtester._calculate_metrics

# Grid for the trough-stop parameters, fixed before any result exists. The
# Cycle 91 placeholders (R=20, H=5, x=3) are members, not defaults.
GRID: dict[str, tuple[float, ...]] = {
    "recovery_pct": (10.0, 20.0, 30.0),      # R: percent rise off the trough
    "recovery_bars": (3, 5, 10),             # H: bars the recovery must hold
    "stop_buffer_pct": (3.0, 5.0),           # x: percent below the anchor
}

ARMS: dict[str, dict[str, str]] = {
    "fixed_entry": {"scale_in_mode": "fixed", "stop_mode": "entry"},
    "percentile_entry": {"scale_in_mode": "percentile", "stop_mode": "entry"},
    "fixed_trough_recent": {
        "scale_in_mode": "fixed", "stop_mode": "trough", "trough_anchor": "recent",
    },
    "percentile_trough_recent": {
        "scale_in_mode": "percentile", "stop_mode": "trough", "trough_anchor": "recent",
    },
    "fixed_trough_lowest": {
        "scale_in_mode": "fixed", "stop_mode": "trough", "trough_anchor": "lowest",
    },
    "percentile_trough_lowest": {
        "scale_in_mode": "percentile", "stop_mode": "trough", "trough_anchor": "lowest",
    },
}
BASELINE_ARM = "fixed_entry"

_ARM_KEYS = {"name", "arm", "scale_in_mode", "stop_mode", "trough_anchor"}


# --------------------------------------------------------------------------
# Arm config builder
# --------------------------------------------------------------------------

def resolve_arm(arm: dict[str, Any]) -> dict[str, str]:
    """Return {scale_in_mode, stop_mode, trough_anchor?} for an arm spec.

    `arm` is the launcher's arm JSON: either {"arm": "<ARMS key>"} or the explicit
    flags. An explicit flag overrides the named arm's value.
    """
    unknown = set(arm) - _ARM_KEYS
    if unknown:
        raise ValueError(f"unknown arm spec keys: {sorted(unknown)}")
    resolved: dict[str, str] = {}
    if "arm" in arm:
        if arm["arm"] not in ARMS:
            raise ValueError(f"unknown arm {arm['arm']!r}; choose from {sorted(ARMS)}")
        resolved.update(ARMS[arm["arm"]])
    for key in ("scale_in_mode", "stop_mode", "trough_anchor"):
        if key in arm:
            resolved[key] = arm[key]
    resolved.setdefault("scale_in_mode", "fixed")
    resolved.setdefault("stop_mode", "entry")
    if resolved["stop_mode"] == "trough":
        resolved.setdefault("trough_anchor", "recent")
    else:
        resolved.pop("trough_anchor", None)
    # Value validation is left to MeanReversionStrategy, which raises ValueError
    # on a bad scale_in_mode / stop_mode / trough_anchor.
    return resolved


def build_arm_config(
    arm: dict[str, Any],
    recovery_pct: float | None = None,
    recovery_bars: float | None = None,
    stop_buffer_pct: float | None = None,
) -> dict[str, Any]:
    """Build the MeanReversion `changes` dict for one arm.

    Entry-stop arms take no R/H/x. Trough arms require all three (selected from
    GRID by `select_params`).
    """
    resolved = resolve_arm(arm)
    config: dict[str, Any] = {
        "scale_in_mode": resolved["scale_in_mode"],
        "max_position_slots": MAX_POSITION_SLOTS,
        "stop_mode": resolved["stop_mode"],
    }
    if resolved["stop_mode"] == "trough":
        if recovery_pct is None or recovery_bars is None or stop_buffer_pct is None:
            raise ValueError("a trough-stop arm needs recovery_pct, recovery_bars and stop_buffer_pct")
        config["trough_anchor"] = resolved["trough_anchor"]
        config["trough_recovery_pct"] = float(recovery_pct)
        config["trough_recovery_bars"] = int(recovery_bars)
        config["trough_stop_buffer_pct"] = float(stop_buffer_pct)
    elif any(v is not None for v in (recovery_pct, recovery_bars, stop_buffer_pct)):
        raise ValueError("an entry-stop arm takes no recovery_pct / recovery_bars / stop_buffer_pct")
    return config


def grid_points() -> list[dict[str, float]]:
    """Every (R, H, x) combination in GRID, in a fixed order."""
    return [
        {"recovery_pct": r, "recovery_bars": h, "stop_buffer_pct": x}
        for r in GRID["recovery_pct"]
        for h in GRID["recovery_bars"]
        for x in GRID["stop_buffer_pct"]
    ]


# --------------------------------------------------------------------------
# Data: screened universe + 5-year cache (no network)
# --------------------------------------------------------------------------

def load_universe(repo_dir: Path | None = None) -> list[str]:
    """Symbols from waldotrader_data/stable_candidates.json. No fallback list."""
    path = (repo_dir or _REPO) / "waldotrader_data" / "stable_candidates.json"
    with open(path) as handle:
        payload = json.load(handle)
    symbols = [str(row["symbol"]) for row in payload.get("stocks", []) if row.get("symbol")]
    if not symbols:
        raise ValueError(f"{path} lists no symbols; refusing to fall back to a default list")
    return symbols


def _read_close_series(path: Path) -> tuple[list[str], list[float]]:
    """Read (dates, closes) from a cache CSV; Close only, matching the backtester feed."""
    dates: list[str] = []
    closes: list[float] = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            close = float(row["Close"])
            if math.isnan(close):
                continue
            dates.append(row["Date"][:10])
            closes.append(close)
    return dates, closes


def load_data(split: str, repo_dir: Path | None = None) -> dict[str, Any]:
    """Launcher hook: the screened universe's 5-year closes, JSON-serializable.

    A symbol without a usable 5-year cache is skipped and listed under "skipped"
    with the reason; `run_arm` and `summarize` carry that list into the report.
    """
    if split != SPLIT_NAME:
        raise ValueError(f"unknown split {split!r}; this adapter only supports {SPLIT_NAME!r}")
    root = repo_dir or _REPO
    universe = load_universe(root)
    series: dict[str, dict[str, list[Any]]] = {}
    skipped: list[dict[str, str]] = []
    for symbol in universe:
        path = root / "data" / f"{symbol}_5y.csv"
        if not path.exists():
            skipped.append({"symbol": symbol, "reason": "no 5-year cache"})
            continue
        try:
            dates, closes = _read_close_series(path)
        except (OSError, ValueError, KeyError) as exc:
            logger.warning("skipping %s: unreadable 5-year cache (%s)", symbol, exc, exc_info=True)
            skipped.append({"symbol": symbol, "reason": f"unreadable 5-year cache: {exc}"})
            continue
        if not dates:
            skipped.append({"symbol": symbol, "reason": "5-year cache is empty"})
            continue
        series[symbol] = {"dates": dates, "close": closes}
    if not series:
        raise ValueError("no screened symbol has a 5-year cache; nothing to compare")

    last_date = max(s["dates"][-1] for s in series.values())
    # A symbol must reach back about five years from the latest bar.
    oldest_ok = _to_dt(last_date) - timedelta(days=MIN_HISTORY_DAYS)
    for symbol in sorted(series):
        if _to_dt(series[symbol]["dates"][0]) > oldest_ok:
            skipped.append({"symbol": symbol, "reason": "5-year cache is shorter than 5 years"})
            del series[symbol]
    if not series:
        raise ValueError("no screened symbol has a full 5-year cache; nothing to compare")

    holdout_start = (_to_dt(last_date) - timedelta(days=HOLDOUT_DAYS)).strftime("%Y-%m-%d")
    return {
        "split": split,
        "holdout_start": holdout_start,
        "universe": universe,
        "skipped": sorted(skipped, key=lambda row: row["symbol"]),
        "series": {sym: series[sym] for sym in sorted(series)},
    }


def _to_dt(date_text: str) -> datetime:
    return datetime.strptime(date_text[:10], "%Y-%m-%d")


def train_series(
    series: dict[str, dict[str, list[Any]]], holdout_start: str
) -> dict[str, dict[str, list[Any]]]:
    """Years 1 to 4: every bar strictly before `holdout_start`, nothing later.

    This is the only view of the data that selection receives.
    """
    train: dict[str, dict[str, list[Any]]] = {}
    for symbol, rows in series.items():
        cut = sum(1 for d in rows["dates"] if d < holdout_start)
        train[symbol] = {"dates": rows["dates"][:cut], "close": rows["close"][:cut]}
    return train


# --------------------------------------------------------------------------
# Backtest + scoring
# --------------------------------------------------------------------------

def _run_backtest(config: dict[str, Any], dates: list[str], closes: list[float]) -> dict[str, Any]:
    """Run one single-symbol backtest and return the Backtester's result dict.

    Config path: `config` goes to MeanReversionStrategy through
    experiment_runner._strategy_from_variant (base config + update(changes)),
    then into backtest.Backtester(dry_run=True).
    """
    from backtest import Backtester
    from experiment_runner import _strategy_from_variant

    strategy = _strategy_from_variant({"strategy": "mean_reversion", "changes": dict(config)})
    backtester = Backtester(strategy=strategy, dry_run=True, initial_capital=INITIAL_CAPITAL)
    historical = {
        "SYM": {
            "prices": list(closes),
            "volumes": [],
            "timestamps": [_to_dt(d) for d in dates],
        }
    }
    return backtester.run(historical)


def window_metrics(result: dict[str, Any], start: str | None = None) -> dict[str, float]:
    """Score the part of a backtest result at or after `start` (all of it if None).

    result["equity_curve"] has one more point than result["timestamps"]: point k
    is the equity before bar k, point k+1 the equity after it. A window starting
    at bar k therefore uses equity_curve[k:].
    """
    stamps = [datetime.fromisoformat(t) for t in result.get("timestamps", [])]
    equity = [float(v) for v in result.get("equity_curve", [])]
    first = 0
    if start is not None:
        cutoff = _to_dt(start)
        first = next((i for i, t in enumerate(stamps) if t >= cutoff), len(stamps))
        window_start = cutoff
    else:
        window_start = datetime.min
    window = equity[first:]
    trades = [
        t for t in result.get("trades", [])
        if t["action"] == "sell" and datetime.fromisoformat(t["timestamp"]) >= window_start
    ]
    metrics = {
        "total_return": 0.0,
        "sharpe": 0.0,
        "max_drawdown": 0.0,
        "trades": len(trades),
        "stop_exits": sum(1 for t in trades if t.get("exit_kind") == "stop"),
    }
    if len(window) < 2 or window[0] <= 0:
        return metrics
    metrics["total_return"] = (window[-1] / window[0] - 1.0) * 100.0
    returns = [b / a - 1.0 for a, b in zip(window, window[1:]) if a > 0]
    if len(returns) > 1:
        spread = statistics.pstdev(returns)
        if spread > 0:
            metrics["sharpe"] = min(
                statistics.fmean(returns) / spread * math.sqrt(TRADING_DAYS_PER_YEAR), SHARPE_CAP
            )
    peak = window[0]
    worst = 0.0
    for value in window:
        peak = max(peak, value)
        worst = max(worst, (peak - value) / peak)
    metrics["max_drawdown"] = worst * 100.0
    return metrics


def select_params(arm: dict[str, Any], train: dict[str, dict[str, list[Any]]]) -> tuple[dict[str, float], float]:
    """Pick (R, H, x) for a trough arm on years 1 to 4 only.

    `train` must come from `train_series`. Returns (params, mean train total
    return). Ties go to the earliest grid point.
    """
    best: dict[str, float] | None = None
    best_score = -math.inf
    for point in grid_points():
        config = build_arm_config(arm, **point)
        returns = [
            window_metrics(_run_backtest(config, rows["dates"], rows["close"]))["total_return"]
            for rows in train.values()
        ]
        score = statistics.fmean(returns) if returns else 0.0
        if score > best_score:
            best, best_score = point, score
    if best is None:
        raise ValueError("empty parameter grid")
    return best, best_score


# --------------------------------------------------------------------------
# Launcher contract
# --------------------------------------------------------------------------

def run_arm(arm: dict[str, Any], seed: int, data: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield one record per symbol: its held-out-year metrics under this arm.

    `seed` is unused: selection and scoring are deterministic.
    """
    resolved = resolve_arm(arm)
    series = data["series"]
    holdout_start = data["holdout_start"]
    skipped = [row["symbol"] for row in data.get("skipped", [])]
    if not series:
        raise ValueError("data has no symbols with a 5-year cache")

    selected: dict[str, float] | None = None
    train_score: float | None = None
    if resolved["stop_mode"] == "trough":
        selected, train_score = select_params(arm, train_series(series, holdout_start))
        config = build_arm_config(arm, **selected)
    else:
        config = build_arm_config(arm)
    logger.info("arm %s selected=%s train_mean_total_return=%s", arm.get("name", arm.get("arm")), selected, train_score)

    for symbol in sorted(series):
        rows = series[symbol]
        result = _run_backtest(config, rows["dates"], rows["close"])
        record: dict[str, Any] = {"unit": symbol}
        record.update(window_metrics(result, start=holdout_start))
        record["arm"] = str(arm.get("name", arm.get("arm", "")))
        record["config"] = config
        record["selected"] = selected
        record["train_mean_total_return"] = train_score
        record["holdout_start"] = holdout_start
        record["skipped_symbols"] = skipped
        yield record


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one arm's records: mean of per-symbol return, Sharpe and drawdown;
    totals for trade and stop-exit counts. Extras (not pre-registered) report the
    symbols scored, the symbols skipped for lack of a 5-year cache, and the
    selected R/H/x.
    """
    scored = [r for r in records if "total_return" in r]
    if not scored:
        return {"symbols_scored": 0}
    out: dict[str, Any] = {
        "total_return": statistics.fmean(r["total_return"] for r in scored),
        "sharpe": statistics.fmean(r["sharpe"] for r in scored),
        "max_drawdown": statistics.fmean(r["max_drawdown"] for r in scored),
        "trades": sum(r["trades"] for r in scored),
        "stop_exits": sum(r["stop_exits"] for r in scored),
        "symbols_scored": len(scored),
    }
    skipped = scored[0].get("skipped_symbols") or []
    out["symbols_skipped"] = len(skipped)
    out["skipped_symbols"] = ",".join(skipped) if skipped else "none"
    selected = scored[0].get("selected")
    out["selected_rhx"] = (
        f"R={selected['recovery_pct']:g} H={selected['recovery_bars']:g} x={selected['stop_buffer_pct']:g}"
        if selected else "n/a"
    )
    return out
