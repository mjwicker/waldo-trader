"""Dual-book manual / conviction trading (paper) — TR-MANUAL-1.

State lives under ``waldotrader_data/position_state.json`` → ``books`` key
(alongside algo peak tracking). Broker fills remain source of truth.

See ``docs/dual-book.md`` for schema and non-goals.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

_REPO = Path(__file__).resolve().parent.parent
_DEFAULT_STATE = _REPO / "waldotrader_data" / "position_state.json"
_STRATEGIES = _REPO / "config" / "strategies.json"

# v1 intent tags — extend carefully (documented in docs/dual-book.md)
INTENT_TAGS = frozenset({"discretionary", "conviction_hold", "algo_override"})
BOOK_KINDS = frozenset({"algo", "manual", "mixed"})

DEFAULT_MANUAL_BOOK_MAX_PCT = 25.0


@dataclass
class BookEntry:
    """Per-symbol manual/algo book metadata."""

    book: str = "manual"
    no_auto_exit: bool = False
    tags: list[str] = field(default_factory=list)
    manual_qty: float = 0.0
    reason_last: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "book": self.book if self.book in BOOK_KINDS else "manual",
            "no_auto_exit": bool(self.no_auto_exit),
            "tags": list(self.tags),
            "manual_qty": float(self.manual_qty),
            "reason_last": str(self.reason_last or ""),
            "updated_at": str(self.updated_at or ""),
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> "BookEntry":
        if not isinstance(data, dict):
            return cls()
        tags = data.get("tags") or []
        if not isinstance(tags, list):
            tags = []
        clean_tags = [str(t) for t in tags if str(t) in INTENT_TAGS or t]
        book = str(data.get("book") or "manual")
        if book not in BOOK_KINDS:
            book = "manual"
        try:
            mq = float(data.get("manual_qty") or 0)
        except (TypeError, ValueError):
            mq = 0.0
        return cls(
            book=book,
            no_auto_exit=bool(data.get("no_auto_exit")),
            tags=clean_tags,
            manual_qty=mq,
            reason_last=str(data.get("reason_last") or ""),
            updated_at=str(data.get("updated_at") or ""),
        )


def _now_iso() -> str:
    return datetime.now().isoformat()


def load_full_state(path: Path | None = None) -> dict[str, Any]:
    """Load position_state.json preserving peaks + books."""
    p = path or _DEFAULT_STATE
    if not p.exists():
        return {"peaks": {}, "books": {}, "updated": ""}
    try:
        with p.open() as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return {"peaks": {}, "books": {}, "updated": ""}
        peaks = data.get("peaks") or {}
        if not isinstance(peaks, dict):
            peaks = {}
        books_raw = data.get("books") or {}
        if not isinstance(books_raw, dict):
            books_raw = {}
        books = {
            str(sym): BookEntry.from_dict(entry).to_dict()
            for sym, entry in books_raw.items()
            if isinstance(entry, dict)
        }
        return {
            "peaks": {str(k): float(v) for k, v in peaks.items() if float(v) > 0},
            "books": books,
            "updated": str(data.get("updated") or ""),
        }
    except Exception:
        return {"peaks": {}, "books": {}, "updated": ""}


def load_books(path: Path | None = None) -> dict[str, dict]:
    """Return books map only."""
    return dict(load_full_state(path).get("books") or {})


def save_full_state(
    *,
    peaks: dict[str, float] | None = None,
    books: dict[str, dict] | None = None,
    path: Path | None = None,
) -> None:
    """Write position_state.json merging peaks + books.

    Omitted sections are preserved from the existing file.
    """
    p = path or _DEFAULT_STATE
    existing = load_full_state(p)
    out_peaks = existing.get("peaks") or {}
    out_books = existing.get("books") or {}
    if peaks is not None:
        out_peaks = {
            str(k): float(v) for k, v in peaks.items() if float(v) > 0
        }
    if books is not None:
        out_books = {
            str(sym): BookEntry.from_dict(entry).to_dict()
            for sym, entry in books.items()
            if isinstance(entry, dict)
        }
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "peaks": out_peaks,
        "books": out_books,
        "updated": _now_iso(),
    }
    with p.open("w") as fh:
        json.dump(payload, fh, indent=2)


def get_entry(symbol: str, path: Path | None = None) -> BookEntry:
    books = load_books(path)
    return BookEntry.from_dict(books.get(symbol.upper()))


def symbols_with_no_auto_exit(path: Path | None = None) -> set[str]:
    """Symbols that must not be force-sold by prune / strategy exits."""
    out: set[str] = set()
    for sym, raw in load_books(path).items():
        entry = BookEntry.from_dict(raw)
        if entry.no_auto_exit:
            out.add(str(sym).upper())
    return out


def filter_auto_exit_signals(
    signals: Iterable[Any],
    no_auto_exit: set[str] | None = None,
    *,
    path: Path | None = None,
) -> tuple[list[Any], list[Any]]:
    """Split sell signals into (kept, skipped_due_to_manual_hold).

    ``signals`` are TradeSignal-like objects with a ``.symbol`` attribute
    (or dicts with ``symbol`` key).
    """
    blocked = no_auto_exit if no_auto_exit is not None else symbols_with_no_auto_exit(path)
    blocked_u = {s.upper() for s in blocked}
    kept: list[Any] = []
    skipped: list[Any] = []
    for sig in signals:
        if isinstance(sig, dict):
            sym = str(sig.get("symbol") or "").upper()
        else:
            sym = str(getattr(sig, "symbol", "") or "").upper()
        if sym and sym in blocked_u:
            skipped.append(sig)
        else:
            kept.append(sig)
    return kept, skipped


def log_manual_hold_skips(skipped: Iterable[Any]) -> list[str]:
    """Print [MANUAL-HOLD] lines; return list of skipped symbols."""
    symbols: list[str] = []
    for sig in skipped:
        if isinstance(sig, dict):
            sym = str(sig.get("symbol") or "")
        else:
            sym = str(getattr(sig, "symbol", "") or "")
        if not sym:
            continue
        symbols.append(sym.upper())
        print(f"[MANUAL-HOLD] skipped auto-exit {sym.upper()}")
    return symbols


def normalize_tag(tag: str | None, *, for_hold: bool = False) -> str:
    if for_hold:
        return "conviction_hold"
    t = (tag or "discretionary").strip().lower()
    if t not in INTENT_TAGS:
        raise ValueError(
            f"Unknown tag {tag!r}. Allowed: {sorted(INTENT_TAGS)}"
        )
    return t


def set_hold(
    symbol: str,
    *,
    reason: str = "",
    path: Path | None = None,
    dry_run: bool = False,
) -> BookEntry:
    """Set conviction_hold / no_auto_exit on a symbol."""
    sym = symbol.upper().strip()
    if not sym:
        raise ValueError("symbol required")
    books = load_books(path)
    entry = BookEntry.from_dict(books.get(sym))
    tags = list(entry.tags)
    if "conviction_hold" not in tags:
        tags.append("conviction_hold")
    # If algo already had a presence, mark mixed
    if entry.book == "algo":
        entry.book = "mixed"
    elif entry.book not in BOOK_KINDS:
        entry.book = "manual"
    if entry.book == "manual" and entry.manual_qty == 0 and not books.get(sym):
        entry.book = "manual"
    entry.no_auto_exit = True
    entry.tags = tags
    entry.reason_last = reason or entry.reason_last
    entry.updated_at = _now_iso()
    if not dry_run:
        books[sym] = entry.to_dict()
        save_full_state(books=books, path=path)
        _emit_manual("MANUAL_HOLD", sym, entry, dry_run=False)
    return entry


def release(
    symbol: str,
    *,
    path: Path | None = None,
    dry_run: bool = False,
) -> BookEntry:
    """Clear no_auto_exit so algo may manage the symbol again."""
    sym = symbol.upper().strip()
    if not sym:
        raise ValueError("symbol required")
    books = load_books(path)
    entry = BookEntry.from_dict(books.get(sym))
    entry.no_auto_exit = False
    entry.tags = [t for t in entry.tags if t != "conviction_hold"]
    entry.reason_last = "released"
    entry.updated_at = _now_iso()
    if not dry_run:
        books[sym] = entry.to_dict()
        save_full_state(books=books, path=path)
        _emit_manual("MANUAL_RELEASE", sym, entry, dry_run=False)
    return entry


def record_manual_fill(
    symbol: str,
    *,
    side: str,
    qty: float,
    tag: str = "discretionary",
    reason: str = "",
    algo_tracked: bool = False,
    path: Path | None = None,
    dry_run: bool = False,
) -> BookEntry:
    """Update book metadata after a manual buy/sell (or dry-run preview)."""
    sym = symbol.upper().strip()
    side_l = side.lower().strip()
    if side_l not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    if qty <= 0 and side_l == "buy":
        raise ValueError("qty must be positive for buy")
    tag_n = normalize_tag(tag)
    books = load_books(path)
    entry = BookEntry.from_dict(books.get(sym))

    if algo_tracked or entry.book == "algo":
        entry.book = "mixed"
        if "algo_override" not in entry.tags and tag_n != "algo_override":
            # audit tag for manual action on algo-tracked name
            if "algo_override" not in entry.tags:
                entry.tags = list(entry.tags) + ["algo_override"]
    elif entry.book not in ("mixed", "manual"):
        entry.book = "manual"
    if entry.book == "algo":
        entry.book = "mixed"

    tags = list(entry.tags)
    if tag_n not in tags:
        tags.append(tag_n)
    if tag_n == "conviction_hold":
        entry.no_auto_exit = True
    entry.tags = tags

    if side_l == "buy":
        entry.manual_qty = float(entry.manual_qty) + float(qty)
    else:
        entry.manual_qty = max(0.0, float(entry.manual_qty) - float(qty))

    entry.reason_last = reason or entry.reason_last
    entry.updated_at = _now_iso()

    if not dry_run:
        books[sym] = entry.to_dict()
        # Drop empty manual-only entries with no hold and zero qty
        if (
            entry.manual_qty <= 0
            and not entry.no_auto_exit
            and entry.book == "manual"
            and not entry.tags
        ):
            books.pop(sym, None)
        save_full_state(books=books, path=path)
        _emit_manual(
            "MANUAL_BUY" if side_l == "buy" else "MANUAL_SELL",
            sym,
            entry,
            dry_run=False,
            extra={"qty": qty, "side": side_l, "tag": tag_n},
        )
    return entry


def manual_book_max_pct(config_path: Path | None = None) -> float:
    """Read risk_management.manual_book_max_pct (default 25)."""
    p = config_path or _STRATEGIES
    try:
        with p.open() as fh:
            cfg = json.load(fh)
        risk = cfg.get("risk_management") or {}
        return float(risk.get("manual_book_max_pct", DEFAULT_MANUAL_BOOK_MAX_PCT))
    except Exception:
        return DEFAULT_MANUAL_BOOK_MAX_PCT


def estimate_manual_book_value(
    books: dict[str, dict],
    positions: list[dict],
) -> float:
    """Sum market value of symbols that have a non-algo book entry."""
    pos_mv = {
        str(p.get("symbol", "")).upper(): float(p.get("market_value") or 0)
        for p in positions or []
    }
    total = 0.0
    for sym, raw in (books or {}).items():
        entry = BookEntry.from_dict(raw)
        if entry.book in ("manual", "mixed") or entry.no_auto_exit or entry.manual_qty > 0:
            total += pos_mv.get(str(sym).upper(), 0.0)
    return total


def check_manual_buy_limit(
    *,
    symbol: str,
    qty: float,
    price: float,
    portfolio_value: float,
    positions: list[dict],
    path: Path | None = None,
    max_pct: float | None = None,
) -> tuple[bool, str]:
    """Return (ok, reason). Reject if manual book would exceed max_pct of equity."""
    if portfolio_value <= 0:
        return True, "portfolio_value unknown — limit not enforced"
    cap = max_pct if max_pct is not None else manual_book_max_pct()
    books = load_books(path)
    current = estimate_manual_book_value(books, positions)
    add = float(qty) * float(price)
    # If symbol already counted in manual book, only incremental size matters
    sym = symbol.upper()
    entry = BookEntry.from_dict(books.get(sym))
    already = entry.book in ("manual", "mixed") or entry.no_auto_exit or entry.manual_qty > 0
    if already:
        projected = current + add
    else:
        projected = current + add
    limit = portfolio_value * (cap / 100.0)
    if projected > limit + 1e-6:
        return (
            False,
            f"manual book would be ${projected:,.2f} "
            f"({projected / portfolio_value * 100:.1f}% of equity) "
            f"> limit {cap:.0f}% (${limit:,.2f})",
        )
    return True, "ok"


def assert_paper_only(client: Any) -> None:
    """Raise if client is not paper-configured.

    AlpacaPaperClient always connects with paper=True; this is a belt-and-suspenders
    guard for future clients.
    """
    paper_flag = getattr(client, "paper", None)
    if paper_flag is False:
        raise RuntimeError("manual_trade rejects live credentials path — paper only")
    cfg = getattr(client, "config", None) or {}
    if isinstance(cfg, dict):
        live = cfg.get("live") or {}
        paper = cfg.get("paper") or {}
        # If someone pointed the client at live keys only, refuse.
        if live.get("api_key") and not paper.get("api_key"):
            raise RuntimeError("manual_trade rejects live credentials path — paper only")


def parse_qty(qty_str: str, held: float) -> float:
    """Parse QTY or ALL for sell commands."""
    s = str(qty_str).strip().upper()
    if s == "ALL":
        if held <= 0:
            raise ValueError("ALL specified but no held quantity")
        return float(held)
    try:
        q = float(s)
    except ValueError as exc:
        raise ValueError(f"invalid qty: {qty_str!r}") from exc
    if q <= 0:
        raise ValueError("qty must be positive")
    return q


def status_report(
    *,
    book_filter: str = "all",
    path: Path | None = None,
    positions: list[dict] | None = None,
) -> list[dict[str, Any]]:
    """Build status rows for CLI / tests."""
    bf = (book_filter or "all").lower()
    if bf not in ("all", "algo", "manual"):
        raise ValueError("book filter must be algo|manual|all")
    books = load_books(path)
    pos_by_sym = {
        str(p.get("symbol", "")).upper(): p for p in (positions or [])
    }
    rows: list[dict[str, Any]] = []

    # Include book entries
    for sym, raw in sorted(books.items()):
        entry = BookEntry.from_dict(raw)
        if bf == "manual" and entry.book == "algo":
            continue
        if bf == "algo" and entry.book == "manual":
            continue
        pos = pos_by_sym.get(sym.upper(), {})
        rows.append(
            {
                "symbol": sym.upper(),
                "book": entry.book,
                "no_auto_exit": entry.no_auto_exit,
                "tags": list(entry.tags),
                "manual_qty": entry.manual_qty,
                "broker_qty": float(pos.get("qty") or 0),
                "market_value": float(pos.get("market_value") or 0),
                "reason_last": entry.reason_last,
                "updated_at": entry.updated_at,
            }
        )

    # Algo-held positions with no book row (pure algo book)
    if bf in ("all", "algo"):
        known = {r["symbol"] for r in rows}
        for sym, pos in sorted(pos_by_sym.items()):
            if sym in known:
                continue
            rows.append(
                {
                    "symbol": sym,
                    "book": "algo",
                    "no_auto_exit": False,
                    "tags": [],
                    "manual_qty": 0.0,
                    "broker_qty": float(pos.get("qty") or 0),
                    "market_value": float(pos.get("market_value") or 0),
                    "reason_last": "",
                    "updated_at": "",
                }
            )
    return rows


def _emit_manual(
    code: str,
    symbol: str,
    entry: BookEntry,
    *,
    dry_run: bool,
    extra: dict | None = None,
) -> None:
    try:
        from logging_utils import emit_event

        metrics = {
            "book": entry.book,
            "no_auto_exit": entry.no_auto_exit,
            "tags": list(entry.tags),
            "manual_qty": entry.manual_qty,
            "dry_run": dry_run,
        }
        if extra:
            metrics.update(extra)
        emit_event(
            code,
            job="manual_trade",
            severity="INFO",
            message=f"{code} {symbol}",
            symbol=symbol,
            metrics=metrics,
        )
    except Exception:
        pass


def execute_manual_order(
    *,
    side: str,
    symbol: str,
    qty: float,
    tag: str = "discretionary",
    reason: str = "",
    dry_run: bool = False,
    client: Any = None,
    path: Path | None = None,
    algo_symbols: set[str] | None = None,
    price_hint: float = 0.0,
    force_limit_skip: bool = False,
) -> dict[str, Any]:
    """Place (or dry-run) a paper manual order and update book state.

    Returns a result dict with keys: ok, dry_run, order, entry, error.
    """
    sym = symbol.upper().strip()
    side_l = side.lower().strip()
    result: dict[str, Any] = {
        "ok": False,
        "dry_run": dry_run,
        "order": None,
        "entry": None,
        "error": None,
        "symbol": sym,
        "side": side_l,
        "qty": qty,
    }
    try:
        tag_n = normalize_tag(tag)
    except ValueError as exc:
        result["error"] = str(exc)
        return result

    if qty <= 0:
        result["error"] = "qty must be positive"
        return result

    algo_tracked = False
    if algo_symbols is not None:
        algo_tracked = sym in {s.upper() for s in algo_symbols}

    if dry_run:
        entry = record_manual_fill(
            sym,
            side=side_l,
            qty=qty,
            tag=tag_n,
            reason=reason,
            algo_tracked=algo_tracked,
            path=path,
            dry_run=True,
        )
        result["ok"] = True
        result["entry"] = entry.to_dict()
        result["order"] = {
            "symbol": sym,
            "side": side_l,
            "qty": qty,
            "status": "dry_run",
        }
        return result

    if client is None:
        result["error"] = "client required when not dry-run"
        return result

    try:
        assert_paper_only(client)
    except RuntimeError as exc:
        result["error"] = str(exc)
        return result

    # Risk cap on buys
    if side_l == "buy" and not force_limit_skip:
        account = client.get_account() if hasattr(client, "get_account") else {}
        if isinstance(account, dict) and "error" not in account:
            pv = float(account.get("portfolio_value") or 0)
            positions = []
            if hasattr(client, "get_positions"):
                positions = client.get_positions() or []
            price = price_hint
            if price <= 0:
                # best-effort from existing position avg or skip strict price
                for p in positions:
                    if str(p.get("symbol", "")).upper() == sym:
                        q = float(p.get("qty") or 0)
                        mv = float(p.get("market_value") or 0)
                        if q > 0:
                            price = mv / q
                        break
            if price > 0 and pv > 0:
                ok_lim, reason_lim = check_manual_buy_limit(
                    symbol=sym,
                    qty=qty,
                    price=price,
                    portfolio_value=pv,
                    positions=positions,
                    path=path,
                )
                if not ok_lim:
                    result["error"] = reason_lim
                    return result

    order = client.submit_order(sym, qty, side_l)
    if isinstance(order, dict) and order.get("error"):
        result["error"] = order["error"]
        result["order"] = order
        return result

    entry = record_manual_fill(
        sym,
        side=side_l,
        qty=qty,
        tag=tag_n,
        reason=reason,
        algo_tracked=algo_tracked,
        path=path,
        dry_run=False,
    )
    result["ok"] = True
    result["order"] = order
    result["entry"] = entry.to_dict()

    try:
        from trading.live_record import record_live_order

        record_live_order(
            side=side_l,
            symbol=sym,
            qty=qty,
            price=float(price_hint or 0),
            reason=reason or f"manual {tag_n}",
            strategy="manual",
            order_id=str((order or {}).get("order_id", "")),
            job="manual_trade",
            dry_run=False,
        )
    except Exception:
        pass

    return result
