"""Parse Form-4 style records from dicts / JSON fixtures.

No live SEC EDGAR network I/O in Phase 1. Callers pass fixtures or
pre-fetched dicts. A future feed adapter can emit the same shape.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Union

from .models import Form4Filing


def _as_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "y", "t"):
        return True
    if s in ("0", "false", "no", "n", "f", ""):
        return False
    return default


def parse_filing(raw: Mapping[str, Any]) -> Form4Filing:
    """Normalize one filing dict into Form4Filing.

    Accepts both our fixture keys and a few common EDGAR-export aliases.
    """
    symbol = (
        raw.get("symbol")
        or raw.get("ticker")
        or raw.get("issuerTradingSymbol")
        or ""
    )
    symbol = str(symbol).strip().upper()
    if not symbol:
        raise ValueError("Form-4 filing missing symbol/ticker")

    code = raw.get("transaction_code") or raw.get("transactionCode") or raw.get("code") or ""
    code = str(code).strip()

    shares = _as_float(
        raw.get("shares", raw.get("transactionShares", raw.get("sharesTraded")))
    )
    price = _as_float(
        raw.get("price_per_share", raw.get("transactionPricePerShare", raw.get("price")))
    )

    owner = (
        raw.get("owner_name")
        or raw.get("reportingOwnerName")
        or raw.get("owner")
        or "unknown"
    )
    relationship = (
        raw.get("owner_relationship")
        or raw.get("reportingOwnerRelationship")
        or raw.get("relationship")
        or "other"
    )
    relationship = str(relationship).strip().lower().replace(" ", "_").replace("-", "_")

    # Normalize common relationship aliases
    if relationship in ("ceo", "cfo", "coo", "officer", "officer_director"):
        if relationship != "officer":
            # keep officer; officer_director still counts as officer for role scout
            pass
        if relationship in ("ceo", "cfo", "coo"):
            relationship = "officer"
    if relationship in ("10_percent", "10%", "ten_percent", "10_percent_owner"):
        relationship = "ten_percent_owner"

    tx_date = str(
        raw.get("transaction_date")
        or raw.get("transactionDate")
        or raw.get("date")
        or ""
    )[:10]
    filing_date = str(raw.get("filing_date") or raw.get("filingDate") or tx_date or "")[:10]

    is_plan = _as_bool(
        raw.get("is_10b5_1", raw.get("is10b51", raw.get("rule10b5_1", raw.get("planned"))))
    )

    known = {
        "symbol", "ticker", "issuerTradingSymbol",
        "transaction_code", "transactionCode", "code",
        "shares", "transactionShares", "sharesTraded",
        "price_per_share", "transactionPricePerShare", "price",
        "owner_name", "reportingOwnerName", "owner",
        "owner_relationship", "reportingOwnerRelationship", "relationship",
        "transaction_date", "transactionDate", "date",
        "filing_date", "filingDate",
        "is_10b5_1", "is10b51", "rule10b5_1", "planned",
        "accession", "accessionNumber",
    }
    extra = {k: v for k, v in raw.items() if k not in known}

    return Form4Filing(
        symbol=symbol,
        transaction_date=tx_date,
        transaction_code=code,
        shares=shares,
        price_per_share=price,
        owner_name=str(owner),
        owner_relationship=relationship,
        is_10b5_1=is_plan,
        accession=str(raw.get("accession") or raw.get("accessionNumber") or ""),
        filing_date=filing_date,
        extra=extra,
    )


def parse_filings(raw_list: Sequence[Mapping[str, Any]]) -> List[Form4Filing]:
    """Parse a list of filing dicts; skip empty list items."""
    out: List[Form4Filing] = []
    for item in raw_list:
        if not item:
            continue
        out.append(parse_filing(item))
    return out


def load_filings_from_path(path: Union[str, Path]) -> List[Form4Filing]:
    """Load filings from a JSON file (list or {\"filings\": [...]})."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return parse_filings(data)
    if isinstance(data, dict):
        filings = data.get("filings") or data.get("transactions") or data.get("data")
        if isinstance(filings, list):
            return parse_filings(filings)
    raise ValueError(f"Unrecognized Form-4 fixture shape in {p}")
