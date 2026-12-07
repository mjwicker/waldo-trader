"""Per-family champion ids: ``{family}.{x}.{y}`` (TR-CHAMP-GEN-1 / TR-CHAMP-ID-1).

``x`` (champion_generation) is the *formula* contract: sizer, scoring meaning,
signal grammar. Bump it when the same knobs are no longer a comparable score.
The keep/reset sensor only looks at x.

``y`` (champion_serial) is the save index inside that formula: each intra
promotion of evolved knobs. Product semver (v0.5.x) is neither of these.

Unstamped files (no champion_generation) count as x=1, y=0.

Unstamped champion files (no ``champion_generation`` field) are treated as
generation 1, the first contract. Meta is generation 2 as of split-cash
(TR-META-SPLIT-CASH-1): old intra scores must not block a keep.

Agents firing a one-off rescore can still force the same ignore via
``--reset-intra`` / ``WALDO_TRADER_RESET_INTRA=1``, and can pin live writes
with ``--promote-only meta`` / ``WALDO_TRADER_PROMOTE_ONLY=meta``.
"""

from __future__ import annotations

import os
from typing import Any, Optional

# Bump a family when its stored composite_score stops meaning the same thing.
# Keys are the internal strategy slugs. IDs use FAMILY_LABEL (Momentum.1.4).
FAMILY_GENERATION: dict[str, int] = {
    "momentum": 1,
    "mean_reversion": 1,
    "meta": 2,
}

# Universal on-disk / log name. Internal code still uses snake_case slugs.
FAMILY_LABEL: dict[str, str] = {
    "momentum": "Momentum",
    "mean_reversion": "MeanReversion",
    "meta": "Meta",
}

_LABEL_TO_SLUG: dict[str, str] = {v.lower(): k for k, v in FAMILY_LABEL.items()}
_LABEL_TO_SLUG.update({k: k for k in FAMILY_GENERATION})
_LABEL_TO_SLUG["meanreversion"] = "mean_reversion"
_LABEL_TO_SLUG["mr"] = "mean_reversion"

_UNSTAMPED_GENERATION = 1

_TRUTHY = frozenset({"1", "true", "yes", "on"})


def canonical_family(strategy: str | None) -> str:
    """Snake slug used in code and ``strategy`` JSON fields."""
    raw = str(strategy or "").strip()
    if not raw:
        return "unknown"
    key = raw.lower().replace("-", "_")
    if key in FAMILY_GENERATION:
        return key
    compact = key.replace("_", "")
    return _LABEL_TO_SLUG.get(key) or _LABEL_TO_SLUG.get(compact) or key


def family_label(strategy: str | None) -> str:
    """PascalCase token used in champion ids: Momentum, MeanReversion, Meta."""
    slug = canonical_family(strategy)
    return FAMILY_LABEL.get(slug, slug[:1].upper() + slug[1:] if slug else "Unknown")


def code_generation(strategy: str | None) -> int:
    return int(FAMILY_GENERATION.get(canonical_family(strategy), 1))


def stored_generation(champion: Optional[dict[str, Any]]) -> int:
    if not isinstance(champion, dict):
        return _UNSTAMPED_GENERATION
    raw = champion.get("champion_generation")
    if raw is None:
        return _UNSTAMPED_GENERATION
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _UNSTAMPED_GENERATION


def generations_match(champion: Optional[dict[str, Any]], strategy: str | None) -> bool:
    return stored_generation(champion) == code_generation(strategy)


def env_reset_intra() -> bool:
    return os.environ.get("WALDO_TRADER_RESET_INTRA", "").strip().lower() in _TRUTHY


def env_promote_only() -> Optional[str]:
    raw = os.environ.get("WALDO_TRADER_PROMOTE_ONLY", "").strip()
    if not raw:
        return None
    return canonical_family(raw)


def champion_id(family: str | None, generation: int, serial: int) -> str:
    """``Meta.2.17`` / ``Momentum.1.4`` / ``MeanReversion.1.2``."""
    return f"{family_label(family)}.{int(generation)}.{int(serial)}"


def format_champion_ref(champion: Optional[dict[str, Any]], strategy: str | None = None) -> str:
    """Best label for logs: stored champion_id, else family.x.y from fields, else family."""
    if isinstance(champion, dict):
        stored = champion.get("champion_id")
        if stored:
            return str(stored)
        fam = strategy or champion.get("strategy")
        return champion_id(fam, stored_generation(champion), stored_serial(champion))
    if strategy:
        return family_label(strategy)
    return "unknown"


def stored_serial(champion: Optional[dict[str, Any]]) -> int:
    """y of a saved champion. Unstamped files are 0 (pre-serial era)."""
    if not isinstance(champion, dict):
        return 0
    raw = champion.get("champion_serial")
    if raw is None:
        return 0
    try:
        return int(raw)
    except (TypeError, ValueError):
        return 0


def next_serial(previous: Optional[dict[str, Any]], family: str | None) -> int:
    """Next y under the *current* formula. Restarts at 1 when x changes."""
    if previous and generations_match(previous, family):
        return stored_serial(previous) + 1
    return 1


def assign_stamp(
    previous: Optional[dict[str, Any]], family: str | None
) -> tuple[int, int, str]:
    """Return (x, y, champion_id) for a new intra save."""
    x = code_generation(family)
    y = next_serial(previous, family)
    return x, y, champion_id(family, x, y)


def archive_filename(champion: dict[str, Any]) -> str:
    fam = champion.get("strategy") or "unknown"
    x = stored_generation(champion)
    y = stored_serial(champion)
    return f"{family_label(fam)}.{x}.{y}.json"
