"""Fetch discipline/sub-discipline taxonomy through the Org Metadata API."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List

_logger = logging.getLogger(__name__)
_cache: dict[str, "OrgTaxonomyContext"] = {}  # keyed by normalized org_db
_EMPTY_LABELS = {"", "none", "none assigned", "nan", "null", "tbd", "unknown"}


@dataclass(frozen=True)
class OrgDisciplinePair:
    discipline: str
    sub_discipline: str
    is_special: bool = False


@dataclass(frozen=True)
class OrgTaxonomyContext:
    org_db: str
    valid_disciplines: FrozenSet[str]                 # {"Electrical", "Mechanical", ...}
    valid_sub_disciplines: Dict[str, FrozenSet[str]]  # {"electrical": {"lighting", ...}}
    raw_pairs: List[OrgDisciplinePair]


def _usable_label(value: str) -> bool:
    return str(value or "").strip().lower() not in _EMPTY_LABELS


def get_org_taxonomy(org_db: str) -> OrgTaxonomyContext:
    """
    Return OrgTaxonomyContext for the given org_db.
    Raises on API/validation errors (callers should catch and fall back).
    Results are cached in-process for the lifetime of the run.
    """
    org_key = _cache_key(org_db)
    if not org_key:
        return _empty_context(org_db)
    if org_key in _cache:
        _logger.info("Org taxonomy cache hit | org_db=%r", org_db)
        return _cache[org_key]
    ctx = _fetch_from_api(str(org_db or "").strip())
    _cache[org_key] = ctx
    return ctx


def is_org_taxonomy_cached(org_db: str) -> bool:
    """Return True when taxonomy for this organization is already in memory."""
    org_key = _cache_key(org_db)
    return bool(org_key and org_key in _cache)


def org_taxonomy_cache_size() -> int:
    return len(_cache)


def _cache_key(org_db: str) -> str:
    return str(org_db or "").strip().casefold()


def summarize_org_taxonomy(ctx: OrgTaxonomyContext | None) -> dict[str, Any]:
    """Return a stable, log-friendly summary of an org taxonomy context."""
    if ctx is None:
        return {
            "org_db": "",
            "pair_count": 0,
            "discipline_count": 0,
            "sub_discipline_count": 0,
            "disciplines": [],
            "sub_disciplines": [],
            "sub_disciplines_by_discipline": {},
        }

    sub_by_disc: dict[str, list[str]] = {}
    all_subs: set[str] = set()
    for pair in ctx.raw_pairs:
        discipline = (getattr(pair, "discipline", "") or "").strip()
        sub_discipline = (getattr(pair, "sub_discipline", "") or "").strip()
        if not _usable_label(discipline):
            continue
        if discipline not in sub_by_disc:
            sub_by_disc[discipline] = []
        if _usable_label(sub_discipline):
            sub_by_disc[discipline].append(sub_discipline)
            all_subs.add(sub_discipline)

    sub_by_disc = {
        discipline: sorted(set(subs), key=str.casefold)
        for discipline, subs in sorted(sub_by_disc.items(), key=lambda item: item[0].casefold())
    }

    return {
        "org_db": ctx.org_db,
        "pair_count": len(ctx.raw_pairs),
        "discipline_count": len(ctx.valid_disciplines),
        "sub_discipline_count": len(all_subs),
        "disciplines": sorted(ctx.valid_disciplines, key=str.casefold),
        "sub_disciplines": sorted(all_subs, key=str.casefold),
        "sub_disciplines_by_discipline": sub_by_disc,
    }


def pairs_from_disciplines_column(values, min_count: int = 2) -> List[tuple]:
    """
    Extract (discipline, sub_discipline) pairs from an org-export column.

    Each value looks like ``"Architectural;Schedules;Sections"`` — the first
    token is the discipline, the rest are its sub-disciplines. A sub name must
    appear at least ``min_count`` times across the column to be returned
    (guards against one-off typos in hand-tagged data).
    """
    counts: dict[tuple, int] = {}
    canonical: dict[tuple, tuple] = {}
    for value in values or []:
        parts = [p.strip() for p in str(value or "").split(";") if p.strip()]
        if len(parts) < 2:
            continue
        discipline = parts[0]
        for sub in parts[1:]:
            key = (discipline.lower(), sub.lower())
            counts[key] = counts.get(key, 0) + 1
            canonical.setdefault(key, (discipline, sub))
    return [canonical[key] for key, n in counts.items() if n >= min_count]


def augment_org_taxonomy(
    ctx: OrgTaxonomyContext,
    extra_pairs: List[tuple],
) -> OrgTaxonomyContext:
    """
    Return a new context with extra (discipline, sub_discipline) pairs merged in.

    Used to teach the engine sub-discipline names an org demonstrably uses but
    that are missing from its API taxonomy (e.g. legacy names present in the
    batch's own existing ``Disciplines`` column). Only pairs whose discipline
    is already valid for the org are accepted; unknown disciplines are ignored
    so the augmentation can never widen the discipline set.
    """
    added: list[OrgDisciplinePair] = []
    existing = {
        (p.discipline.lower(), p.sub_discipline.lower()) for p in ctx.raw_pairs
    }
    valid_lower = {d.lower() for d in ctx.valid_disciplines}
    for discipline, sub_discipline in extra_pairs or []:
        discipline = str(discipline or "").strip()
        sub_discipline = str(sub_discipline or "").strip()
        if not _usable_label(discipline) or not _usable_label(sub_discipline):
            continue
        if discipline.lower() not in valid_lower:
            continue
        key = (discipline.lower(), sub_discipline.lower())
        if key in existing:
            continue
        existing.add(key)
        added.append(
            OrgDisciplinePair(discipline=discipline, sub_discipline=sub_discipline)
        )
    if not added:
        return ctx

    pairs = list(ctx.raw_pairs) + added
    valid_sub_sets: dict[str, set[str]] = {
        key: set(values) for key, values in ctx.valid_sub_disciplines.items()
    }
    for pair in added:
        valid_sub_sets.setdefault(pair.discipline.lower(), set()).add(
            pair.sub_discipline.lower()
        )
    _logger.info(
        "Org taxonomy augmented | org_db=%r added_pairs=%r",
        ctx.org_db,
        [(p.discipline, p.sub_discipline) for p in added],
    )
    return OrgTaxonomyContext(
        org_db=ctx.org_db,
        valid_disciplines=ctx.valid_disciplines,
        valid_sub_disciplines={
            key: frozenset(values) for key, values in valid_sub_sets.items()
        },
        raw_pairs=pairs,
    )


def _fetch_from_api(org_db: str) -> OrgTaxonomyContext:
    from .org_metadata_api import fetch_org_taxonomy

    _logger.info("Org taxonomy API fetch starting | org_db=%r", org_db)
    payload = fetch_org_taxonomy(org_db)
    raw_pairs = payload.get("discipline_pairs") or []
    pairs: list[OrgDisciplinePair] = []

    for item in raw_pairs:
        if not isinstance(item, dict):
            continue
        discipline = str(item.get("discipline") or "").strip()
        sub_discipline = str(item.get("sub_discipline") or "").strip()
        if not discipline:
            continue
        pairs.append(
            OrgDisciplinePair(
                discipline=discipline,
                sub_discipline=sub_discipline,
                is_special=bool(item.get("is_special", False)),
            )
        )

    valid_discs: FrozenSet[str] = frozenset(
        p.discipline for p in pairs if _usable_label(p.discipline)
    )
    valid_sub_sets: dict[str, set[str]] = {}
    for pair in pairs:
        if _usable_label(pair.discipline) and _usable_label(pair.sub_discipline):
            valid_sub_sets.setdefault(pair.discipline.lower(), set()).add(
                pair.sub_discipline.lower()
            )
    valid_subs: Dict[str, FrozenSet[str]] = {
        key: frozenset(values) for key, values in valid_sub_sets.items()
    }

    ctx = OrgTaxonomyContext(
        org_db=org_db,
        valid_disciplines=valid_discs,
        valid_sub_disciplines=valid_subs,
        raw_pairs=pairs,
    )

    diagnostics = payload.get("diagnostics")
    detected = payload.get("detected_fields")
    if not isinstance(diagnostics, dict):
        diagnostics = {}
    if not isinstance(detected, dict):
        detected = {}

    warnings = diagnostics.get("warnings") or detected.get("warnings") or []
    if warnings:
        _logger.warning(
            "Org taxonomy API warnings | org_db=%r warnings=%r",
            org_db,
            warnings,
        )
    _logger.info(
        "Org taxonomy API fields | org_db=%r site_field=%r discipline_field=%r location_field=%r cache_hit=%r",
        org_db,
        detected.get("site_field_name"),
        detected.get("discipline_field_name"),
        detected.get("location_field_name"),
        diagnostics.get("cache_hit"),
    )

    summary = summarize_org_taxonomy(ctx)
    # Counts at INFO; the three full lists (~2 KB) only at DEBUG.
    _logger.info(
        "Org taxonomy API fetched | org_db=%r pairs=%d disciplines=%d sub_disciplines=%d",
        org_db,
        summary["pair_count"],
        summary["discipline_count"],
        summary["sub_discipline_count"],
    )
    _logger.debug(
        "Org taxonomy detail | org_db=%r disciplines=%r sub_disciplines=%r sub_disciplines_by_discipline=%r",
        org_db,
        summary["disciplines"],
        summary["sub_disciplines"],
        summary["sub_disciplines_by_discipline"],
    )
    if not summary["discipline_count"]:
        _logger.info(
            "Org taxonomy API usable taxonomy empty | org_db=%r boost_disabled=True subdiscipline_enforcement_disabled=True",
            org_db,
        )
    elif not summary["sub_discipline_count"]:
        _logger.info(
            "Org taxonomy API has no usable sub-discipline pairs | org_db=%r subdiscipline_enforcement_disabled=True",
            org_db,
        )
    return ctx


def _empty_context(org_db: str) -> OrgTaxonomyContext:
    return OrgTaxonomyContext(
        org_db=org_db,
        valid_disciplines=frozenset(),
        valid_sub_disciplines={},
        raw_pairs=[],
    )
