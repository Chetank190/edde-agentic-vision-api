"""
EDDE glue: evidence-first Building / Zone classification for the pipeline.

``prepare_building_context`` runs once per run (after the organization is
known) and gathers everything the ported matcher needs: settings, the trained
heads, the org's locations from baseline-cad-api, and the client's short-name
document. ``building_columns_for_row`` turns one drawing into the raw-Excel
columns: ``buildings`` (``Building;Zone;Zone``) plus the audit columns.

EDDE only ever *reads* client documents. Nothing here may raise into a run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from . import org_locations_fetch
from .edde_config import BifurcationSettings, load_bifurcation_settings

_logger = logging.getLogger(__name__)

BUILDING_AUDIT_COLUMNS = (
    "building_source",
    "building_evidence",
    "building_evidence_kind",
    "building_alternatives",
    "building_suggestion",
    "building_fallback_reason",
    "building_needs_review",
    "building_zone_source",
    "building_zone_corroboration",
    "building_zone_needs_review",
    "building_zone_suggestions",
    "building_conf_top_pct",
    "building_conf_margin_pct",
)

ORG_NOT_SELECTED = "org_not_selected"
BUILDING_DISABLED = "building_disabled"
BUILDING_ERROR = "building_error"

_warned_no_key = False


@dataclass
class BuildingContext:
    enabled: bool
    org_db: str
    bundle: Any
    ranker: Any
    locations_by_site: Optional[dict]
    threshold: Optional[float]
    ranker_threshold: float
    key_plan_enabled: bool
    reason: str
    stats: Dict[str, Any] = field(default_factory=dict)


def _disabled(org_db: str, reason: str) -> BuildingContext:
    return BuildingContext(
        enabled=False, org_db=org_db, bundle=None, ranker=None,
        locations_by_site=None, threshold=None, ranker_threshold=0.5,
        key_plan_enabled=False, reason=reason, stats={},
    )


def _norm(value) -> str:
    from .building_zeroshot import normalize

    return normalize(value)


def findable_in_text(site_name) -> bool:
    """
    Whether a site name may be found inside a longer text (a noisy Site value,
    the sheet's OCR words). A one-word name ("Development") is an ordinary word
    on many sheets ("BLOCK 19 DEVELOPMENT PHASE 1", NOORIENT-1121 CNT-00066), so
    it only ever matches a value that is exactly that name.
    """
    return len(_norm(site_name).split()) >= 2


def canonical_site(site: str, site_names) -> str:
    """
    Map EDDE's OCR-extracted Site to one of the org's own site names.

    EDDE deviation (user decision, 2026-11-03): the standalone app gets Site
    from a human-typed column; EDDE's comes from the title block and carries
    noise ("TORONTO WESTERN HOSPITAL 12'x22' - SERIES 5000"). Unmatched, the
    building search falls back to every building in the organization. An
    exact match wins; otherwise the longest org site name of two or more words
    (``findable_in_text``) found whole-word inside the value; a tie between
    different sites leaves the value as is.
    """
    value = _norm(site)
    if not value:
        return site
    names = [name for name in site_names or [] if _norm(name)]
    for name in names:
        if _norm(name) == value:
            return name
    padded = f" {value} "
    hits = [name for name in names if findable_in_text(name) and f" {_norm(name)} " in padded]
    if not hits:
        return site
    longest = max(len(_norm(name)) for name in hits)
    best = {_norm(name): name for name in hits if len(_norm(name)) == longest}
    return next(iter(best.values())) if len(best) == 1 else site


def read_client_document(org_db: str, settings: BifurcationSettings) -> Optional[dict]:
    """
    The org's client short-name document, read-only, or None.

    Unlike ``building_bifurcation.load_bifurcation`` this never converts a
    legacy JSON file or moves an unusable one aside: EDDE does not own these
    files. A missing or wrong key, or an edited file, yields None.
    """
    global _warned_no_key
    if not str(org_db or "").strip():
        return None
    if not settings.seal_key:
        if not _warned_no_key:
            _logger.info(
                "Building bifurcation | no seal key configured; client short names are off"
            )
            _warned_no_key = True
        return None
    try:
        from .building_bifurcation import (
            _LEGACY_SUFFIX,
            _read_legacy,
            bifurcation_path,
            load_bifurcation,
        )
        from .document_seal import register_key

        register_key("k1", settings.seal_key.encode("ascii"))
        path = bifurcation_path(org_db, settings.directory)
        if path.exists():
            # Sealed branch of load_bifurcation is read-only.
            return load_bifurcation(org_db, settings.directory)
        legacy = path.with_suffix(_LEGACY_SUFFIX)
        if legacy.exists():
            return _read_legacy(legacy)
    except Exception as exc:  # noqa: BLE001 - a client file must never stop a run
        _logger.warning(
            "Building bifurcation unreadable for %r (%s); using API names only",
            org_db,
            type(exc).__name__,
        )
    return None


def prepare_building_context(org_db: str, config_path) -> BuildingContext:
    """Gather settings, heads, locations and client names once. Never raises."""
    org_db = str(org_db or "").strip()
    if not org_db:
        _logger.info("Building classification | enabled=False reason=%s", ORG_NOT_SELECTED)
        return _disabled(org_db, ORG_NOT_SELECTED)
    try:
        from .building_classify import configure_matching
        from .building_zeroshot import register_placeholders
        from .edde_config import safe_building_settings

        settings = safe_building_settings(config_path)
        if not settings["enabled"]:
            _logger.info("Building classification | enabled=False reason=%s", BUILDING_DISABLED)
            return _disabled(org_db, BUILDING_DISABLED)
        configure_matching(
            min_chars=settings.get("match_min_chars"),
            zone_min_chars=settings.get("zone_min_chars"),
            alias_min_chars=settings.get("alias_min_chars"),
            max_zones=settings.get("max_zones"),
            zone_min_margin=settings.get("zone_min_margin"),
            ocr_match_min_chars=settings.get("ocr_match_min_chars"),
            key_plan_enabled=settings.get("key_plan_enabled"),
        )
        if settings.get("extra_placeholders"):
            register_placeholders(settings["extra_placeholders"])
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Building settings unusable (%s); Building stays blank", exc)
        return _disabled(org_db, BUILDING_ERROR)

    bundle = None
    try:
        from .building_loader import load_bundled_building_model

        bundle = load_bundled_building_model()
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Building model unavailable (%s)", type(exc).__name__)
    ranker = None
    if settings.get("ranker", True):
        try:
            from .building_loader import load_bundled_ranker

            ranker = (load_bundled_ranker() or {}).get("model")
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Building ranker unavailable (%s)", type(exc).__name__)

    api_locations: dict = {}
    try:
        api_locations = org_locations_fetch.get_org_locations(org_db) or {}
    except Exception as exc:  # noqa: BLE001
        _logger.warning(
            "Org locations unavailable for %r (%s); Building stays blank", org_db, exc
        )

    client_doc = None
    if settings.get("bifurcation", True):
        client_doc = read_client_document(org_db, load_bifurcation_settings(config_path))
    locations: Optional[dict] = api_locations or None
    if client_doc:
        try:
            from .building_bifurcation import merge_locations, to_location_nodes

            locations = merge_locations(api_locations, to_location_nodes(client_doc))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Client short names unusable (%s); using API names only", exc)

    head = False
    try:
        head = bundle is not None and bundle.for_org(org_db) is not None
    except Exception:  # noqa: BLE001
        head = False
    stats = {
        "api_sites": len(api_locations),
        "api_buildings": sum(
            1 for nodes in api_locations.values() for node in nodes or [] if node.get("depth") == 0
        ),
        "client_doc": bool(client_doc),
        "head": head,
    }
    _logger.info(
        "Building classification | enabled=True org_db=%r api_sites=%d api_buildings=%d "
        "client_doc=%s head=%s ranker=%s key_plan=%s",
        org_db,
        stats["api_sites"],
        stats["api_buildings"],
        stats["client_doc"],
        head,
        ranker is not None,
        bool(settings.get("key_plan_enabled")),
    )
    return BuildingContext(
        enabled=True,
        org_db=org_db,
        bundle=bundle,
        ranker=ranker,
        locations_by_site=locations,
        threshold=settings.get("threshold"),
        ranker_threshold=float(settings.get("ranker_threshold", 0.5)),
        key_plan_enabled=bool(settings.get("key_plan_enabled")),
        reason="",
        stats=stats,
    )


def _blank_columns(reason: str) -> dict:
    row = {column: "" for column in BUILDING_AUDIT_COLUMNS}
    row["buildings"] = ""
    row["building_fallback_reason"] = reason
    row["building_needs_review"] = False
    row["building_zone_needs_review"] = False
    return row


def _export_confidence(value, source: str):
    """Blank for lookup matches and unscored rows (mirrors the standalone CLI)."""
    # building_zeroshot duplicates CLIENT_SOURCE on purpose; importing it from
    # building_bifurcation would pull in cryptography (via document_seal).
    from .building_zeroshot import CLIENT_SOURCE, ZEROSHOT_SOURCE

    if source in {ZEROSHOT_SOURCE, CLIENT_SOURCE}:
        return ""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ""
    return round(number, 1) if number > 0.0 else ""


def building_columns_for_row(
    ctx: BuildingContext,
    *,
    description: str,
    drawing_number: str,
    site: str,
    project: str,
    ocr_text: str,
    source_path: str = "",
    title_block_text: str = "",
) -> dict:
    """One drawing's ``buildings`` cell plus ``BUILDING_AUDIT_COLUMNS``.

    ``title_block_text`` (edde-vision): the sheet's project / site / address boxes,
    passed to ``classify_building_row``.
    """
    if not ctx.enabled:
        return _blank_columns(ctx.reason or BUILDING_DISABLED)
    pdf_path = ""
    if ctx.key_plan_enabled and str(source_path or "").lower().endswith(".pdf"):
        pdf_path = str(source_path)
    try:
        from .building_classify import classify_building_row

        result = classify_building_row(
            org_db=ctx.org_db,
            description=description,
            drawing_number=drawing_number,
            site=canonical_site(site, list(ctx.locations_by_site or {})),
            project=project,
            ocr_text=ocr_text,
            bundle=ctx.bundle,
            threshold=ctx.threshold,
            locations_by_site=ctx.locations_by_site,
            ranker=ctx.ranker,
            ranker_threshold=ctx.ranker_threshold,
            pdf_path=pdf_path,
            title_block_text=title_block_text,
        )
        source = str(result.get("building_source") or "")
        row = {column: result.get(column, "") for column in BUILDING_AUDIT_COLUMNS}
        row["buildings"] = str(result.get("building_combined") or "")
        row["building_needs_review"] = bool(result.get("building_needs_review", False))
        row["building_zone_needs_review"] = bool(result.get("building_zone_needs_review", False))
        row["building_conf_top_pct"] = _export_confidence(result.get("building_conf_top_pct"), source)
        row["building_conf_margin_pct"] = _export_confidence(
            result.get("building_conf_margin_pct"), source
        )
        return row
    except Exception as exc:  # noqa: BLE001 - one bad row must not stop a run
        _logger.warning("Building classification failed for a row (%s)", type(exc).__name__)
        return _blank_columns(BUILDING_ERROR)
