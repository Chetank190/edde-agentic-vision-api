"""
EDDE glue: model-first discipline classification.

``classify_row_with_model`` (ported verbatim) answers with the trained model
when it is confident and falls back to the rules engine otherwise. EDDE adds
one thing on top (spec D9): the model's *sub-disciplines* are reconciled
against the organization's taxonomy exactly like the rules path does, because
the sub head's labels are pooled across every organization.

Nothing here may raise into a pipeline run.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from . import _full_service
from .model_classify import (
    MODEL_SOURCE,
    SUB_DISCIPLINE_SEPARATOR,
    SUB_SOURCE_MODEL,
    SUB_SOURCE_RULES,
    borrow_sub_discipline,
    classify_row_with_model,
    warm_scores,
)
from .service import classify_row

_logger = logging.getLogger(__name__)

# Rows pre-scored per batched call. The score caches hold 1,024 entries, so a
# bigger chunk would evict its own earliest scores before the row loop reads them.
WARM_CHUNK = 400


@dataclass(frozen=True)
class ModelContext:
    bundle: Any
    threshold: float
    enabled: bool
    model_version: str


def load_model_context(config_path) -> ModelContext:
    """Load the model settings and bundle once per run. Never raises."""
    from .edde_config import safe_model_settings

    settings = safe_model_settings(config_path)
    bundle = None
    if settings["enabled"]:
        try:
            from .model_loader import load_bundled_model

            bundle = load_bundled_model()
        except Exception as exc:  # noqa: BLE001 - loader already guards; belt and braces
            _logger.warning("Model load failed (%s); using rules engine", type(exc).__name__)
            bundle = None
    version = str(getattr(bundle, "model_version", "") or "")
    _logger.info(
        "Model | enabled=%s loaded=%s version=%s threshold=%.2f",
        settings["enabled"],
        bundle is not None,
        version or "-",
        float(settings["threshold"]),
    )
    return ModelContext(
        bundle=bundle,
        threshold=float(settings["threshold"]),
        enabled=bool(settings["enabled"]),
        model_version=version,
    )


def _org_lookups(org_taxonomy):
    org_valid = frozenset(
        discipline
        for discipline in getattr(org_taxonomy, "valid_disciplines", frozenset())
        if _full_service._usable_taxonomy_discipline(discipline)
    )
    org_valid_subs: dict = getattr(org_taxonomy, "valid_sub_disciplines", {}) or {}
    org_sub_lookup = _full_service._build_org_sub_lookup(org_taxonomy)
    return org_valid, org_valid_subs, org_sub_lookup


def _known_for_discipline(sub: str, discipline: str, classifier) -> bool:
    """
    Strict form of the engine's keywords.csv check, for model labels only.

    The rules path allows a sub-discipline that keywords.csv never mentions;
    for the model's pooled cross-organization labels ("Apron Drive",
    "Baggage Conveyor") that would pass them through unchecked. So when no
    organization vouches for the discipline's subs, an unknown label is
    rejected. General, sheet types and life safety keep the engine's
    exemptions.
    """
    key = str(sub or "").strip().lower()
    if not key:
        return False
    if key == "general" or _full_service._subdiscipline_kind(sub) == "sheet_type":
        return True
    discipline_key = str(discipline or "").strip().lower()
    if key == "life safety" and discipline_key in {"architectural", "electrical", "mechanical"}:
        return True
    hierarchy = getattr(classifier, "discipline_hierarchy", {}) or {}
    return any(
        str(label or "").strip().lower() == discipline_key
        and key in {str(value or "").strip().lower() for value in (values or [])}
        for label, values in hierarchy.items()
    )


def _activate_fallback_map(config: Optional[dict]) -> None:
    """Mirror classify_row: the fallback map is a module global set per call."""
    raw = (config or {}).get("discipline_subdiscipline_fallbacks")
    if isinstance(raw, dict):
        _full_service._org_fallback_subs_active = {
            str(key).strip().lower(): tuple(
                str(value).strip().lower()
                for value in (val if isinstance(val, (list, tuple)) else [val])
                if str(value).strip()
            )
            for key, val in raw.items()
            if str(key).strip()
        }
    else:
        _full_service._org_fallback_subs_active = None


def classify_with_model_org_safe(
    classifier,
    *,
    site: str = "",
    description: str = "",
    drawing_number: str = "",
    ocr_text: str = "",
    bundle=None,
    threshold: float = 0.60,
    org_taxonomy=None,
    **classify_row_kwargs,
) -> Dict:
    """
    ``classify_row_with_model`` plus org-safe sub-disciplines.

    EDDE deviation (spec D9): when the model chose the sub-disciplines, each
    one must be valid for the model's discipline under the org taxonomy (or,
    with no taxonomy, under keywords.csv) after the same reconciliation the
    rules path applies (unique-prefix match, [SUBDISCIPLINE_FALLBACKS]).
    Rejected names land in ``discipline_filtered_invalid_subdisciplines``. If
    none survive, the rules engine's sub-discipline is borrowed when valid.
    """
    row = dict(
        site=site,
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_text,
    )
    # EDDE deviation (user decision, 2026-11-03): with no title and no drawing
    # number the model sees only the site and answers from the site's prior
    # (14 of 58 validation disagreements). The rules engine, which reads the
    # OCR, answers those rows instead.
    if not str(description or "").strip() and not str(drawing_number or "").strip():
        bundle = None
    result = classify_row_with_model(
        classifier,
        bundle=bundle,
        threshold=threshold,
        org_taxonomy=org_taxonomy,
        **row,
        **classify_row_kwargs,
    )
    if result.get("discipline_source") != MODEL_SOURCE:
        return result
    if result.get("discipline_sub_source") != SUB_SOURCE_MODEL:
        return result

    discipline = str(result.get("discipline") or "")
    _activate_fallback_map(classify_row_kwargs.get("config"))
    org_valid, org_valid_subs, org_sub_lookup = _org_lookups(org_taxonomy)
    org_vouches = bool(org_valid and org_valid_subs.get(discipline.strip().lower()))
    kept: List[str] = []
    dropped: List[str] = []
    for raw_sub in str(result.get("sub_discipline") or "").split(SUB_DISCIPLINE_SEPARATOR):
        raw_sub = raw_sub.strip()
        if not raw_sub:
            continue
        sub = _full_service._canonical_allowed_sub(
            raw_sub, discipline, classifier, org_valid, org_valid_subs, org_sub_lookup
        )
        if sub and not org_vouches and not _known_for_discipline(sub, discipline, classifier):
            sub = ""
        if sub:
            if sub not in kept:
                kept.append(sub)
        else:
            dropped.append(raw_sub)

    result["discipline_filtered_invalid_subdisciplines"] = SUB_DISCIPLINE_SEPARATOR.join(dropped)
    if kept:
        result["sub_discipline"] = SUB_DISCIPLINE_SEPARATOR.join(kept)
        return result

    rules_result = classify_row(
        classifier, org_taxonomy=org_taxonomy, **row, **classify_row_kwargs
    )
    borrowed = borrow_sub_discipline(rules_result, discipline, org_taxonomy)
    result["sub_discipline"] = borrowed
    result["discipline_sub_source"] = SUB_SOURCE_RULES if borrowed else ""
    return result


def warm_row_scores(model_ctx: Optional[ModelContext], building_ctx, rows: Sequence[dict]) -> None:
    """
    Pre-score a chunk of rows on the model heads in batched calls.

    Each row dict carries ``description, drawing_number, site, project,
    ocr_text``. Bit-identical to per-row scoring; any failure simply leaves the
    rows to score themselves.
    """
    if not rows:
        return
    try:
        bundle = getattr(model_ctx, "bundle", None)
        if bundle is not None and getattr(model_ctx, "enabled", False):
            from .model_artifact import build_feature_text

            warm_scores(
                bundle,
                [
                    build_feature_text(
                        row.get("description", ""),
                        row.get("drawing_number", ""),
                        row.get("site", ""),
                    )
                    for row in rows
                ],
            )
        building_bundle = getattr(building_ctx, "bundle", None)
        if getattr(building_ctx, "enabled", False) and building_bundle is not None:
            from .building_classify import warm_zone_scores, zone_feature_text

            warm_zone_scores(
                building_bundle,
                building_ctx.org_db,
                [
                    zone_feature_text(
                        building_bundle,
                        description=row.get("description", ""),
                        drawing_number=row.get("drawing_number", ""),
                        site=row.get("site", ""),
                        project=row.get("project", ""),
                        ocr_text=row.get("ocr_text", ""),
                    )
                    for row in rows
                ],
            )
    except Exception as exc:  # noqa: BLE001 - an optimisation, never a gate
        _logger.debug("Batch warm failed (%s); rows will score themselves", type(exc).__name__)
