"""
Self-contained discipline classification with org-taxonomy awareness.

Public API
----------
    classify_drawing(org_db, ocr_text, site, description, drawing_number, config)
        → dict with keys: discipline, sub_discipline, discipline_source,
                          discipline_fallback_reason, confidence,
                          rule_needs_review, rule_reason

Service boundary
----------------
Org taxonomy is fetched only through the Org Metadata API (baseline-cad-api);
this process never reads MongoDB for it.
"""
from __future__ import annotations

import logging
from typing import Dict, Optional

from .classify import DrawingClassifier

from .org_taxonomy_fetch import OrgTaxonomyContext, get_org_taxonomy
from .service import classify_row

_logger = logging.getLogger(__name__)
_classifier_singleton: Optional[DrawingClassifier] = None


def _get_classifier(keywords_path: str = "lib/keywords.csv") -> DrawingClassifier:
    global _classifier_singleton
    if _classifier_singleton is None:
        _classifier_singleton = DrawingClassifier(keywords_path)
    return _classifier_singleton


def classify_drawing(
    org_db: str = "",
    ocr_text: str = "",
    site: str = "",
    description: str = "",
    drawing_number: str = "",
    config: Dict = None,
    keywords_path: str = "lib/keywords.csv",
    prefix_signal_enabled: bool = True,
    prefix_to_primary: Optional[Dict[str, str]] = None,
    prefix_hints: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    Classify a single drawing, optionally boosted by the org's stored taxonomy.

    Parameters
    ----------
    org_db:
        Organization's MongoDB database name (e.g. "torontozoo"). If blank,
        no org boost is applied and classification runs on keywords alone.
    ocr_text, site, description, drawing_number:
        Drawing data fields (same semantics as classify_row).
    config:
        Optional dict of config overrides (same keys as classify_row config).
        Pass ``{"org_taxonomy_boost_factor": 1.20}`` to increase boost strength.
    keywords_path:
        Path to keywords CSV (default: lib/keywords.csv).
    prefix_signal_enabled:
        When False, drawing-number prefix is not used as a gate or hint.
    prefix_to_primary:
        Custom prefix → discipline mapping (extends/overrides built-in defaults).
    prefix_hints:
        Custom prefix → hint phrase mapping (extends/overrides built-in defaults).

    Returns
    -------
    dict — same schema as classify_row output:
        discipline, sub_discipline, discipline_source,
        discipline_fallback_reason, confidence,
        rule_needs_review, rule_reason
    """
    classifier = _get_classifier(keywords_path)

    org_ctx: Optional[OrgTaxonomyContext] = None
    if org_db:
        try:
            org_ctx = get_org_taxonomy(org_db)
        except Exception as exc:
            _logger.warning(
                "Org taxonomy fetch failed for '%s': %s — classifying without boost",
                org_db, exc,
            )

    return classify_row(
        classifier=classifier,
        site=site,
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_text,
        config=config,
        org_taxonomy=org_ctx,
        prefix_signal_enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
        prefix_hints=prefix_hints,
    )
