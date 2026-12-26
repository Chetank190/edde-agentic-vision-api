"""
Subdiscipline scoring, validation, and final selection.

Combines subdiscipline candidates from priority text, OCR, title hints, and the
classifier's keyword scores; filters against organisation taxonomy when set;
chooses up to a few system + sheet-type subdisciplines.

Implementation lives in ``_full_service``. This module is the themed-module API.
"""
from __future__ import annotations

from . import _full_service as _src

_resolve_subdisciplines = _src._resolve_subdisciplines
_postprocess_subdiscipline_selection = _src._postprocess_subdiscipline_selection
_select_scored_subdisciplines = _src._select_scored_subdisciplines
_add_ranked_sub_scores = _src._add_ranked_sub_scores
_ocr_conclusive_subdisciplines = _src._ocr_conclusive_subdisciplines
_secondary_discipline_evidence = _src._secondary_discipline_evidence
_secondary_subdiscipline_evidence = _src._secondary_subdiscipline_evidence
_build_subdiscipline_parent_lookup = _src._build_subdiscipline_parent_lookup
_canonical_subdiscipline = _src._canonical_subdiscipline
_taxonomy_allows_subdiscipline = _src._taxonomy_allows_subdiscipline
_classifier_allows_subdiscipline = _src._classifier_allows_subdiscipline
_subdiscipline_allowed = _src._subdiscipline_allowed
_choose_parent_candidate = _src._choose_parent_candidate
_subdiscipline_kind = _src._subdiscipline_kind
_valid_general_subdiscipline = _src._valid_general_subdiscipline
_pattern_match_count = _src._pattern_match_count
_subdiscipline_pattern_hits = _src._subdiscipline_pattern_hits
_split_subs = _src._split_subs

__all__ = [
    "_resolve_subdisciplines",
    "_postprocess_subdiscipline_selection",
    "_select_scored_subdisciplines",
    "_add_ranked_sub_scores",
    "_ocr_conclusive_subdisciplines",
    "_secondary_discipline_evidence",
    "_secondary_subdiscipline_evidence",
    "_build_subdiscipline_parent_lookup",
    "_canonical_subdiscipline",
    "_taxonomy_allows_subdiscipline",
    "_classifier_allows_subdiscipline",
    "_subdiscipline_allowed",
    "_choose_parent_candidate",
    "_subdiscipline_kind",
    "_valid_general_subdiscipline",
    "_pattern_match_count",
    "_subdiscipline_pattern_hits",
    "_split_subs",
]
