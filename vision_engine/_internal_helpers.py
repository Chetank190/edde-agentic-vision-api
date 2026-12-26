"""
Private utility constants and helpers shared by the themed discipline modules.

Today these are thin re-exports from ``_full_service`` (a verbatim copy of the
standalone classification engine). When ``service.py`` is rewritten in Phase C
to orchestrate the themed modules directly, this file remains the canonical
home for prelude utilities; ``_full_service`` becomes optional.

Future port: when the standalone copy adds a new pattern constant or
normalization helper, simply re-copy ``discipline_classification/discipline_engine/service.py``
to ``_full_service.py`` and re-export any new public name here.
"""
from __future__ import annotations

from . import _full_service as _src

# Regex caches and primitive helpers
_REGEX_CACHE = _src._REGEX_CACHE
_compiled_regex = _src._compiled_regex
_summarize_scores = _src._summarize_scores
_short_text = _src._short_text

# Primitive numeric utilities
_normalize_confidence = _src._normalize_confidence
_normalize_score_counter = _src._normalize_score_counter
_add_confidence_priors = _src._add_confidence_priors
_usable_taxonomy_discipline = _src._usable_taxonomy_discipline

# Drawing-number / sheet pattern constants
_SIMPLE_PAGE_NUMBER_RE = _src._SIMPLE_PAGE_NUMBER_RE
_PAGE_OF_RE = _src._PAGE_OF_RE
_CUP_PREFIX_RE = _src._CUP_PREFIX_RE
_SK_DRAWING_NUMBER_RE = _src._SK_DRAWING_NUMBER_RE

# Pattern tables consumed by signals/overrides/subdiscipline resolution
_PRIMARY_SHEET_TYPE_PATTERNS = _src._PRIMARY_SHEET_TYPE_PATTERNS
_DISCIPLINE_SIGNAL_PATTERNS = _src._DISCIPLINE_SIGNAL_PATTERNS
_SYSTEM_SUBDISCIPLINE_PATTERNS = _src._SYSTEM_SUBDISCIPLINE_PATTERNS
_SHEET_TYPE_SUBDISCIPLINE_PATTERNS = _src._SHEET_TYPE_SUBDISCIPLINE_PATTERNS
_SHEET_TYPE_SUBDISCIPLINES = _src._SHEET_TYPE_SUBDISCIPLINES
_SYSTEM_SUBDISCIPLINES = _src._SYSTEM_SUBDISCIPLINES
_SUBDISCIPLINE_ALIASES = _src._SUBDISCIPLINE_ALIASES
_GENERIC_SUBDISCIPLINE_PARENT_HINTS = _src._GENERIC_SUBDISCIPLINE_PARENT_HINTS
_GENERIC_PARENT_WEAK_SUBS = _src._GENERIC_PARENT_WEAK_SUBS
_PLACEHOLDER_SITE_LABELS = _src._PLACEHOLDER_SITE_LABELS
_LOCATION_ONLY_SITE_RE = _src._LOCATION_ONLY_SITE_RE
_DRAFTING_STANDARD_NOISE_PATTERNS = _src._DRAFTING_STANDARD_NOISE_PATTERNS
_FOREIGN_REFERENCE_PATTERNS = _src._FOREIGN_REFERENCE_PATTERNS

# Subdiscipline parent + classifier permission helpers
_build_org_sub_lookup = _src._build_org_sub_lookup
_promote_subdiscipline_primary = _src._promote_subdiscipline_primary
