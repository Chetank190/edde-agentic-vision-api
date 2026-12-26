"""
Per-discipline title-string subdiscipline detection.

Each helper inspects the description / OCR title for hints about the
appropriate subdiscipline within an already-determined discipline (e.g.,
``_mechanical_title_subdiscipline`` returns "HVAC", "Plumbing", etc.).

Implementation lives in ``_full_service``. This module is the themed-module API.
"""
from __future__ import annotations

from . import _full_service as _src

_architectural_title_subdiscipline = _src._architectural_title_subdiscipline
_mechanical_title_subdiscipline = _src._mechanical_title_subdiscipline
_electrical_title_subdiscipline = _src._electrical_title_subdiscipline
_structural_title_subdiscipline = _src._structural_title_subdiscipline
_site_title_subdiscipline = _src._site_title_subdiscipline
_electrical_vendor_package_subdiscipline = _src._electrical_vendor_package_subdiscipline
_title_subdiscipline_for_discipline = _src._title_subdiscipline_for_discipline
_mechanical_coordination_subdiscipline = _src._mechanical_coordination_subdiscipline
_drawing_prefix_value = _src._drawing_prefix_value
_title_has_demolition = _src._title_has_demolition
_prefix_expected_primary = _src._prefix_expected_primary

__all__ = [
    "_architectural_title_subdiscipline",
    "_mechanical_title_subdiscipline",
    "_electrical_title_subdiscipline",
    "_structural_title_subdiscipline",
    "_site_title_subdiscipline",
    "_electrical_vendor_package_subdiscipline",
    "_title_subdiscipline_for_discipline",
    "_mechanical_coordination_subdiscipline",
    "_drawing_prefix_value",
    "_title_has_demolition",
    "_prefix_expected_primary",
]
