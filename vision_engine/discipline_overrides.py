"""
Title- and OCR-driven discipline overrides.

Each helper inspects description / drawing-number / OCR for product-sheet,
equipment-package, mechanical-utility-plant, vendor-package, and other
specialized signals that override the generic classifier output.

Implementation lives in ``_full_service`` (verbatim copy of the standalone
service.py). This module is the themed-module API; future ports of standalone
improvements drop into ``_full_service`` and the symbols here remain stable.
"""
from __future__ import annotations

from . import _full_service as _src

_title_discipline_override = _src._title_discipline_override
_equipment_package_signal = _src._equipment_package_signal
_lighting_product_cut_sheet_signal = _src._lighting_product_cut_sheet_signal
_plumbing_fixture_product_signal = _src._plumbing_fixture_product_signal
_refrigeration_package_signal = _src._refrigeration_package_signal
_fabrication_frame_signal = _src._fabrication_frame_signal
_architectural_millwork_component_signal = _src._architectural_millwork_component_signal
_architectural_csi_spec_signal = _src._architectural_csi_spec_signal
_mechanical_utility_plant_signal = _src._mechanical_utility_plant_signal
_clear_electrical_sheet_signal = _src._clear_electrical_sheet_signal
_protected_prefix_discipline_reason = _src._protected_prefix_discipline_reason
_no_ocr_site_plot_override_allowed = _src._no_ocr_site_plot_override_allowed
_locked_rule_conflict_reason = _src._locked_rule_conflict_reason
_architectural_prefix_title_protection_signal = _src._architectural_prefix_title_protection_signal
_structural_detail_context_signal = _src._structural_detail_context_signal
_simple_page_or_numeric_drawing_number = _src._simple_page_or_numeric_drawing_number
_looks_like_electrical_sheet_number = _src._looks_like_electrical_sheet_number

__all__ = [
    "_title_discipline_override",
    "_equipment_package_signal",
    "_lighting_product_cut_sheet_signal",
    "_plumbing_fixture_product_signal",
    "_refrigeration_package_signal",
    "_fabrication_frame_signal",
    "_architectural_millwork_component_signal",
    "_architectural_csi_spec_signal",
    "_mechanical_utility_plant_signal",
    "_clear_electrical_sheet_signal",
    "_protected_prefix_discipline_reason",
    "_no_ocr_site_plot_override_allowed",
    "_locked_rule_conflict_reason",
    "_architectural_prefix_title_protection_signal",
    "_structural_detail_context_signal",
    "_simple_page_or_numeric_drawing_number",
    "_looks_like_electrical_sheet_number",
]
