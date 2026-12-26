"""
Low-voltage (Communications / Security / Audio Visual) detection.

Distinguishes IT/communications/security/AV sheets from generic Electrical and
guards against false positives in mechanical-only contexts (HVAC controls
sometimes look like low-voltage signals).

Implementation lives in ``_full_service``. This module is the themed-module API.
"""
from __future__ import annotations

from . import _full_service as _src

_low_voltage_sheet_signal = _src._low_voltage_sheet_signal
_strong_mechanical_low_voltage_guard = _src._strong_mechanical_low_voltage_guard
_canonical_low_voltage_parent = _src._canonical_low_voltage_parent
_canonical_label_from_pool = _src._canonical_label_from_pool

__all__ = [
    "_low_voltage_sheet_signal",
    "_strong_mechanical_low_voltage_guard",
    "_canonical_low_voltage_parent",
    "_canonical_label_from_pool",
]
