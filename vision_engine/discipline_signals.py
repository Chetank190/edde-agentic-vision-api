"""
Soft and hard discipline signals computed from drawing metadata.

Public surface:
    - _site_signal_profile           : analyse the site field
    - _primary_signal_text           : strip drafting noise / foreign refs
    - _apply_soft_discipline_signals : title + prefix bonus into confidence
    - _discipline_text_signals       : keyword hits per discipline

Implementation lives in ``_full_service`` (verbatim copy of the standalone
service.py); this module is the themed-module API for ports of future
standalone improvements. When ``classify_row`` in ``service.py`` is rewritten
(Phase C), it imports from here rather than from ``_full_service`` directly.
"""
from __future__ import annotations

from . import _full_service as _src

_site_signal_profile = _src._site_signal_profile
_primary_signal_text = _src._primary_signal_text
_apply_soft_discipline_signals = _src._apply_soft_discipline_signals
_discipline_text_signals = _src._discipline_text_signals

__all__ = [
    "_site_signal_profile",
    "_primary_signal_text",
    "_apply_soft_discipline_signals",
    "_discipline_text_signals",
]
