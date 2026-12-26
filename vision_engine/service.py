"""
Public discipline-classification entry point.

This module re-exports ``classify_row`` and ``build_default_config`` from
``_full_service`` (the canonical implementation, ported verbatim from the
standalone ``discipline_classification`` workspace). Behavior matches the
standalone exactly; the per-concern themed modules (``discipline_signals``,
``discipline_overrides``, ``low_voltage``, ``subdiscipline_resolver``,
``title_subdisciplines``) all reference the same underlying helpers.

Single source of truth: when the standalone receives an improvement,
overwriting ``_full_service.py`` from the standalone copy is sufficient — no
edits required here, in the themed modules, or at any caller site.
"""
from __future__ import annotations

from ._full_service import build_default_config, classify_row

__all__ = ["build_default_config", "classify_row"]
