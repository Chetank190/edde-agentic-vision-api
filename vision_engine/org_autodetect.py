"""
Pure helpers for organization auto-detection from Unique ID prefixes.

Shared policy between the desktop classifier UI and the EDDE pipeline:
sample the unique IDs that get sent to the detect endpoint, and decide
whether a detection response is trustworthy enough to auto-apply.

Kept free of I/O and UI imports so it is unit-testable everywhere. A copy of
this module lives in Engineering-Drawing-Data-Extraction's discipline_engine
package (same convention as org_metadata_api.py) — keep them in sync.
"""

from __future__ import annotations

from typing import Any

DEFAULT_SAMPLE_LIMIT = 200

_PLACEHOLDER_VALUES = {"nan", "none", "null"}


def sample_unique_ids(values, limit: int = DEFAULT_SAMPLE_LIMIT) -> list[str]:
    """Return up to ``limit`` distinct, non-empty unique IDs, preserving order."""
    seen: set[str] = set()
    sample: list[str] = []
    for value in values:
        text = str(value or "").strip()
        if not text or text.lower() in _PLACEHOLDER_VALUES or text in seen:
            continue
        seen.add(text)
        sample.append(text)
        if len(sample) >= limit:
            break
    return sample


def org_to_apply(detection: Any, current_selection: str) -> str | None:
    """
    Return the org to auto-select, or None to leave the selection alone.

    A manual selection always wins; an ambiguous, empty, or malformed
    detection never applies.
    """
    if (current_selection or "").strip():
        return None
    if not isinstance(detection, dict) or detection.get("ambiguous"):
        return None
    organization = str(detection.get("organization") or "").strip()
    return organization or None


def preserve_org_across_load(current_selection: str, selection_is_auto: bool) -> str:
    """
    Return the org selection to carry into a newly loaded file, or "" to clear.

    A manual selection is session-scoped and survives loads; an auto-detected
    selection is file-scoped and is cleared so detection can rerun against the
    new file's Unique IDs.
    """
    selection = (current_selection or "").strip()
    if not selection or selection_is_auto:
        return ""
    return selection


DETECT_COLD_RETRY_DELAYS = (2.0, 4.0, 6.0)


def detection_worth_retrying(detection: Any) -> bool:
    """
    True when an inconclusive detection likely came from a cold server index.

    The server answers from an in-memory prefix index and rebuilds it in the
    background when cold; a cold answer has ambiguous=True, nothing matched,
    and diagnostics.cache_hit=False. Retrying a few seconds later hits the
    rebuilt index. A warm-index miss (cache_hit=True) is a genuinely unknown
    file and is not retried.
    """
    if not isinstance(detection, dict) or not detection.get("ambiguous"):
        return False
    try:
        if float(detection.get("match_ratio") or 0.0) > 0.0:
            return False
    except (TypeError, ValueError):
        return False
    diagnostics = detection.get("diagnostics")
    if isinstance(diagnostics, dict) and diagnostics.get("cache_hit"):
        return False
    return True
