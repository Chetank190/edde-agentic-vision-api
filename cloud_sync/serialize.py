"""
JSON-safety helpers for cloud_sync.

to_json_safe is an independent twin of baseline-cad-api's
org_metadata/drawings.py:_serialize_mongo -- both convert ObjectId -> str and
datetime -> ISO 8601 string, recursively through dicts/lists/tuples. Kept as a
separate copy (no cross-repo import); if the conversion rules change in one,
check the other.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

try:
    from bson import ObjectId
except ImportError:  # pragma: no cover - bson ships with pymongo, still used by org_metadata
    ObjectId = None


def to_json_safe(value: Any) -> Any:
    """Recursively convert BSON types to JSON-serializable equivalents.

    ObjectId -> str, datetime -> ISO 8601 string, dict/list/tuple recursed
    into, everything else passed through unchanged.
    """
    if ObjectId is not None and isinstance(value, ObjectId):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, list):
        return [to_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [to_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    return value


def cursor_to_json_safe(cursor_value: Any) -> str:
    """Render a sync cursor value for log lines / diagnostics."""
    if cursor_value is None:
        return "never synced"
    return str(to_json_safe(cursor_value))
