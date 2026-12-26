# Ported from edde-api tests/test_cloud_sync_serialize.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Unit tests for cloud_sync.serialize.

to_json_safe is an independent twin of org_metadata/drawings.py's
_serialize_mongo -- ObjectId -> str, datetime -> ISO 8601, recursive through
dict/list/tuple, everything else passed through.
"""
from __future__ import annotations

from datetime import datetime, timezone

from bson import ObjectId

from cloud_sync.serialize import cursor_to_json_safe, to_json_safe


def test_object_id_converted_to_string() -> None:
    oid = ObjectId()
    assert to_json_safe(oid) == str(oid)


def test_datetime_converted_to_iso_string() -> None:
    dt = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
    assert to_json_safe(dt) == dt.isoformat()


def test_passthrough_for_plain_types() -> None:
    assert to_json_safe("hello") == "hello"
    assert to_json_safe(42) == 42
    assert to_json_safe(3.14) == 3.14
    assert to_json_safe(True) is True
    assert to_json_safe(None) is None


def test_nested_dict_and_list_recursion() -> None:
    oid = ObjectId()
    dt = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
    document = {
        "_id": oid,
        "processing_timestamp": dt,
        "tags": ["a", "b"],
        "nested": {"inner_id": oid, "values": [dt, 1, "x"]},
    }

    result = to_json_safe(document)

    assert result["_id"] == str(oid)
    assert result["processing_timestamp"] == dt.isoformat()
    assert result["tags"] == ["a", "b"]
    assert result["nested"]["inner_id"] == str(oid)
    assert result["nested"]["values"] == [dt.isoformat(), 1, "x"]


def test_tuple_converted_to_list() -> None:
    assert to_json_safe((1, 2, 3)) == [1, 2, 3]


def test_dict_keys_stringified() -> None:
    result = to_json_safe({1: "one", 2: "two"})
    assert result == {"1": "one", "2": "two"}


def test_cursor_to_json_safe_none() -> None:
    assert cursor_to_json_safe(None) == "never synced"


def test_cursor_to_json_safe_datetime() -> None:
    dt = datetime(2026, 6, 15, 12, 30, 0, tzinfo=timezone.utc)
    assert cursor_to_json_safe(dt) == dt.isoformat()


def test_cursor_to_json_safe_object_id() -> None:
    oid = ObjectId()
    assert cursor_to_json_safe(oid) == str(oid)
