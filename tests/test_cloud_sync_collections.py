# Ported from edde-api tests/test_cloud_sync_collections.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Unit tests for cloud_sync.collections — the syncable-collection table.

baseline-cad-api/org_metadata/sync.py maintains an independent name-only
list of the same six collections; this file only verifies the EDDE-side
table is internally consistent.
"""
from __future__ import annotations

from cloud_sync.collections import (
    COLLECTION_CURSOR_STRATEGIES,
    DEFAULT_COLLECTIONS_TO_SYNC,
    SYNCABLE_COLLECTIONS,
    SYNCABLE_COLLECTION_SPECS,
    CollectionSyncSpec,
)

EXPECTED_COLLECTIONS = {
    "ocr_data",
    "final_output",
    "pipeline_states",
    "processing_errors",
    "config_snapshots",
    "processing_logs",
}

MD5_COLLECTIONS = {"ocr_data", "final_output"}
UUID_COLLECTIONS = {
    "pipeline_states",
    "processing_errors",
    "config_snapshots",
    "processing_logs",
}


def test_all_six_collections_present() -> None:
    assert set(SYNCABLE_COLLECTION_SPECS.keys()) == EXPECTED_COLLECTIONS
    assert SYNCABLE_COLLECTIONS == EXPECTED_COLLECTIONS
    assert set(COLLECTION_CURSOR_STRATEGIES.keys()) == EXPECTED_COLLECTIONS


def test_md5_collections() -> None:
    for name in MD5_COLLECTIONS:
        spec = SYNCABLE_COLLECTION_SPECS[name]
        assert isinstance(spec, CollectionSyncSpec)
        assert spec.name == name
        assert spec.id_type == "md5_string"


def test_uuid_string_id_collections() -> None:
    for name in UUID_COLLECTIONS:
        spec = SYNCABLE_COLLECTION_SPECS[name]
        assert spec.name == name
        assert spec.id_type == "object_id"


def test_default_collections_to_sync_matches_strategy_keys() -> None:
    assert DEFAULT_COLLECTIONS_TO_SYNC == list(SYNCABLE_COLLECTION_SPECS.keys())
