"""
Syncable-collection table for cloud_sync.

This is the single source of truth (on the EDDE side) for which collections
are POSTed to baseline-cad-api.

The cloud side (baseline-cad-api/org_metadata/sync.py) maintains an
independent name-only list of the same six collections
(SYNCABLE_COLLECTIONS / MD5_ID_COLLECTIONS / OBJECT_ID_AS_STRING_COLLECTIONS).
If you add, remove, or rename a collection here, check that module too.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class CollectionSyncSpec:
    """Describes one collection that EDDE may enqueue for cloud ingest."""

    name: str
    id_type: Literal["md5_string", "object_id"]


SYNCABLE_COLLECTION_SPECS: dict[str, CollectionSyncSpec] = {
    "ocr_data": CollectionSyncSpec("ocr_data", "md5_string"),
    "final_output": CollectionSyncSpec("final_output", "md5_string"),
    "pipeline_states": CollectionSyncSpec("pipeline_states", "object_id"),
    "processing_errors": CollectionSyncSpec("processing_errors", "object_id"),
    "config_snapshots": CollectionSyncSpec("config_snapshots", "object_id"),
    "processing_logs": CollectionSyncSpec("processing_logs", "object_id"),
}

SYNCABLE_COLLECTIONS: frozenset[str] = frozenset(SYNCABLE_COLLECTION_SPECS.keys())

# Alias kept so existing imports of COLLECTION_CURSOR_STRATEGIES still resolve
# to the same six collection names (cursor pagination was removed with local Mongo).
COLLECTION_CURSOR_STRATEGIES = SYNCABLE_COLLECTION_SPECS

DEFAULT_COLLECTIONS_TO_SYNC: list[str] = list(SYNCABLE_COLLECTION_SPECS.keys())
