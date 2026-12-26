"""
cloud_sync — push queued EDDE documents to the shared cloud database via
baseline-cad-api.

Public surface
--------------
Configuration:

    from cloud_sync.config import CloudSyncConfig, CloudSyncConfigError, load_cloud_sync_config

Orchestration:

    from cloud_sync.sync_runner import run_sync, SyncResult, CollectionSyncResult

Collection names (shared contract with baseline-cad-api/org_metadata/sync.py):

    from cloud_sync.collections import SYNCABLE_COLLECTIONS, COLLECTION_CURSOR_STRATEGIES

Run as a script:

    python -m cloud_sync [--config PATH] [--status] [--dry-run] [-v]

Module layout
-------------
collections.py   Syncable collection names (must match the API allowlist)
config.py        [CLOUD_SYNC_SETTINGS] + CLOUD_SYNC_API_TOKEN loading
queue.py         sync_queue / sync_quarantine file layout
serialize.py     datetime/ObjectId -> JSON-safe conversion
client.py        HTTP push to baseline-cad-api's /api/sync/{collection}/batch
sync_runner.py   Orchestration: run_sync / run_sync_for_collection
__main__.py      CLI entry point (python -m cloud_sync)
"""

from .collections import COLLECTION_CURSOR_STRATEGIES, CollectionSyncSpec, SYNCABLE_COLLECTIONS
from .config import CloudSyncConfig, CloudSyncConfigError, load_cloud_sync_config
from .sync_runner import CollectionSyncResult, SyncResult, run_sync

__all__ = [
    "CloudSyncConfig",
    "CloudSyncConfigError",
    "load_cloud_sync_config",
    "COLLECTION_CURSOR_STRATEGIES",
    "SYNCABLE_COLLECTIONS",
    "CollectionSyncSpec",
    "run_sync",
    "SyncResult",
    "CollectionSyncResult",
]
