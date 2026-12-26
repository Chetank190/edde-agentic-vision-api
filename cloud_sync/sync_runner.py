"""
Sync orchestration for cloud_sync.

run_sync() drains the on-disk queue for each configured collection, posting
one document per HTTP request to baseline-cad-api.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

from . import queue as sync_queue
from .collections import SYNCABLE_COLLECTIONS
from .config import CloudSyncConfig, load_cloud_sync_config

_logger = logging.getLogger(__name__)

CollectionSyncStatus = Literal[
    "synced", "no_new_docs", "skipped_unconfigured", "busy", "error"
]


@dataclass(frozen=True)
class CollectionSyncResult:
    collection_name: str
    status: CollectionSyncStatus
    docs_synced: int
    quarantined_count: int = 0
    error: str | None = None


@dataclass(frozen=True)
class SyncResult:
    node_id: str
    started_at: datetime
    finished_at: datetime
    per_collection: list[CollectionSyncResult] = field(default_factory=list)

    @property
    def total_synced(self) -> int:
        return sum(result.docs_synced for result in self.per_collection)

    @property
    def had_errors(self) -> bool:
        return any(result.status == "error" for result in self.per_collection)


def run_sync_for_collection(
    cfg: CloudSyncConfig,
    collection_name: str,
    *,
    deadline: float | None = None,
) -> CollectionSyncResult:
    """Drain the file queue for one collection."""
    if collection_name not in SYNCABLE_COLLECTIONS:
        return CollectionSyncResult(
            collection_name=collection_name,
            status="skipped_unconfigured",
            docs_synced=0,
            error=f"unknown collection: {collection_name!r}",
        )

    pending_before = len(sync_queue.queued_files(cfg, collection_name))
    synced, quarantined, had_retryable = sync_queue.drain_collection(
        cfg, collection_name, deadline=deadline
    )

    if had_retryable:
        status: CollectionSyncStatus = "error"
        error_message = "one or more documents left in the queue after a retryable push failure"
    elif pending_before == 0:
        status = "no_new_docs"
        error_message = None
    else:
        status = "synced"
        error_message = None

    return CollectionSyncResult(
        collection_name=collection_name,
        status=status,
        docs_synced=synced,
        quarantined_count=quarantined,
        error=error_message,
    )


def run_sync(cfg: CloudSyncConfig | None = None) -> SyncResult:
    """Run one drain pass over cfg.collections_to_sync.

    A no-op (empty per_collection) if cfg.enabled is False.
    """
    cfg = cfg or load_cloud_sync_config()
    started_at = datetime.now(timezone.utc)

    if not cfg.enabled:
        _logger.info("cloud_sync | disabled (enable_cloud_sync=0); no-op")
        return SyncResult(node_id=cfg.node_id, started_at=started_at, finished_at=datetime.now(timezone.utc))

    with sync_queue.drain_lock(cfg) as acquired:
        if not acquired:
            _logger.info("cloud_sync | queue drain skipped; another process holds the lock")
            per_collection = [
                CollectionSyncResult(
                    collection_name=name,
                    status="busy",
                    docs_synced=0,
                )
                for name in cfg.collections_to_sync
            ]
        else:
            deadline = time.monotonic() + cfg.drain_time_budget_seconds
            per_collection = []
            for collection_name in cfg.collections_to_sync:
                result = run_sync_for_collection(
                    cfg, collection_name, deadline=deadline
                )
                per_collection.append(result)
                _logger.info(
                    "cloud_sync | collection=%s status=%s docs_synced=%d quarantined=%d%s",
                    result.collection_name,
                    result.status,
                    result.docs_synced,
                    result.quarantined_count,
                    f" error={result.error}" if result.error else "",
                )

    finished_at = datetime.now(timezone.utc)
    result = SyncResult(
        node_id=cfg.node_id,
        started_at=started_at,
        finished_at=finished_at,
        per_collection=per_collection,
    )
    _logger.info(
        "cloud_sync | run complete | node_id=%s total_synced=%d had_errors=%s duration_seconds=%.2f",
        result.node_id,
        result.total_synced,
        result.had_errors,
        (finished_at - started_at).total_seconds(),
    )
    return result
