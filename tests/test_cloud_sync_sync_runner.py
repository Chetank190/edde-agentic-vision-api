# Ported from edde-api tests/test_cloud_sync_sync_runner.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Unit tests for cloud_sync.sync_runner (file-queue drain)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from cloud_sync.client import BatchPushResult, CloudSyncClientError
from cloud_sync.config import CloudSyncConfig
from cloud_sync.queue import enqueue_document, queued_files
from cloud_sync.sync_runner import run_sync_for_collection

SUCCESS_RESULT = BatchPushResult(
    accepted=True, upserted_count=1, matched_count=0, status_code=200, detail=None
)


def _make_config(tmp_path: Path, **overrides) -> CloudSyncConfig:
    base = dict(
        enabled=True,
        node_id="desktop-01",
        cloud_sync_api_url="https://example.ondigitalocean.app",
        collections_to_sync=["ocr_data"],
        sync_batch_size=1,
        api_token="secret-token",
        request_timeout_seconds=5.0,
        config_dir=str(tmp_path),
        sync_queue_dir="",
        max_attempts_per_run=1,
    )
    base.update(overrides)
    return CloudSyncConfig(**base)


def test_run_sync_for_collection_no_new_docs(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    with patch("cloud_sync.client.push_batch") as mock_push:
        result = run_sync_for_collection(cfg, "ocr_data")
    mock_push.assert_not_called()
    assert result.status == "no_new_docs"
    assert result.docs_synced == 0


def test_run_sync_for_collection_pushes_one_file_per_document(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    enqueue_document(cfg, "ocr_data", {"_id": "doc0", "processing_timestamp": "2026-06-15T10:00:00"})
    enqueue_document(cfg, "ocr_data", {"_id": "doc1", "processing_timestamp": "2026-06-15T11:00:00"})

    with patch("cloud_sync.client.push_batch", return_value=SUCCESS_RESULT) as mock_push:
        result = run_sync_for_collection(cfg, "ocr_data")

    assert result.status == "synced"
    assert result.docs_synced == 2
    assert mock_push.call_count == 2
    for call in mock_push.call_args_list:
        documents = call.args[2]
        assert len(documents) == 1


def test_run_sync_for_collection_retryable_failure_leaves_remaining(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    enqueue_document(cfg, "ocr_data", {"_id": "doc0"})
    enqueue_document(cfg, "ocr_data", {"_id": "doc1"})

    with patch(
        "cloud_sync.client.push_batch",
        side_effect=[SUCCESS_RESULT, CloudSyncClientError("boom")],
    ):
        result = run_sync_for_collection(cfg, "ocr_data")

    assert result.status == "error"
    assert result.docs_synced == 1
    assert "boom" in (result.error or "") or result.error
    remaining = queued_files(cfg, "ocr_data")
    assert [path.stem for path in remaining] == ["doc1"]
