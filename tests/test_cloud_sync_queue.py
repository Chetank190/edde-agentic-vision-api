# Ported from edde-api tests/test_cloud_sync_queue.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Tests for cloud_sync.queue: enqueue, 2xx delete, 422 quarantine, 503 retry."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from cloud_sync.client import BatchPushResult, CloudSyncClientError, CloudSyncUnprocessableError
from cloud_sync.config import CloudSyncConfig
from cloud_sync import queue as queue_module
from cloud_sync.queue import (
    drain_collection,
    drain_lock,
    enqueue_and_push,
    enqueue_document,
    queued_files,
    quarantined_files,
    try_push_file,
)
from cloud_sync.sync_runner import run_sync, run_sync_for_collection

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


def test_enqueue_writes_json_under_collection(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc", "image_path": "a.tif"})
    assert path.name == "abc.json"
    assert path.parent.name == "ocr_data"
    assert path.parent.parent.name == "sync_queue"
    assert queued_files(cfg, "ocr_data") == [path]


def test_enqueue_for_sync_does_not_post_during_processing(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    with patch("cloud_sync.client.push_batch") as mock_push:
        doc_id = queue_module.enqueue_for_sync(cfg, "ocr_data", {"_id": "abc"})

    assert doc_id == "abc"
    mock_push.assert_not_called()
    assert [path.stem for path in queued_files(cfg, "ocr_data")] == ["abc"]


def test_try_push_200_deletes_file(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})
    with patch("cloud_sync.client.push_batch", return_value=SUCCESS_RESULT):
        assert try_push_file(cfg, "ocr_data", path) == "synced"
    assert queued_files(cfg, "ocr_data") == []
    assert quarantined_files(cfg, "ocr_data") == []


def test_try_push_stamps_document_with_node_and_sync_time(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})
    captured = {}

    def capture(cfg_arg, collection_name, documents):
        captured["document"] = documents[0]
        return SUCCESS_RESULT

    with patch("cloud_sync.client.push_batch", side_effect=capture):
        assert try_push_file(cfg, "ocr_data", path) == "synced"

    assert captured["document"]["source_node_id"] == "desktop-01"
    assert isinstance(captured["document"]["synced_at"], str)
    assert captured["document"]["synced_at"]


def test_try_push_422_quarantines(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})
    with patch(
        "cloud_sync.client.push_batch",
        side_effect=CloudSyncUnprocessableError("HTTP 422"),
    ):
        assert try_push_file(cfg, "ocr_data", path) == "quarantined"
    assert queued_files(cfg, "ocr_data") == []
    assert len(quarantined_files(cfg, "ocr_data")) == 1


def test_try_push_503_leaves_file(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})
    with patch(
        "cloud_sync.client.push_batch",
        side_effect=CloudSyncClientError("HTTP 503"),
    ):
        assert try_push_file(cfg, "ocr_data", path) == "retry"
    assert queued_files(cfg, "ocr_data") == [path]
    state = path.with_suffix(".state").read_text(encoding="utf-8")
    assert '"attempt_count": 1' in state
    assert "HTTP 503" in state


def test_try_push_retries_retryable_failure_up_to_configured_attempts(
    tmp_path: Path,
) -> None:
    cfg = _make_config(
        tmp_path,
        max_attempts_per_run=3,
        retry_backoff_seconds=(2.0, 5.0),
    )
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})

    with patch(
        "cloud_sync.client.push_batch",
        side_effect=[
            CloudSyncClientError("HTTP 503", status_code=503),
            CloudSyncClientError("HTTP 503", status_code=503),
            SUCCESS_RESULT,
        ],
    ) as mock_push, patch("cloud_sync.queue.time.sleep") as mock_sleep:
        assert try_push_file(cfg, "ocr_data", path) == "synced"

    assert mock_push.call_count == 3
    assert [call.args[0] for call in mock_sleep.call_args_list] == [2.0, 5.0]
    assert queued_files(cfg, "ocr_data") == []


def test_try_push_does_not_retry_auth_failure(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, max_attempts_per_run=3)
    path = enqueue_document(cfg, "ocr_data", {"_id": "abc"})

    with patch(
        "cloud_sync.client.push_batch",
        side_effect=CloudSyncClientError("HTTP 401", status_code=401),
    ) as mock_push, patch("cloud_sync.queue.time.sleep") as mock_sleep:
        assert try_push_file(cfg, "ocr_data", path) == "auth"

    mock_push.assert_called_once()
    mock_sleep.assert_not_called()
    assert queued_files(cfg, "ocr_data") == [path]


def test_auth_failure_stops_collection_drain_without_hammering_api(
    tmp_path: Path,
) -> None:
    cfg = _make_config(tmp_path, max_attempts_per_run=3)
    enqueue_document(cfg, "ocr_data", {"_id": "first"})
    enqueue_document(cfg, "ocr_data", {"_id": "second"})

    with patch(
        "cloud_sync.client.push_batch",
        side_effect=CloudSyncClientError("HTTP 401", status_code=401),
    ) as mock_push:
        synced, quarantined, had_retryable = drain_collection(cfg, "ocr_data")

    mock_push.assert_called_once()
    assert (synced, quarantined, had_retryable) == (0, 0, True)
    assert len(queued_files(cfg, "ocr_data")) == 2


def test_queued_files_are_oldest_first(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    older = enqueue_document(cfg, "ocr_data", {"_id": "z-old"})
    newer = enqueue_document(cfg, "ocr_data", {"_id": "a-new"})
    older.touch()
    newer.touch()
    older_time = older.stat().st_mtime - 10
    import os

    os.utime(older, (older_time, older_time))

    assert queued_files(cfg, "ocr_data") == [older, newer]


def test_drain_time_budget_leaves_files_for_next_run(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, drain_time_budget_seconds=0)
    enqueue_document(cfg, "ocr_data", {"_id": "abc"})

    with patch("cloud_sync.client.push_batch") as mock_push:
        synced, quarantined, had_retryable = drain_collection(cfg, "ocr_data")

    mock_push.assert_not_called()
    assert (synced, quarantined, had_retryable) == (0, 0, True)
    assert len(queued_files(cfg, "ocr_data")) == 1


def test_drain_lock_prevents_overlap_and_releases(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    with drain_lock(cfg) as first_acquired:
        with drain_lock(cfg) as second_acquired:
            assert first_acquired is True
            assert second_acquired is False

    with drain_lock(cfg) as acquired_after_release:
        assert acquired_after_release is True


def test_drain_retries_then_deletes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    enqueue_document(cfg, "ocr_data", {"_id": "abc"})
    with patch(
        "cloud_sync.client.push_batch",
        side_effect=CloudSyncClientError("HTTP 503"),
    ):
        result = run_sync_for_collection(cfg, "ocr_data")
    assert result.status == "error"
    assert len(queued_files(cfg, "ocr_data")) == 1

    with patch("cloud_sync.client.push_batch", return_value=SUCCESS_RESULT):
        result = run_sync_for_collection(cfg, "ocr_data")
    assert result.status == "synced"
    assert result.docs_synced == 1
    assert queued_files(cfg, "ocr_data") == []


def test_enqueue_and_push_disabled_is_noop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=False)
    with patch("cloud_sync.client.push_batch") as mock_push:
        assert enqueue_and_push(cfg, "ocr_data", {"_id": "abc"}) is None
    mock_push.assert_not_called()
    assert queued_files(cfg, "ocr_data") == []


def test_enqueue_and_push_compatibility_alias_is_non_blocking(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    with patch("cloud_sync.client.push_batch") as mock_push:
        assert enqueue_and_push(cfg, "ocr_data", {"_id": "abc"}) == "abc"

    mock_push.assert_not_called()


def test_run_sync_disabled_is_noop(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, enabled=False)
    with patch("cloud_sync.client.push_batch") as mock_push:
        result = run_sync(cfg)
    mock_push.assert_not_called()
    assert result.per_collection == []
    assert result.had_errors is False


def test_run_sync_skips_when_another_process_holds_drain_lock(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    with patch("cloud_sync.sync_runner.sync_queue.drain_lock") as mock_lock, patch(
        "cloud_sync.client.push_batch"
    ) as mock_push:
        mock_lock.return_value.__enter__.return_value = False
        result = run_sync(cfg)

    mock_push.assert_not_called()
    assert [item.status for item in result.per_collection] == ["busy"]
    assert result.had_errors is False


def test_run_sync_unknown_collection_skipped(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    result = run_sync_for_collection(cfg, "not_a_real_collection")
    assert result.status == "skipped_unconfigured"


def test_run_sync_isolates_collection_errors(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path, collections_to_sync=["ocr_data", "pipeline_states"])
    enqueue_document(cfg, "ocr_data", {"_id": "ocr1"})
    enqueue_document(cfg, "pipeline_states", {"_id": "ps1"})

    def push_side_effect(cfg_arg, collection_name, documents, **kwargs):
        if collection_name == "ocr_data":
            raise CloudSyncClientError("ocr_data push failed")
        return SUCCESS_RESULT

    with patch("cloud_sync.client.push_batch", side_effect=push_side_effect):
        result = run_sync(cfg)

    by_name = {item.collection_name: item for item in result.per_collection}
    assert by_name["ocr_data"].status == "error"
    assert by_name["pipeline_states"].status == "synced"
    assert result.had_errors is True
    assert result.total_synced == 1
