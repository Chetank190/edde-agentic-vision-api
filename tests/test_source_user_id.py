# Ported from edde-api tests/test_source_user_id.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""mongodb_utils: every queued document carries the wizard user's source_user_id when the run has one.

The EDDE server sets EDDE_SOURCE_USER_ID = "wiz-<Echo user id>" for a batch a wizard user submitted
(edde_server.attribution); desktop runs and older batches have none. learning/24 in echo-data-wizard.
"""
from __future__ import annotations

from unittest.mock import patch

import mongodb_utils
from cloud_sync.config import CloudSyncConfig
from edde_server import attribution
from mongodb_utils import MongoDBManager

USER = "wiz-6a1b2c3d4e5f60718293a4b5"


def _manager(tmp_path):
    cfg = CloudSyncConfig(
        enabled=True, node_id="lucernix-server1", cloud_sync_api_url="https://example.ondigitalocean.app",
        collections_to_sync=["ocr_data", "final_output", "pipeline_states", "processing_errors"],
        sync_batch_size=1, api_token="secret-token", request_timeout_seconds=5.0,
        config_dir=str(tmp_path), sync_queue_dir="",
    )
    return MongoDBManager(cfg)


def _queued(manager, document):
    captured = {}

    def capture(cfg, collection, doc):
        captured["doc"] = doc
        return doc["_id"]

    with patch("mongodb_utils.enqueue_for_sync", side_effect=capture):
        assert manager._persist("final_output", document) == "d1"
    return captured["doc"]


def test_the_runs_user_is_stamped_on_the_document(tmp_path, monkeypatch):
    monkeypatch.setenv("EDDE_SOURCE_USER_ID", USER)
    original = {"_id": "d1", "final_data": []}
    queued = _queued(_manager(tmp_path), original)
    assert queued["source_user_id"] == USER
    assert "source_user_id" not in original  # the caller's dict is not changed


def test_no_user_no_field(tmp_path, monkeypatch):
    monkeypatch.delenv("EDDE_SOURCE_USER_ID", raising=False)
    assert "source_user_id" not in _queued(_manager(tmp_path), {"_id": "d1"})
    monkeypatch.setenv("EDDE_SOURCE_USER_ID", "   ")
    assert "source_user_id" not in _queued(_manager(tmp_path), {"_id": "d1"})


def test_the_pipeline_reads_the_variable_the_server_sets():
    assert mongodb_utils.SOURCE_USER_ENV == attribution.ENV_SOURCE_USER_ID
