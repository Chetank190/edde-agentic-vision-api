# Ported from edde-api tests/test_cloud_sync_client.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Unit tests for cloud_sync.client.push_batch.

httpx.Client.post is mocked -- no real network calls.
"""
from __future__ import annotations

from unittest.mock import patch

import httpx
import pytest

from cloud_sync.client import BatchPushResult, CloudSyncClientError, CloudSyncUnprocessableError, push_batch
from cloud_sync.config import CloudSyncConfig


def _make_config() -> CloudSyncConfig:
    return CloudSyncConfig(
        enabled=True,
        node_id="desktop-01",
        cloud_sync_api_url="https://example.ondigitalocean.app",
        collections_to_sync=["ocr_data"],
        sync_batch_size=1,
        api_token="secret-token",
        request_timeout_seconds=5.0,
        config_dir=".",
        sync_queue_dir="",
    )


def _response(status_code: int, json_body: dict | None = None, text: str | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://example.ondigitalocean.app/api/sync/ocr_data/batch")
    if json_body is not None:
        return httpx.Response(status_code, json=json_body, request=request)
    return httpx.Response(status_code, text=text or "", request=request)


def test_push_batch_success() -> None:
    cfg = _make_config()
    response_body = {
        "database": "engineering_drawings",
        "collection": "ocr_data",
        "accepted": 2,
        "upserted_count": 2,
        "matched_count": 0,
        "modified_count": 0,
    }

    with patch("httpx.Client.post", return_value=_response(200, response_body)) as mock_post:
        result = push_batch(cfg, "ocr_data", [{"_id": "a"}, {"_id": "b"}])

    assert result == BatchPushResult(accepted=True, upserted_count=2, matched_count=0, status_code=200, detail=None)
    mock_post.assert_called_once()


def test_push_batch_sends_correct_url_headers_and_payload() -> None:
    cfg = _make_config()
    response_body = {
        "database": "engineering_drawings",
        "collection": "ocr_data",
        "accepted": 0,
        "upserted_count": 0,
        "matched_count": 0,
        "modified_count": 0,
    }

    with patch("httpx.Client.post", return_value=_response(200, response_body)) as mock_post:
        push_batch(cfg, "ocr_data", [{"_id": "a"}])

    args, kwargs = mock_post.call_args
    url = args[0] if args else kwargs["url"]
    assert url == "https://example.ondigitalocean.app/api/sync/ocr_data/batch"
    assert kwargs["headers"]["Authorization"] == "Bearer secret-token"
    payload = kwargs["json"]
    assert payload["documents"] == [{"_id": "a"}]
    assert payload["source_node_id"] == "desktop-01"
    assert "synced_at" in payload


def test_push_batch_non_2xx_raises_with_detail() -> None:
    cfg = _make_config()

    with patch("httpx.Client.post", return_value=_response(401, {"detail": "Invalid bearer token"})):
        with pytest.raises(CloudSyncClientError) as exc_info:
            push_batch(cfg, "ocr_data", [{"_id": "a"}])

    assert "Invalid bearer token" in str(exc_info.value)


def test_push_batch_network_error_raises() -> None:
    cfg = _make_config()

    with patch("httpx.Client.post", side_effect=httpx.ConnectError("connection refused")):
        with pytest.raises(CloudSyncClientError):
            push_batch(cfg, "ocr_data", [{"_id": "a"}])


def test_push_batch_422_raises_unprocessable() -> None:
    cfg = _make_config()

    with patch("httpx.Client.post", return_value=_response(422, {"detail": "missing _id"})):
        with pytest.raises(CloudSyncUnprocessableError) as exc_info:
            push_batch(cfg, "ocr_data", [{"_id": ""}])

    assert "missing _id" in str(exc_info.value)
    assert isinstance(exc_info.value, CloudSyncClientError)
