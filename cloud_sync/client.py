"""
HTTP client for pushing batches of documents to baseline-cad-api's
/api/sync/{collection_name}/batch ingest endpoint.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

from .config import CloudSyncConfig


class CloudSyncClientError(RuntimeError):
    """Raised on a network error or retryable non-2xx response.

    Callers must leave the queued file in place so the same document is
    retried (idempotent upserts make a resent POST safe).
    """

    def __init__(self, message: str, *, status_code: int | None = None):
        super().__init__(message)
        self.status_code = status_code


class CloudSyncUnprocessableError(CloudSyncClientError):
    """Raised on HTTP 422 — the document must be quarantined, not retried."""


@dataclass(frozen=True)
class BatchPushResult:
    accepted: bool
    upserted_count: int
    matched_count: int
    status_code: int
    detail: str | None = None


def push_batch(
    cfg: CloudSyncConfig,
    collection_name: str,
    documents: list[dict[str, Any]],
    *,
    timeout: float | None = None,
) -> BatchPushResult:
    """POST a batch of JSON-safe documents to the cloud sync ingest endpoint.

    Raises CloudSyncUnprocessableError on HTTP 422 (quarantine). Raises
    CloudSyncClientError on a connection error/timeout or any other non-2xx
    (retry). On success, returns a BatchPushResult.
    """
    url = f"{cfg.cloud_sync_api_url}/api/sync/{collection_name}/batch"
    headers = {"Authorization": f"Bearer {cfg.api_token}"}
    payload = {
        "documents": documents,
        "source_node_id": cfg.node_id,
        "synced_at": datetime.now(timezone.utc).isoformat(),
    }
    request_timeout = timeout if timeout is not None else cfg.request_timeout_seconds

    with httpx.Client(timeout=request_timeout) as client:
        try:
            response = client.post(url, json=payload, headers=headers)
        except httpx.RequestError as exc:
            raise CloudSyncClientError(
                f"cloud_sync request to {url} failed: {exc}"
            ) from exc

    if not response.is_success:
        detail = _read_error_detail(response)
        message = f"cloud_sync push to {url} returned HTTP {response.status_code}: {detail}"
        if response.status_code == 422:
            raise CloudSyncUnprocessableError(message, status_code=422)
        raise CloudSyncClientError(message, status_code=response.status_code)

    body = response.json()
    return BatchPushResult(
        accepted=True,
        upserted_count=int(body.get("upserted_count", 0)),
        matched_count=int(body.get("matched_count", 0)),
        status_code=response.status_code,
        detail=None,
    )


def _read_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        text = response.text
        return text[:500] if text else response.reason_phrase
    detail = payload.get("detail") if isinstance(payload, dict) else None
    return str(detail or payload)
