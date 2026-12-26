"""
Disk queue for EDDE cloud sync.

Extraction writes documents to ``sync_queue/<collection>/<id>.json`` without
waiting for HTTP. Startup, completion, and scheduled drains POST one file at a
time to baseline-cad-api. 2xx deletes the file. 422 moves it to
``sync_quarantine/<collection>/``. Exhausted/time-budgeted failures remain for
the next drain.
"""
from __future__ import annotations

import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal

from . import client, serialize
from .collections import SYNCABLE_COLLECTIONS
from .config import CloudSyncConfig

_logger = logging.getLogger(__name__)

QUEUE_DIRNAME = "sync_queue"
QUARANTINE_DIRNAME = "sync_quarantine"
DRAIN_LOCK_FILENAME = ".cloud_sync_drain.lock"

PushOutcome = Literal["synced", "quarantined", "retry", "auth"]


def persist_base(cfg: CloudSyncConfig) -> Path:
    """Parent directory under which ``sync_queue/<collection>/`` is created.

    Empty ``sync_queue_dir`` → ``config_dir``. Absolute paths are used as-is.
    Relative paths are resolved against ``config_dir`` (not process cwd).
    """
    if cfg.sync_queue_dir:
        base = Path(cfg.sync_queue_dir)
        if not base.is_absolute():
            base = Path(cfg.config_dir) / base
        return base.resolve()
    return Path(cfg.config_dir).resolve()


def queue_dir(cfg: CloudSyncConfig, collection_name: str) -> Path:
    path = persist_base(cfg) / QUEUE_DIRNAME / collection_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def quarantine_dir(cfg: CloudSyncConfig, collection_name: str) -> Path:
    path = persist_base(cfg) / QUARANTINE_DIRNAME / collection_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def queued_files(cfg: CloudSyncConfig, collection_name: str) -> list[Path]:
    directory = persist_base(cfg) / QUEUE_DIRNAME / collection_name
    if not directory.is_dir():
        return []
    return sorted(
        (path for path in directory.glob("*.json") if path.is_file()),
        key=lambda path: (path.stat().st_mtime, path.name),
    )


def quarantined_files(cfg: CloudSyncConfig, collection_name: str) -> list[Path]:
    directory = persist_base(cfg) / QUARANTINE_DIRNAME / collection_name
    if not directory.is_dir():
        return []
    return sorted(path for path in directory.glob("*.json") if path.is_file())


def enqueue_document(
    cfg: CloudSyncConfig,
    collection_name: str,
    document: dict[str, Any],
) -> Path:
    """Write one JSON-safe document atomically and return its queue path."""
    safe = serialize.to_json_safe(document)
    doc_id = safe.get("_id")
    if not isinstance(doc_id, str) or not doc_id:
        raise ValueError(f"Document for {collection_name!r} is missing a non-empty string _id")
    path = queue_dir(cfg, collection_name) / f"{doc_id}.json"
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(safe, default=str), encoding="utf-8")
    tmp_path.replace(path)
    return path


def _state_path(queue_path: Path) -> Path:
    return queue_path.with_suffix(".state")


def _record_failure(queue_path: Path, error: Exception) -> None:
    state_path = _state_path(queue_path)
    state: dict[str, Any] = {}
    try:
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        state = {}
    state["attempt_count"] = int(state.get("attempt_count", 0)) + 1
    state["last_attempt_at"] = time.time()
    state["last_error"] = str(error)[:1000]
    try:
        tmp_path = state_path.with_suffix(".state.tmp")
        tmp_path.write_text(json.dumps(state), encoding="utf-8")
        tmp_path.replace(state_path)
    except OSError as exc:
        _logger.warning("Could not update queue state for %s: %s", queue_path, exc)


def _remove_state(queue_path: Path) -> None:
    try:
        _state_path(queue_path).unlink(missing_ok=True)
    except OSError:
        pass


def _quarantine_file(cfg: CloudSyncConfig, collection_name: str, queue_path: Path) -> None:
    dest = quarantine_dir(cfg, collection_name) / queue_path.name
    state_path = _state_path(queue_path)
    try:
        queue_path.replace(dest)
        if state_path.exists():
            state_path.replace(dest.with_suffix(".state"))
    except OSError as exc:
        _logger.warning("Could not quarantine %s: %s", queue_path, exc)


def try_push_file(
    cfg: CloudSyncConfig,
    collection_name: str,
    queue_path: Path,
    *,
    deadline: float | None = None,
) -> PushOutcome:
    """POST one queued document with bounded retries.

    Authentication failures are retained without same-run retries because only
    an operator/configuration change can repair them.
    """
    try:
        payload = json.loads(queue_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _logger.warning("Could not read queued document %s: %s — quarantining", queue_path, exc)
        _quarantine_file(cfg, collection_name, queue_path)
        return "quarantined"

    if not isinstance(payload, dict):
        _logger.warning("Queued document %s is not a JSON object — quarantining", queue_path)
        _quarantine_file(cfg, collection_name, queue_path)
        return "quarantined"

    max_attempts = max(1, cfg.max_attempts_per_run)
    tagged_payload = {
        **payload,
        "source_node_id": cfg.node_id,
        "synced_at": datetime.now(timezone.utc).isoformat(),
    }
    for attempt in range(max_attempts):
        try:
            client.push_batch(cfg, collection_name, [tagged_payload])
            break
        except client.CloudSyncUnprocessableError as exc:
            _record_failure(queue_path, exc)
            _logger.error(
                "cloud_sync | collection=%s file=%s rejected (422) — quarantined | %s",
                collection_name,
                queue_path.name,
                exc,
            )
            _quarantine_file(cfg, collection_name, queue_path)
            return "quarantined"
        except client.CloudSyncClientError as exc:
            _record_failure(queue_path, exc)
            attempts_left = attempt + 1 < max_attempts
            auth_failure = exc.status_code in {401, 403}
            if auth_failure:
                _logger.warning(
                    "cloud_sync | collection=%s file=%s retained after auth failure | %s",
                    collection_name,
                    queue_path.name,
                    exc,
                )
                return "auth"
            if not attempts_left:
                _logger.warning(
                    "cloud_sync | collection=%s file=%s retained after failure | %s",
                    collection_name,
                    queue_path.name,
                    exc,
                )
                return "retry"

            backoff_index = min(attempt, len(cfg.retry_backoff_seconds) - 1)
            delay = (
                cfg.retry_backoff_seconds[backoff_index]
                if cfg.retry_backoff_seconds
                else 0.0
            )
            if deadline is not None and time.monotonic() + delay >= deadline:
                return "retry"
            if delay:
                time.sleep(delay)

    try:
        queue_path.unlink()
    except OSError as exc:
        _logger.warning("Posted document but could not delete queue file %s: %s", queue_path, exc)
    _remove_state(queue_path)
    _logger.info(
        "cloud_sync | collection=%s file=%s synced",
        collection_name,
        queue_path.name,
    )
    return "synced"


def enqueue_for_sync(
    cfg: CloudSyncConfig,
    collection_name: str,
    document: dict[str, Any],
) -> str | None:
    """Durably enqueue one document without blocking extraction on HTTP."""
    if not cfg.enabled:
        return None
    if collection_name not in SYNCABLE_COLLECTIONS:
        _logger.warning("cloud_sync | refusing to enqueue unknown collection %r", collection_name)
        return None
    path = enqueue_document(cfg, collection_name, document)
    doc_id = serialize.to_json_safe(document).get("_id")
    return str(doc_id) if doc_id else path.stem


def enqueue_and_push(
    cfg: CloudSyncConfig,
    collection_name: str,
    document: dict[str, Any],
) -> str | None:
    """Backward-compatible alias; enqueue is intentionally non-blocking."""
    return enqueue_for_sync(cfg, collection_name, document)


@contextmanager
def drain_lock(cfg: CloudSyncConfig) -> Iterator[bool]:
    """Prevent cron and an EDDE process from draining the same queue together."""
    lock_path = persist_base(cfg) / DRAIN_LOCK_FILENAME
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    stale_after = max(300.0, cfg.drain_time_budget_seconds * 2)
    acquired = False

    for _ in range(2):
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(f"{os.getpid()} {time.time()}\n")
            acquired = True
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale_after:
                    lock_path.unlink()
                    continue
            except (OSError, FileNotFoundError):
                continue
            break

    try:
        yield acquired
    finally:
        if acquired:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass


def drain_collection(
    cfg: CloudSyncConfig,
    collection_name: str,
    *,
    deadline: float | None = None,
) -> tuple[int, int, bool]:
    """Push every queued file for one collection.

    Returns (synced_count, quarantined_count, had_retryable_error).
    """
    synced = 0
    quarantined = 0
    had_retryable = False
    deadline = deadline or (time.monotonic() + cfg.drain_time_budget_seconds)
    for queue_path in queued_files(cfg, collection_name):
        if time.monotonic() >= deadline:
            had_retryable = True
            break
        outcome = try_push_file(
            cfg, collection_name, queue_path, deadline=deadline
        )
        if outcome == "synced":
            synced += 1
        elif outcome == "quarantined":
            quarantined += 1
        elif outcome == "auth":
            had_retryable = True
            break
        else:
            had_retryable = True
    return synced, quarantined, had_retryable
