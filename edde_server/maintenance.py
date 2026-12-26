"""Startup recovery, retention (TTL) and the periodic cloud-sync drain (learning/16 §5.8-5.9)."""
from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Callable, List, Optional

from .rows import read_rows, source_file_for
from .settings import ServerSettings, resized_dir_for
from .store import TERMINAL_BATCH_STATES, BatchStore, utc_now
from .worker import restore_broken_workbooks

_logger = logging.getLogger(__name__)
_ALL_ROWS = 10**12


def recover(store: BatchStore) -> List[str]:
    """After a restart: close cut waves, restore broken workbooks, re-queue their files."""
    touched = []
    for batch in store.list():
        if batch.get("status") in TERMINAL_BATCH_STATES:
            continue
        files = batch.get("files") or {}
        waves = batch.get("waves") or []
        cut = waves[-1] if waves and not waves[-1].get("ended_at") else None
        if not cut and not any(f.get("state") == "processing" for f in files.values()):
            continue
        batch_id = batch["batch_id"]
        done, last = set(), None
        if cut:
            work = store.work_dir(batch_id, batch["folder_name"])
            restore_broken_workbooks(store.runs_dir(batch_id) / str(cut["n"]) / "backup", work)
            # Rows the cut run already wrote: those files are done (EDDE's resume
            # would skip them now, so they would never get a row again).
            rows, last = read_rows(store.rows_path(batch_id), after=int(cut.get("rows_before") or 0), limit=_ALL_ROWS)
            done = {source_file_for(row, batch) for _, row in rows} - {None}

        def fn(b):
            if b["waves"] and not b["waves"][-1].get("ended_at"):
                b["waves"][-1].update(ended_at=utc_now(), interrupted=True)
                if last is not None:
                    b["waves"][-1]["rows_after"] = last
            for rel, info in b["files"].items():
                if rel in done:
                    info.update(state="done", error=None)
                elif info.get("state") == "processing":
                    info["state"] = "queued"
            if last is not None:
                b["rows_count"] = last

        store.update(batch_id, fn)
        touched.append(batch_id)
        _logger.info("Recovered batch %s after restart | done=%d", batch_id, len(done))
    return touched


def _parse(ts: Optional[str]) -> Optional[datetime]:
    try:
        value = datetime.fromisoformat(str(ts))
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def expired_batches(store: BatchStore, ttl_days: int, now: datetime) -> List[str]:
    cutoff = now - timedelta(days=ttl_days)
    expired = []
    for batch in store.list():
        if batch.get("status") not in TERMINAL_BATCH_STATES:
            continue
        stamp = _parse(batch.get("completed_at")) or _parse(batch.get("updated_at"))
        if stamp is not None and stamp < cutoff:
            expired.append(batch["batch_id"])
    return expired


def cleanup_expired(store: BatchStore, settings: ServerSettings, now: Optional[datetime] = None) -> List[str]:
    ids = expired_batches(store, settings.ttl_days, now or datetime.now(timezone.utc))
    for batch_id in ids:
        store.delete(batch_id, [resized_dir_for(settings, batch_id)])
        _logger.info("Deleted expired batch %s (TTL %d days)", batch_id, settings.ttl_days)
    return ids


def drain_cloud_sync(settings: ServerSettings, run: Optional[Callable] = None):
    """One cloud_sync drain of the server's sync_queue (skipped when cloud sync is off)."""
    try:
        from cloud_sync.config import load_cloud_sync_config

        cfg = load_cloud_sync_config(settings.base_config)
        if not cfg.enabled:
            return None
        if run is None:
            from cloud_sync.sync_runner import run_sync as run
        return run(cfg)
    except Exception as exc:  # noqa: BLE001 - a drain failure retries next interval
        _logger.warning("Cloud sync drain failed: %s", exc)
        return None


async def maintenance_loop(
    settings: ServerSettings,
    store: BatchStore,
    stop: asyncio.Event,
    *,
    ttl_every_s: float = 3600,
    tick_s: float = 30,
) -> None:
    next_ttl = 0.0
    next_sync = time.monotonic() + settings.sync_interval_s
    while not stop.is_set():
        now = time.monotonic()
        try:
            if now >= next_ttl:
                next_ttl = now + ttl_every_s
                await asyncio.to_thread(cleanup_expired, store, settings)
            if now >= next_sync:
                next_sync = now + settings.sync_interval_s
                await asyncio.to_thread(drain_cloud_sync, settings)
        except Exception:  # noqa: BLE001
            _logger.exception("Maintenance loop error")
        try:
            await asyncio.wait_for(stop.wait(), timeout=tick_s)
        except asyncio.TimeoutError:
            pass
