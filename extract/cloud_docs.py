"""A wave's documents for baseline-cad-api's shared database, as edde-api's pipeline queues them (learning/51).

edde-api's ``mongodb_utils.MongoDBManager`` (ported unchanged) builds each document and writes it to the cloud-sync
queue (``sync_queue/<collection>/<_id>.json``); ``cloud_sync`` POSTs the queue to baseline-cad-api
(``POST /api/sync/{collection}/batch``), which upserts it into ``engineering_drawings``. Its
``/api/org-metadata/drawings/{unique_id}`` then finds a drawing's newest row in ``final_output`` and links its OCR
document in ``ocr_data`` by the file name at the end of ``image_path``.

What a wave queues (edde-api's collection and stage names, ``[MONGODB_SETTINGS]``):

- ``config_snapshots``: one per run, what it ran with;
- per drawing read: ``ocr_data`` (its lines, extract/ocr_lines.py, stage ``ocr_extraction``), and in
  ``pipeline_states`` a ``vision_read`` and a ``post_ocr`` state (``store_intermediate_states``);
- per drawing that got no row: ``processing_errors`` (``store_error_details``);
- per run, in ``final_output``: the run's raw rows (``directory_processing``), then every cleaned row so far, in
  Echo's names (``data_cleaning``: written last, so the lookup's newest row is the cleaned one);
- ``processing_logs``: one per run; then the queue is drained, as edde-api's ``MongoDBManager.close()``.

Nothing here may fail a wave: a document that cannot be built is logged and left out, and with cloud sync off
(``[CLOUD_SYNC_SETTINGS] enable_cloud_sync = 0``) or not configured nothing is queued.
"""
from __future__ import annotations

import configparser
import datetime as dt
import logging
import os
from typing import Dict, List, Optional

from cloud_sync.config import CloudSyncConfigError, load_cloud_sync_config
from cloud_sync.sync_runner import run_sync

from extract.ocr_lines import COLUMNS

_logger = logging.getLogger(__name__)

SECTION = "MONGODB_SETTINGS"
# key in [MONGODB_SETTINGS] and edde-api's default for it (Engineering-Drawing-Data-Extraction.py)
COLLECTIONS = {
    "ocr": ("collection_ocr_data", "ocr_data"),
    "final": ("collection_final_output", "final_output"),
    "logs": ("collection_processing_logs", "processing_logs"),
    "pipeline": ("collection_pipeline_states", "pipeline_states"),
    "errors": ("collection_errors", "processing_errors"),
    "config": ("collection_config_snapshots", "config_snapshots"),
}


def _settings(config_ini: str):
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(config_ini, encoding="utf-8")
    except (configparser.Error, OSError):
        pass
    sec = cp[SECTION] if cp.has_section(SECTION) else {}
    names = {k: (str(sec.get(key, default)).strip() or default) for k, (key, default) in COLLECTIONS.items()}

    def flag(key: str) -> bool:
        try:
            return int(str(sec.get(key, 1)).strip() or 1) == 1
        except ValueError:
            return True

    return names, flag("store_intermediate_states"), flag("store_error_details")


class CloudDocs:
    """The run's documents. ``enabled`` is False when cloud sync is off or not configured (every call a no-op)."""

    def __init__(self, config_ini: str, run_id: str):
        self.run_id = run_id
        self.manager = None
        self.queued = 0
        self.names, self.states, self.errors = _settings(config_ini)
        try:
            cfg = load_cloud_sync_config(config_ini)
        except CloudSyncConfigError as exc:
            print(f"Warning: cloud sync is not configured: {exc}")
            print("Continuing without document persistence...")
            return
        except Exception as exc:  # noqa: BLE001
            print(f"Warning: cloud sync is not configured: {type(exc).__name__}: {exc}")
            return
        if not cfg.enabled:
            print(f"Cloud sync is disabled (config={config_ini}): no documents for baseline-cad-api.")
            return
        import mongodb_utils

        self.manager = mongodb_utils.MongoDBManager(cfg, errors_collection_name=self.names["errors"])

    @property
    def enabled(self) -> bool:
        return self.manager is not None

    def _count(self, doc_id) -> Optional[str]:
        if doc_id:
            self.queued += 1
        return doc_id

    def snapshot(self, configuration: dict) -> None:
        if not self.enabled:
            return
        try:
            self._count(self.manager.store_configuration_snapshot(self.names["config"], dict(configuration)))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("config snapshot not queued: %s", exc)

    def drawing(self, path: str, rows: List[dict], meta: Dict, *, seconds: float, document_type: Optional[str],
                read: Dict) -> None:
        """One read drawing: its OCR document, and its two pipeline states."""
        if not self.enabled:
            return
        import pandas as pd

        try:
            metadata = {"run_id": self.run_id, "original_image_path": path, "document_type": document_type,
                        "processing_time_seconds": seconds, **meta}
            ocr_id = self._count(self.manager.insert_ocr_data(
                self.names["ocr"], pd.DataFrame(rows, columns=COLUMNS), path, metadata,
                processing_stage="ocr_extraction"))
            if self.states:
                self._count(self.manager.insert_processing_pipeline_state(
                    self.names["pipeline"], path, "vision_read", input_data={"page": 0},
                    output_data=dict(read), execution_time=seconds, status="success", run_id=self.run_id))
                self._count(self.manager.insert_processing_pipeline_state(
                    self.names["pipeline"], path, "post_ocr", input_data={"ocr_id": ocr_id},
                    output_data={"bounding_box_records": len(rows), "final_content_records": 1,
                                 "text_source": meta.get("text_source")},
                    execution_time=seconds, status="success", run_id=self.run_id))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("documents of %s not queued: %s", path, exc)

    def failed(self, path: str, message: str, data: Optional[Dict] = None) -> None:
        """A drawing that got no row (edde-api's store_error)."""
        if not self.enabled or not self.errors:
            return
        try:
            self.manager.store_error("vision_read", path, message, "", dict(data or {}, run_id=self.run_id))
            self.queued += 1
        except Exception as exc:  # noqa: BLE001
            _logger.warning("error document of %s not queued: %s", path, exc)

    def folder(self, input_dir: str, raw, clean, metadata: Dict) -> None:
        """The run's raw rows, then every cleaned row so far (``final_output``, as edde-api's two batch documents)."""
        if not self.enabled:
            return
        common = {"run_id": self.run_id, "directory_path": input_dir, **metadata}
        try:
            if raw is not None and len(raw):
                self._count(self.manager.insert_batch_final_output(
                    self.names["final"], raw, input_dir, dict(common, total_rows=len(raw)),
                    processing_stage="directory_processing"))
            if clean is not None and len(clean):
                self._count(self.manager.insert_batch_final_output(
                    self.names["final"], clean, input_dir,
                    dict(common, total_rows=len(clean),
                         cleaning_timestamp=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")),
                    processing_stage="data_cleaning"))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("final_output of %s not queued: %s", input_dir, exc)

    def close(self, summary: Dict) -> None:
        """The run's processing log, then one drain of the queue (as edde-api's MongoDBManager.close())."""
        if not self.enabled:
            return
        try:
            self._count(self.manager.insert_processing_log(self.names["logs"], {
                "log_level": "INFO", "message": "Processing completed",
                "context": dict(summary, run_id=self.run_id),
                "metadata": {"completion_timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}}))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("processing log not queued: %s", exc)
        try:
            result = run_sync(self.manager.cfg)
            per = getattr(result, "per_collection", []) or []
            left = [c for c in per if getattr(c, "status", "") in ("busy", "error")]
            refused = sum(int(getattr(c, "quarantined_count", 0) or 0) for c in per)
            print(f"cloud sync: {self.queued} document(s) queued for baseline-cad-api; "
                  f"{getattr(result, 'total_synced', 0)} sent now"
                  + (f"; {refused} refused (422, kept in sync_quarantine/)" if refused else "")
                  + ("; the rest stay queued for the next drain" if left else ""), flush=True)
        except Exception as exc:  # noqa: BLE001 - the server's own drain sends what is left
            print(f"cloud sync: {self.queued} document(s) queued; the drain failed ({type(exc).__name__}: {exc}), "
                  f"the server's next drain sends them", flush=True)
