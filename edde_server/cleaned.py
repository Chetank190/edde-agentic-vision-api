"""Cleaned rows for the wizard's booklet (learning/16 §18).

EDDE's end-of-run data cleaning writes ``work/<Folder>/<Folder>_combined_dataclean.xlsx``: every
row so far, in Echo's own field names (Document #, Project, Disciplines, Authors, …). After
each wave the worker snapshots it to ``batch.json``'s folder as ``cleaned.json``, adding each
row's ``source_file`` (from its Image Path), so the wizard never has to match on the cleaned
Unique ID or the ``Available Files`` that cleaning derives from it. The cleaning itself is
never re-implemented here: the rows are exactly the CLI's cleaned file.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

from .rows import source_file_for
from .store import BatchStore, utc_now

_logger = logging.getLogger(__name__)
SNAPSHOT_NAME = "cleaned.json"


def workbook_path(store: BatchStore, batch: dict) -> Path:
    folder = batch["folder_name"]
    return store.work_dir(batch["batch_id"], folder) / f"{folder}_combined_dataclean.xlsx"


def _snapshot_path(store: BatchStore, batch_id: str) -> Path:
    return store.batch_dir(batch_id) / SNAPSHOT_NAME


def _cell(value: Any) -> Any:
    """JSON-safe like the wizard's own sheet reading: empty cell -> "", dates as text."""
    if value is None:
        return ""
    if isinstance(value, dt.datetime):
        return value.date().isoformat() if value.time() == dt.time(0) else value.isoformat()
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    return value


def read(store: BatchStore, batch_id: str) -> Optional[dict]:
    try:
        return json.loads(_snapshot_path(store, batch_id).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return None


def refresh(store: BatchStore, batch: dict, wave: int) -> Optional[dict]:
    """Re-read the cleaned workbook into the snapshot when it changed since the last one.
    Returns the new snapshot, or None when there is no workbook, it is unchanged, or it
    can't be read (a half-written file keeps the previous snapshot)."""
    path = workbook_path(store, batch)
    try:
        mtime_ns = path.stat().st_mtime_ns
    except FileNotFoundError:
        return None
    previous = read(store, batch["batch_id"])
    if previous and previous.get("source_mtime_ns") == mtime_ns:
        return None
    try:
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = iter(wb.worksheets[0].iter_rows(values_only=True))
            columns = [str(c) if c is not None else "" for c in next(sheet, ())]
            rows = []
            for values in sheet:
                if not any(v not in (None, "") for v in values):
                    continue
                row = {col: _cell(v) for col, v in zip(columns, values) if col}
                rows.append({"source_file": source_file_for(row, batch), "row": row})
        finally:
            wb.close()
    except Exception as exc:  # noqa: BLE001 - zip/xml errors of a file being rewritten
        _logger.warning("Cleaned rows of %s not refreshed: %s", batch["batch_id"], exc)
        return None
    snapshot = {
        "batch_id": batch["batch_id"],
        "wave": wave,
        "made_at": utc_now(),
        "source_mtime_ns": mtime_ns,
        "columns": [c for c in columns if c],
        "rows": rows,
    }
    target = _snapshot_path(store, batch["batch_id"])
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, target)
    return snapshot


def is_stale(store: BatchStore, batch: dict) -> bool:
    """The workbook is newer than the snapshot (or there is no snapshot yet)."""
    try:
        mtime_ns = workbook_path(store, batch).stat().st_mtime_ns
    except FileNotFoundError:
        return False
    snap = read(store, batch["batch_id"])
    return not snap or snap.get("source_mtime_ns") != mtime_ns
