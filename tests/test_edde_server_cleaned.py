# Ported from edde-api tests/test_edde_server_cleaned.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.cleaned: EDDE's own cleaned workbook (<folder>_combined_dataclean.xlsx) served
as JSON rows with source_file, snapshotted at each wave end (learning/16 §18)."""
from __future__ import annotations

import datetime as dt
import os

import openpyxl

from edde_server import cleaned
from edde_server.store import BatchStore

HEAD = ["Unique ID", "Description", "Available Files", "Creation Date", "Available Revisions", "Image Path"]


def _batch(tmp_path, files=("A.pdf", "Sub/B.tif"), folder="Holy Angels"):
    store = BatchStore(tmp_path / "jobs")
    bid = store.create(folder, list(files), "", "", sealed=True)["batch_id"]
    store.update(bid, lambda b: b["files"].update({rel: {"state": "done"} for rel in files}))
    batch = store.get(bid)
    work = store.work_dir(bid, folder)
    work.mkdir(parents=True, exist_ok=True)
    return store, batch, work


def _workbook(work, folder, rows):
    path = work / f"{folder}_combined_dataclean.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(HEAD)
    for row in rows:
        ws.append(row)
    wb.save(path)
    return path


def _bump_mtime(path):
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))


def test_snapshot_is_the_cleaned_workbook_with_source_files(tmp_path):
    store, batch, work = _batch(tmp_path)
    _workbook(work, "Holy Angels", [
        ["A", "COVER SHEET", "A.pdf", dt.datetime(2017, 6, 19), 1, str(work / "A.pdf")],
        ["B", None, "B.pdf", "2021-02-01", 1, str(work / "Sub" / "B.tif")],
    ])
    snap = cleaned.refresh(store, batch, wave=1)
    assert snap["wave"] == 1 and snap["columns"] == HEAD
    assert snap["rows"] == [
        {"source_file": "A.pdf", "row": {
            "Unique ID": "A", "Description": "COVER SHEET", "Available Files": "A.pdf",
            "Creation Date": "2017-06-19", "Available Revisions": 1, "Image Path": str(work / "A.pdf")}},
        {"source_file": "Sub/B.tif", "row": {
            "Unique ID": "B", "Description": "", "Available Files": "B.pdf",
            "Creation Date": "2021-02-01", "Available Revisions": 1, "Image Path": str(work / "Sub" / "B.tif")}},
    ]
    assert cleaned.read(store, batch["batch_id"]) == snap


def test_snapshot_is_rebuilt_only_when_the_workbook_changes(tmp_path):
    store, batch, work = _batch(tmp_path)
    path = _workbook(work, "Holy Angels", [["A", "x", "A.pdf", None, 1, str(work / "A.pdf")]])
    assert cleaned.refresh(store, batch, wave=1)["wave"] == 1
    assert cleaned.refresh(store, batch, wave=1) is None  # unchanged: nothing re-read
    _workbook(work, "Holy Angels", [["A", "x", "A.pdf", None, 1, str(work / "A.pdf")],
                                     ["B", "y", "B.pdf", None, 1, str(work / "Sub" / "B.tif")]])
    _bump_mtime(path)
    snap = cleaned.refresh(store, batch, wave=2)
    assert snap["wave"] == 2 and [r["source_file"] for r in snap["rows"]] == ["A.pdf", "Sub/B.tif"]
    assert cleaned.read(store, batch["batch_id"]) == snap


def test_unreadable_workbook_keeps_the_previous_snapshot(tmp_path):
    # EDDE rewrites the workbook at each wave end; a half-written file must not replace good rows.
    store, batch, work = _batch(tmp_path)
    path = _workbook(work, "Holy Angels", [["A", "x", "A.pdf", None, 1, str(work / "A.pdf")]])
    first = cleaned.refresh(store, batch, wave=1)
    path.write_bytes(b"PK half written")
    _bump_mtime(path)
    assert cleaned.refresh(store, batch, wave=2) is None
    assert cleaned.read(store, batch["batch_id"]) == first


def test_no_workbook_no_snapshot(tmp_path):
    store, batch, _ = _batch(tmp_path)
    assert cleaned.refresh(store, batch, wave=1) is None
    assert cleaned.read(store, batch["batch_id"]) is None
