# Ported from edde-api tests/test_edde_server_rows.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.rows: source_file mapping + rows.jsonl paging (learning/17 Task 5)."""
from __future__ import annotations

import json

from edde_server.rows import read_rows, source_file_for

BID = "0123456789abcdef0123456789abcdef"


def _batch(*files):
    return {
        "batch_id": BID,
        "folder_name": "Holy Angels",
        "files": {f: {"state": "queued"} for f in files},
    }


def test_windows_and_posix_paths_map_to_the_same_source_file():
    batch = _batch("sub/HA-0059.pdf")
    win = {"Resized Image Path": f"edde_jobs\\{BID}\\work\\Holy Angels\\sub\\HA-0059.pdf"}
    nix = {"Resized Image Path": f"edde_jobs/{BID}/work/Holy Angels/sub/HA-0059.pdf"}
    ext = {"Resized Image Path": f"\\\\?\\D:\\app\\edde_jobs\\{BID}\\work\\Holy Angels\\sub\\HA-0059.pdf"}
    assert source_file_for(win, batch) == "sub/HA-0059.pdf"
    assert source_file_for(nix, batch) == "sub/HA-0059.pdf"
    assert source_file_for(ext, batch) == "sub/HA-0059.pdf"


def test_unicode_and_spaces_round_trip():
    batch = _batch("St Martin/Plán 01.pdf")
    row = {"Resized Image Path": f"edde_jobs/{BID}/work/Holy Angels/St Martin/Plán 01.pdf"}
    assert source_file_for(row, batch) == "St Martin/Plán 01.pdf"


def test_page_split_maps_to_the_original():
    batch = _batch("A.pdf")
    row = {"Resized Image Path": f"edde_jobs/{BID}/work/Holy Angels/A_page_2.pdf"}
    assert source_file_for(row, batch) == "A.pdf"


def test_falls_back_to_image_path():
    batch = _batch("A.tif")
    row = {"Resized Image Path": None, "Image Path": f"edde_jobs/{BID}/work/Holy Angels/A.tif"}
    assert source_file_for(row, batch) == "A.tif"


def test_unknown_path_is_none():
    assert source_file_for({"Resized Image Path": "elsewhere/A.pdf"}, _batch("A.pdf")) is None
    assert source_file_for({}, _batch("A.pdf")) is None


def _write(path, rows, tail=""):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows) + tail, encoding="utf-8")


def test_read_rows_paging(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write(path, [{"n": i} for i in range(1, 6)])
    rows, last = read_rows(path, after=0, limit=2)
    assert [seq for seq, _ in rows] == [1, 2] and last == 5
    rows, last = read_rows(path, after=2, limit=10)
    assert [r["n"] for _, r in rows] == [3, 4, 5]
    assert read_rows(path, after=5) == ([], 5)


def test_read_rows_missing_file(tmp_path):
    assert read_rows(tmp_path / "none.jsonl") == ([], 0)


def test_partial_last_line_ignored_until_complete(tmp_path):
    path = tmp_path / "rows.jsonl"
    _write(path, [{"n": 1}], tail='{"n": 2')
    rows, last = read_rows(path)
    assert [r["n"] for _, r in rows] == [1] and last == 1
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("}\n")
    rows, last = read_rows(path, after=1)
    assert [r["n"] for _, r in rows] == [2] and last == 2


def test_bad_json_line_skipped_but_counted(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"n": 1}\nnot json\n{"n": 3}\n', encoding="utf-8")
    rows, last = read_rows(path)
    assert [seq for seq, _ in rows] == [1, 3] and last == 3
