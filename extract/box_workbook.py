"""``<Folder>_box.xlsx``: every read drawing's OCR lines in edde-api's columns (extract/ocr_lines.py), what the EDDE
server's ``GET /batches/{id}/download/box`` zips (every ``*_box.xlsx`` in the work folder).

edde-api writes one per sub-folder from Azure's OCR. This app writes one for the work folder, as its combined
workbooks, from the text it has without a new call. A sheet holds 1,048,576 rows: a bigger table goes on in
``<Folder>_part2_box.xlsx``, ``_part3_``…, each drawing whole in one file (unless it alone is too big).
"""
from __future__ import annotations

import glob
import os
import re
from typing import List, Sequence

from extract.ocr_lines import COLUMNS

MAX_ROWS = 1_000_000  # rows of lines per file (under Excel's 1,048,576 with the header)


def file_name(folder: str, part: int) -> str:
    return f"{folder}_box.xlsx" if part == 1 else f"{folder}_part{part}_box.xlsx"


def _parts(drawings: Sequence[List[dict]]) -> List[List[dict]]:
    parts: List[List[dict]] = [[]]
    for rows in drawings:
        if parts[-1] and len(parts[-1]) + len(rows) > MAX_ROWS:
            parts.append([])
        for start in range(0, len(rows), MAX_ROWS):  # one drawing bigger than a file: split it
            chunk = rows[start:start + MAX_ROWS]
            if parts[-1] and len(parts[-1]) + len(chunk) > MAX_ROWS:
                parts.append([])
            parts[-1].extend(chunk)
    return parts


def write(input_dir: str, drawings: Sequence[List[dict]], tmp_dir: str) -> List[str]:
    """Write the folder's box workbook(s) from each drawing's line rows; returns the paths written. A part file a
    previous, longer table needed is removed. Each file is written beside ``tmp_dir`` first, then moved in, so the
    server never zips a half-written one."""
    import openpyxl

    folder = os.path.basename(os.path.normpath(input_dir))
    written = []
    for n, rows in enumerate(_parts(drawings), 1):
        target = os.path.join(input_dir, file_name(folder, n))
        tmp = os.path.join(tmp_dir, "tmp_" + os.path.basename(target))
        wb = openpyxl.Workbook(write_only=True)
        ws = wb.create_sheet("Sheet1")
        ws.append(COLUMNS)
        for row in rows:
            ws.append([row.get(c) for c in COLUMNS])
        wb.save(tmp)
        os.replace(tmp, target)
        written.append(target)
    pattern = re.compile(re.escape(folder) + r"_part(\d+)_box\.xlsx$")
    for stale in glob.glob(os.path.join(glob.escape(input_dir), f"{glob.escape(folder)}_part*_box.xlsx")):
        m = pattern.search(os.path.basename(stale))
        if m and int(m.group(1)) > len(written):
            os.remove(stale)
    return written
