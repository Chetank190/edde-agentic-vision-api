"""Live rows: rows.jsonl (written by the EDDE row sink) read back for the API."""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple

_logger = logging.getLogger(__name__)
_PAGE_SPLIT = re.compile(r"^(.*)_page_\d+(\.[^./]+)$")
_PATH_COLUMNS = ("Resized Image Path", "Image Path")


def _posix(raw: str) -> str:
    text = str(raw)
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return text.replace("\\", "/")


def source_file_for(row: dict, batch: dict) -> Optional[str]:
    """The batch-relative path of the uploaded file a pipeline row came from."""
    marker = f"{batch['batch_id']}/work/{batch['folder_name']}/"
    known = batch.get("files") or {}
    for column in _PATH_COLUMNS:
        raw = row.get(column)
        if not isinstance(raw, str) or not raw.strip():
            continue
        text = _posix(raw)
        at = text.find(marker)
        if at < 0:
            continue
        rel = text[at + len(marker):]
        if rel in known:
            return rel
        split = _PAGE_SPLIT.match(rel)
        if split:
            for name in known:
                if os.path.splitext(name)[0] == split.group(1):
                    return name
        return rel
    return None


def read_rows(
    rows_path: Path, after: int = 0, limit: int = 500
) -> Tuple[List[Tuple[int, dict]], int]:
    """(seq, row) pairs with seq > after (seq = 1-based line number), and the last complete seq."""
    try:
        text = Path(rows_path).read_text(encoding="utf-8")
    except FileNotFoundError:
        return [], 0
    lines = text.split("\n")[:-1]  # the piece after the last "\n" is still being written
    rows: List[Tuple[int, dict]] = []
    for seq, line in enumerate(lines, start=1):
        if seq <= after or len(rows) >= limit:
            continue
        try:
            rows.append((seq, json.loads(line)))
        except ValueError:
            _logger.warning("rows.jsonl line %d is not JSON; skipped (%s)", seq, rows_path)
    return rows, len(lines)
