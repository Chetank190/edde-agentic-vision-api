"""Read progress from the EDDE script's stdout (lines printed by its main block)."""
from __future__ import annotations

import re
from typing import Optional, Tuple

_PROCESSING = re.compile(r"^\[(\d+)/(\d+)\] Processing: (.+)$")
_COMPLETED = re.compile(r"^Completed in [\d.]+ seconds$")
_MODEL = "Discipline model:"
_AZURE_AUTH = "PROGRAM TERMINATED: Azure"


def parse_line(line: str) -> Tuple[str, Optional[str]]:
    text = (line or "").strip()
    match = _PROCESSING.match(text)
    if match:
        return "processing", match.group(3).strip()
    if _COMPLETED.match(text):  # the drawing named by the last "Processing:" line is over
        return "completed", None
    if text.startswith(_MODEL):
        return "model", text[len(_MODEL):].strip()
    if _AZURE_AUTH in text:
        return "azure_auth", None
    return "other", None
