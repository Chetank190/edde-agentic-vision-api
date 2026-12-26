"""Evidence check for model answers, the same rule as EDDE's ``field_corrections``:
a value read from a sheet with a text layer must be printed in that text layer.

Statuses: ``printed`` (found in the PDF text), ``not_printed`` (text layer exists, value
absent: treat as unverified), ``image_only`` (scan / no text layer: cannot be checked
here), ``empty``.
"""

import re
from typing import Dict, Optional

from page_source import Page

FIELDS = ("document_number", "title", "revision_number", "revision_date", "project_number")


def squash(s: str) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s).upper())


def tokens(s: str):
    return [t for t in re.split(r"[^0-9A-Z]+", str(s).upper()) if len(t) >= 2]


def page_text(page: Page) -> str:
    if page.kind != "pdf":
        return ""
    return page.pdf_page.get_text("text") or ""


def field_status(value, text: str, has_text: bool, field: str) -> str:
    if value is None or str(value).strip() == "" or str(value).lower() == "null":
        return "empty"
    if not has_text:
        return "image_only"
    if field == "title":
        toks = tokens(value)
        if not toks:
            return "not_printed"
        hay = set(tokens(text))
        return "printed" if sum(t in hay for t in toks) / len(toks) >= 0.8 else "not_printed"
    return "printed" if squash(value) and squash(value) in squash(text) else "not_printed"


def verify_answer(answer: Optional[dict], page: Page) -> Dict[str, str]:
    answer = answer or {}
    text = page_text(page)
    return {f: field_status(answer.get(f), text, page.has_text, f) for f in FIELDS}
