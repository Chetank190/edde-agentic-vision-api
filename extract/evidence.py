"""The evidence rule for the extraction answer: a value read from a sheet with a text layer
has to be printed in that text layer (the rule of EDDE's ``field_corrections``).

Per field, one of: ``printed``, ``not_printed`` (the sheet has text and the value is not in
it), ``image_only`` (scan / no text layer: cannot be checked), ``empty``. ``authors`` is a
list and is judged name by name (``authors_each``); its own status is ``printed`` when all
names are, ``partial`` when some are, ``not_printed`` when none are.
"""

import re
from typing import Dict, List, Optional

from extract.schema import EVIDENCE_FIELDS, blank
from page_source import Page

ID_FIELDS = {"document_number", "project_number", "revision_number", "drawn_by", "checked_by", "scale"}
DATE_FIELDS = {"issue_date_printed", "revision_date_printed"}
SQUASH_MIN = 4  # at least this many letters/digits: a substring of the squashed text counts
INCOMPLETE_SHARE = 0.45     # this share of the read fields (and at least ...)
INCOMPLETE_MIN_FIELDS = 5   # ... this many of them missing from the text layer: the layer is partial


def squash(s) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s).upper())


def words(s) -> List[str]:
    return [t for t in re.split(r"[^0-9A-Z]+", str(s).upper()) if t]


def _contiguous(needle: List[str], hay: List[str]) -> bool:
    n = len(needle)
    return n > 0 and any(hay[i:i + n] == needle for i in range(len(hay) - n + 1))


_DATE_PARTS = {"D", "DD", "DY", "DAY", "M", "MM", "MO", "MON", "MTH", "Y", "YY", "YYYY", "YR", "YEAR"}
_FORMAT_TOKEN = re.compile(r"(?<![A-Za-z0-9])([A-Za-z,]{1,4})\s*([/.\-])\s*([A-Za-z,]{1,4})\s*\2\s*([A-Za-z,]{1,4})(?![A-Za-z0-9])")


def format_shape(fmt):
    """The match of a ``yy/mm/dd``-shaped format (brackets dropped), or None (``DY MM YR``)."""
    return _FORMAT_TOKEN.fullmatch(re.sub(r"[()\[\]]", "", str(fmt or "")).strip())


def format_printed_in(fmt, text: str) -> bool:
    """A date-format label (``yy/mm/dd``) is printed when the text holds a token of its shape (three
    letter groups, the same separator) whose readable parts agree with it, position by position.
    UHN-000109..115's text layer garbles the printed ``(yy/mm/dd)`` into ``(n,/rrm/dd)``: ``dd`` agrees,
    the rest cannot be read, so it counts; ``(MM/DD/YY)`` does not support ``DD/MM/YY``."""
    m = format_shape(fmt)
    if not m:
        return False
    want = [m.group(1).upper(), m.group(3).upper(), m.group(4).upper()]
    for t in _FORMAT_TOKEN.finditer(str(text or "")):
        if t.group(2) != m.group(2):
            continue
        got = [t.group(1).upper(), t.group(3).upper(), t.group(4).upper()]
        readable = [(g, w) for g, w in zip(got, want) if g in _DATE_PARTS]
        if readable and all(g == w for g, w in readable):
            return True
    return False


# a whole numeric date written against the next cell's text: "2024.10.15ISSUED FOR CONSTRUCTION" (Chorley + Bisset's
# revision rows, SO-20260391 VH-32667..71), where neither "15" nor "ISSUED" was a word of its own
_GLUED_DATE = re.compile(r"(?<![0-9A-Za-z])(\d{1,4}[-/.]\d{1,2}[-/.]\d{2,4})(?=[A-Za-z])")


def unglue_dates(text) -> str:
    return _GLUED_DATE.sub(r"\1 ", str(text or ""))


def printed_in(value, text: str, field: str = "") -> bool:
    """Is ``value`` printed in ``text``? Ids by characters, long ones across line breaks;
    short ones (a revision mark ``2``) only as their own word; dates by every part; a date
    format by its shape (``format_printed_in``); other text by at least 80% of its words."""
    value = "" if value is None else str(value)
    text = unglue_dates(text)
    if field == "date_format_printed" and format_shape(value):
        return format_printed_in(value, text)  # by shape and order, not by its words in any order
    hay_words = words(text)
    if field in DATE_FIELDS:
        parts = words(value)
        return bool(parts) and all(p in set(hay_words) for p in parts)
    if field in ID_FIELDS:
        sq = squash(value)
        if len(sq) >= SQUASH_MIN:
            return sq in squash(text)
        return _contiguous(words(value), hay_words)
    toks = [t for t in words(value) if len(t) >= 2] or words(value)
    if not toks:
        return False
    have = set(hay_words)
    return sum(t in have for t in toks) / len(toks) >= 0.8


def authors_list(answer: dict) -> List[str]:
    raw = (answer or {}).get("authors")
    if isinstance(raw, str):
        raw = re.split(r"\s*[;\n]\s*", raw)
    out = []
    for a in raw or []:
        if not blank(a) and str(a).strip() not in out:
            out.append(re.sub(r"\s+", " ", str(a)).strip())
    return out


def verify_extract(answer: Optional[dict], page: Page, text: Optional[str] = None) -> Dict[str, object]:
    """``{field: status}`` plus ``authors_each`` ``{name: status}`` and ``has_text``."""
    answer = answer or {}
    if text is None:
        text = (page.pdf_page.get_text("text") or "") if page.kind == "pdf" else ""
    has_text = page.has_text
    out: Dict[str, object] = {"has_text": has_text}
    for field in EVIDENCE_FIELDS:
        if field == "authors":
            continue
        value = answer.get(field)
        if blank(value):
            out[field] = "empty"
        elif not has_text:
            out[field] = "image_only"
        else:
            out[field] = "printed" if printed_in(value, text, field) else "not_printed"
    names = authors_list(answer)
    each = {}
    for name in names:
        each[name] = "image_only" if not has_text else ("printed" if printed_in(name, text, "authors") else "not_printed")
    out["authors_each"] = each
    if not names:
        out["authors"] = "empty"
    elif not has_text:
        out["authors"] = "image_only"
    else:
        ok = sum(v == "printed" for v in each.values())
        out["authors"] = "printed" if ok == len(each) else "partial" if ok else "not_printed"

    # A text layer that does not hold half of what the agent read is not the sheet's whole text:
    # the title block is drawn as outlines (BENZ-010063: the labels are text, the values are not).
    # Then it proves nothing against the agent: those fields are ``text_incomplete``, not blanked.
    fields = [f for f in EVIDENCE_FIELDS if out.get(f) in ("printed", "not_printed", "partial")]
    missing = [f for f in fields if out.get(f) == "not_printed"]
    out["text_incomplete"] = bool(has_text and len(missing) >= INCOMPLETE_MIN_FIELDS
                                  and len(missing) / max(len(fields), 1) >= INCOMPLETE_SHARE)
    if out["text_incomplete"]:
        for f in missing:
            out[f] = "text_incomplete"
        for name, status in each.items():
            if status == "not_printed":
                each[name] = "text_incomplete"
    return out
