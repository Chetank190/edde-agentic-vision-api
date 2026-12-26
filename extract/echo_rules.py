"""EDDE's own cleaning steps (``utils_dataclean`` and the ``_combined_dataclean`` block of
``Engineering-Drawing-Data-Extraction.py``), applied to what vision read.

Taken over unchanged in meaning:
- white space stripped; ``;;`` -> ``;``; ``;`` trimmed from both ends of a cell and of each item;
  a space after a comma that has none; quote marks trimmed from list items; a double quote after
  a digit becomes `` inches`` (a cell with an odd number of quotes, or an ``NxM"`` size);
- Echo's maximum characters per field (``max_character_check``). EDDE only logs an overrun; a
  vision value is clipped at a word boundary and the clip is noted, so the upload cannot fail;
- Unique ID ``ABC123`` / ``ABC123A`` / ``ABC123_A`` gets its dash (``ABC-123``), as in EDDE;
- ``Available Files`` and ``HC Loc or Orig File Name`` are ``<Unique ID>.pdf``;
- Project: several ids split on ``/`` or ``;``, each ``<id> - <name>``; a name with no id is
  ``None Assigned - <name>``; neither is ``None Assigned``;
- a blank Site is ``None Assigned``; rows sorted by Unique ID.

Deliberate difference: EDDE puts a space after *every* comma, which turns ``1,000`` into
``1, 000``; a comma between digits is left alone here.
"""

import re
from typing import Dict, List, Optional, Tuple

from extract.schema import NONE_ASSIGNED, text_or_none

# Echo's limits, from utils_dataclean.max_character_check (characters per value).
LIMITS = {
    "document_number": 55, "title": 255, "site": 255, "document_type": 55, "revision_name": 255,
    "revision_status": 55, "building_address": 255, "project_number": 55, "summary": 1000,
}
AUTHOR_LIMIT = 255  # per ';' item
PROJECT_LIMIT = 255
# Fields that go through the text tidy (not ids or dates: their characters are exact).
TIDY_FIELDS = ("title", "revision_name", "revision_status", "site", "building_address", "project_name",
               "client", "summary", "notes")


def tidy(text: Optional[str]) -> Optional[str]:
    """EDDE's per-cell clean-up of a string."""
    if text is None:
        return None
    s = re.sub(r"\s+", " ", str(text)).strip()
    s = re.sub(r";;+", ";", s).strip(";").strip()
    s = re.sub(r"(?<=,)(?=[^\s\d])", " ", s)        # EDDE: any comma; here not between digits
    if ";" in s:
        s = ";".join(p.strip().strip('"').strip() for p in s.split(";"))
    quotes = s.count('"')
    if quotes % 2 or (quotes == 2 and "x" in s):
        s = re.sub(r"(?<=\d)\"", " inches", s)
        s = re.sub(r"(?<=inches)(?=[^\s])", " ", s)
    return s or None


def clip(text: Optional[str], limit: int) -> Tuple[Optional[str], bool]:
    """At most ``limit`` characters, cut at a word boundary."""
    if text is None or len(text) <= limit:
        return text, False
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or text[:limit]), True


def fix_unique_id(uid: str) -> str:
    """``ABC123`` -> ``ABC-123`` (also ``ABC123A``, ``ABC123_A``): EDDE's dash insertion."""
    m = re.fullmatch(r"([A-Z]{2,6})(\d+(?:_?[A-Z])?)", uid or "")
    return f"{m.group(1)}-{m.group(2)}" if m else uid


def pdf_name(uid: str) -> str:
    return f"{uid}.pdf" if uid else NONE_ASSIGNED


def project_ids(number) -> List[str]:
    """Split ``21-15/21-16`` and ``21-15;21-16``, drop blanks and repeats, keep order. A ``/`` with a part that has
    no digit is one number (``98065/B``, ``CAL/23145``, ``N/A``: Echo files 2,632 such Numbers whole); SO-20260397
    GEN-07512's misread ``A/21`` had become two projects, ``A`` and ``21`` (2026-12-08, learning/35)."""
    out: List[str] = []
    for chunk in str("" if number is None else number).split(";"):
        parts = chunk.split("/")
        if len(parts) > 1 and not all(re.search(r"\d", p) for p in parts):
            parts = [chunk]
        for p in parts:
            p = text_or_none(p)
            if p and p not in out:
                out.append(p)
    return out


def project_cell(number, name) -> str:
    """EDDE's ``create_project_string``."""
    nm = text_or_none(name)
    ids = project_ids(number)
    if ids:
        return ";".join(f"{i} - {nm or NONE_ASSIGNED}" for i in ids)
    return f"{NONE_ASSIGNED} - {nm}" if nm else NONE_ASSIGNED


_DASHES = re.compile(r"[‐-―−]")  # hyphen, figure / en / em dash, horizontal bar, minus sign
_SINGLE_QUOTES = re.compile(r"[‘’‚‛′´`]")
_DOUBLE_QUOTES = re.compile(r"[“”„‟″]")


def plain_punctuation(text: Optional[str]) -> Optional[str]:
    """Typographic dashes and quotes as ASCII. One project read on ten sheets came out with an em dash, an en dash,
    a hyphen and a curly quote (``BUILDING 'H' — LEVEL 2``); Echo's values use the plain characters."""
    if text is None:
        return None
    s = _DASHES.sub("-", str(text))
    s = _SINGLE_QUOTES.sub("'", s)
    return _DOUBLE_QUOTES.sub('"', s)


def tidy_project_number(number: Optional[str]) -> Optional[str]:
    """A project number without the stray punctuation a scan read gives at its ends (``VT-7887.``, ``620250-``,
    ``-88260-1``)."""
    if number is None:
        return None
    s = str(number).strip().strip(".,;:-_ ").strip()
    return s or None


_ABBREVIATIONS = {"inc", "ltd", "co", "corp", "st", "ave", "rd", "no", "bldg", "dept", "dr", "blvd", "assoc"}


def without_closing_period(name: Optional[str]) -> Optional[str]:
    """``Ottawa General Hospital.`` -> ``Ottawa General Hospital`` (the same project read on other sheets without
    it); a closing abbreviation keeps its period (``... CO. LTD.``)."""
    if not name or not str(name).rstrip().endswith("."):
        return name
    s = str(name).rstrip()
    last = re.findall(r"[A-Za-z]+(?=\.$)", s)
    if last and last[-1].lower() in _ABBREVIATIONS:
        return s
    return s.rstrip(".").rstrip() or name


def tidy_value(field: str, value: Optional[str]) -> Tuple[Optional[str], bool]:
    """One answer-level value tidied and clipped as ``apply_to_values`` does it: ``(value, clipped)``. For a
    value set again after the cleaning (a scan's summary checked against its OCR text)."""
    if value is None:
        return None, False
    if field in TIDY_FIELDS:
        value = tidy(plain_punctuation(value))
    return clip(value, LIMITS[field]) if field in LIMITS else (value, False)


def apply_to_values(values: Dict[str, object]) -> List[str]:
    """Tidy and clip the answer-level values in place; returns the notes."""
    notes: List[str] = []
    for f in TIDY_FIELDS:
        if values.get(f) is not None:
            new = tidy(plain_punctuation(values[f]))
            if new != values[f]:
                values[f] = new
    if values.get("project_name"):
        values["project_name"] = without_closing_period(values["project_name"])
    for f, limit in LIMITS.items():
        new, cut = clip(values.get(f), limit)
        if cut:
            notes.append(f"{f}: clipped to {limit} characters (Echo's limit)")
            values[f] = new
    authors = []
    for a in values.get("authors") or []:
        t = tidy(a)
        t, cut = clip(t, AUTHOR_LIMIT)
        if cut:
            notes.append(f"authors: {a[:30]!r}... clipped to {AUTHOR_LIMIT}")
        if t:
            authors.append(t)
    values["authors"] = authors
    ids = [t for t in (tidy_project_number(i) for i in project_ids(values.get("project_number"))) if t]
    over = [i for i in ids if len(i) > 55]
    if over:
        notes.append(f"project_number: {len(over)} id(s) over 55 characters dropped")
        ids = [i for i in ids if len(i) <= 55]
    values["project_number"] = "/".join(ids) or None
    return notes
