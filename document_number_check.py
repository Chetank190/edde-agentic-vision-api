"""
Verify Azure's Document # against the PDF's own text.

Azure's custom extraction model sometimes glues a neighbouring title-block
token onto the drawing number: the revision digit ("AM001 1", "A-TGH 001 6")
or a stray cell value in front ("1 AM010"). When the drawing is a PDF with a
text layer, the real number is printed in that text, so it can be checked.

A safety net: Azure's value passes through untouched unless the PDF's own
text proves a shorter version of it is the real number. Measured on 118
labelled EDDE rows whose PDF has a text layer, read by Azure model
dcm-custom-drawing-18-01-2026: 96 -> 110 correct, none made worse. Its
successor, bls-custom-drawing-20-08-2026, no longer produced the glued token
on 24 labelled drawings (nothing changed), so today the check mostly confirms
values; it repairs only if that error comes back.

The rules:

1. A value the page's text contains as a whole phrase is kept (confirmed).
2. Otherwise one short (1-2 character) token is dropped from the start, the
   end, or both. The first result that the text contains as a whole phrase,
   and that has a digit and at least three letters or digits, replaces it.
3. Otherwise, when the text prints exactly one phrase that the value misreads
   only by a look-alike letter for a printed digit ("ME-O" for "ME-0", HA-0066
   and HA-0075), that phrase replaces it. A digit never becomes a letter, a
   letter never another letter (M-101A is not M-101B), and the value must
   already read as a number: a digit of its own or a letter the print keeps.
   On the 352 values of 45 saved workbooks whose PDF is on this machine
   (2026-11-23) it changed exactly those two.
4. Otherwise the value is kept. Absence proves nothing: many CAD exports draw
   title-block text as shapes, so their text layer never has the number (MBS
   "P300B2.1" is right but not in the text; Azure's OCR reads it).

``printed_nowhere`` marks the one kind of not-found value that is never a
real number: no digit, and not in Azure's OCR text either (the custom model
read a logo, "IUNUIUS" / "TMP CUNUIUS" on CN Tower sheets; 11 of 11 wrong on
224 labelled drawings). It is kept here because the logo names the consultant
and helps the discipline; field_corrections blanks it after classification.

Scans, non-PDF inputs and pages with almost no text are left alone. Nothing
here raises into a pipeline run.
"""
from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Callable, List, Optional

import pandas as pd

_logger = logging.getLogger(__name__)

DOCUMENT_ID_COLUMN = "document_id"
AZURE_COLUMN = "document_number_azure"
STATUS_COLUMN = "document_number_check"

CONFIRMED = "confirmed_in_pdf_text"
REPAIRED = "repaired_from_pdf_text"
NOT_FOUND = "not_found_in_pdf_text"
NO_TEXT = "no_pdf_text"
NOT_PDF = "not_pdf"
BLANK = "blank"
OFF = "check_off"
ERROR = "check_error"

# A page with fewer words than this is treated as a scan (no usable text layer).
MIN_WORDS = 30
# Longest token the repair may drop: a revision digit or letter, a stray cell.
MAX_DROPPED_CHARS = 2
# Shortest repaired value accepted, counting letters and digits only.
MIN_REPAIRED_ALNUM = 3

_BLANK_VALUES = {"", "none assigned", "nan", "none", "null"}
_DASHES = re.compile("[‐‑‒–—―−]")
# A match must not run on into a longer identifier: no letter/digit next to
# it, nor a joiner followed by one ("A-101" is not in "A-101.1" or "A-101-B").
_BEFORE = r"(?<![A-Za-z0-9])(?<![A-Za-z0-9][-./_])"
_AFTER = r"(?![A-Za-z0-9])(?![-./_][A-Za-z0-9])"
_SAME_LINE_SPACE = r"[^\S\r\n]+"


@dataclass(frozen=True)
class DocumentNumberCheck:
    value: object
    status: str


def is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in _BLANK_VALUES


def _normalize_text(text: str) -> str:
    return _DASHES.sub("-", text)


def phrase_in_text(value, text: Optional[str]) -> bool:
    """True when ``value`` appears in ``text`` as a whole phrase on one line."""
    tokens = _normalize_text(str(value or "")).split()
    if not tokens or not text:
        return False
    pattern = _BEFORE + _SAME_LINE_SPACE.join(re.escape(t) for t in tokens) + _AFTER
    return re.search(pattern, _normalize_text(text), re.IGNORECASE) is not None


def _alnum_count(value: str) -> int:
    return sum(ch.isalnum() for ch in value)


def repair_candidates(value) -> List[str]:
    """``value`` without a short leading and/or trailing token, most likely first."""
    tokens = str(value or "").split()
    if len(tokens) < 2:
        return []
    short_first = len(tokens[0]) <= MAX_DROPPED_CHARS
    short_last = len(tokens[-1]) <= MAX_DROPPED_CHARS
    candidates = []
    if short_last:
        candidates.append(tokens[:-1])
    if short_first:
        candidates.append(tokens[1:])
    if short_first and short_last and len(tokens) >= 3:
        candidates.append(tokens[1:-1])
    out = []
    for parts in candidates:
        text = " ".join(parts)
        if (
            _alnum_count(text) >= MIN_REPAIRED_ALNUM
            and any(ch.isdigit() for ch in text)
            and text not in out
        ):
            out.append(text)
    return out


# Letters Azure reads for a printed digit (HA-0066, 2026-11-23: "ME-O" for the printed
# "ME-0"). The same pairs as the Revision Field repair in field_corrections.
_LETTERS_FOR_DIGIT = {"0": "ODQU", "1": "ILT|!J", "2": "Z", "4": "A", "5": "S", "6": "GB", "7": "T", "8": "B", "9": "GQ"}


def _letter_for_digit(azure: str, printed: str) -> bool:
    """``azure`` is ``printed`` with at least one printed digit read as a look-alike letter.
    Only that: a digit Azure read never becomes a letter, another letter is another sheet."""
    if len(azure) != len(printed):
        return False
    changed = False
    for a, p in zip(azure.upper(), printed.upper()):
        if a == p:
            continue
        if a in _LETTERS_FOR_DIGIT.get(p, ""):
            changed = True
            continue
        return False
    return changed


def printed_lookalikes(value, page_text: str) -> List[str]:
    """Distinct one-line printed phrases that ``value`` misreads only by look-alike letters
    for digits, as printed. Whole tokens only: "ME-O" never matches inside "ME-01"."""
    want = _normalize_text(str(value or "")).split()
    found: List[str] = []
    for line in _normalize_text(page_text).splitlines():
        tokens = line.split()
        for start in range(len(tokens) - len(want) + 1):
            window = tokens[start:start + len(want)]
            if all(_letter_for_digit(a, p) or a.upper() == p.upper() for a, p in zip(want, window)) and any(
                    _letter_for_digit(a, p) for a, p in zip(want, window)):
                phrase = " ".join(window)
                if phrase not in found:
                    found.append(phrase)
    return found


def _letters_and_digits(text) -> str:
    return "".join(ch for ch in str(text or "").upper() if ch.isalnum())


def printed_nowhere(value, ocr_text: Optional[str]) -> bool:
    """
    True for a value with no digit that Azure's OCR text does not contain,
    letters and digits compared (spacing and punctuation ignored). No OCR text
    means no evidence, so False.
    """
    if is_blank(value):
        return False
    wanted = _letters_and_digits(value)
    if not wanted or any(ch.isdigit() for ch in wanted):
        return False
    if ocr_text is None or not str(ocr_text).strip():
        return False
    return wanted not in _letters_and_digits(ocr_text)


def check_document_number(value, page_text: Optional[str]) -> DocumentNumberCheck:
    """Decide one value against its page's text (``None`` = no text layer)."""
    if is_blank(value):
        return DocumentNumberCheck(value, BLANK)
    if page_text is None:
        return DocumentNumberCheck(value, NO_TEXT)
    if phrase_in_text(value, page_text):
        return DocumentNumberCheck(value, CONFIRMED)
    for candidate in repair_candidates(value):
        if phrase_in_text(candidate, page_text):
            return DocumentNumberCheck(candidate, REPAIRED)
    lookalikes = printed_lookalikes(value, page_text)
    if len(lookalikes) == 1 and _plausible_misread(str(value), lookalikes[0]):
        return DocumentNumberCheck(lookalikes[0], REPAIRED)
    return DocumentNumberCheck(value, NOT_FOUND)


def _plausible_misread(value: str, printed: str) -> bool:
    """The repair rule's size (three letters or digits), and a value that already reads as a
    number: a digit of its own or a letter the print keeps ("ME-O" keeps M and E). A value
    made only of look-alike letters ("ASB", a logo) could be any printed number ("458")."""
    if _alnum_count(printed) < MIN_REPAIRED_ALNUM:
        return False
    value = " ".join(_normalize_text(value).split())  # aligned with the printed phrase
    kept_letter = any(a.isalpha() and a.upper() == p.upper() for a, p in zip(value, printed))
    return kept_letter or any(ch.isdigit() for ch in value)


def _page_index(page_number) -> int:
    """EDDE's ``page``: 0 for a single-page file, N (from 1) for a split page."""
    try:
        number = int(float(page_number))
    except (TypeError, ValueError):
        return 0
    return number - 1 if number > 0 else 0


def pdf_page_text(pdf_path: str, page_number=0, min_words: int = MIN_WORDS) -> Optional[str]:
    """The page's own text, or None for a scan, a bad page or an unreadable file."""
    try:
        import fitz

        with fitz.open(pdf_path) as doc:
            index = _page_index(page_number)
            if index >= len(doc):
                return None
            text = doc[index].get_text()
            if len(text.split()) < min_words:
                return None
            return text
    except Exception as exc:  # noqa: BLE001 - a PDF must never stop a run
        _logger.debug("PDF text unreadable for %s (%s)", pdf_path, type(exc).__name__)
        return None


def check_row_document_number(
    value,
    source_path,
    page_number=0,
    *,
    page_text_reader: Callable[..., Optional[str]] = pdf_page_text,
) -> DocumentNumberCheck:
    """Check one row: ``source_path`` is the original input file."""
    if is_blank(value):
        return DocumentNumberCheck(value, BLANK)
    if not str(source_path or "").lower().endswith(".pdf") or not os.path.exists(
        str(source_path)
    ):
        return DocumentNumberCheck(value, NOT_PDF)
    return check_document_number(value, page_text_reader(str(source_path), page_number))


def apply_document_number_check(frame: pd.DataFrame, *, enabled: bool) -> pd.DataFrame:
    """
    Check every row's ``document_id`` and add the two audit columns.

    ``document_number_azure`` keeps Azure's value; ``document_number_check``
    says what happened. Disabled, values are untouched but the columns are
    still added, so runs with and without the check line up.
    """
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    has_ids = DOCUMENT_ID_COLUMN in out.columns
    originals = list(out[DOCUMENT_ID_COLUMN]) if has_ids else [None] * len(out)
    values, statuses = [], []
    texts: dict = {}

    def cached_reader(path, page_number):
        key = (path, _page_index(page_number))
        if key not in texts:
            texts[key] = pdf_page_text(path, page_number)
        return texts[key]

    paths = list(out["image_path"]) if "image_path" in out.columns else [""] * len(out)
    pages = list(out["page"]) if "page" in out.columns else [0] * len(out)
    for original, path, page in zip(originals, paths, pages):
        if not has_ids:
            values.append(original)
            statuses.append(BLANK)
            continue
        if not enabled:
            values.append(original)
            statuses.append(OFF)
            continue
        try:
            result = check_row_document_number(
                original, path, page, page_text_reader=cached_reader
            )
        except Exception as exc:  # noqa: BLE001 - one bad row must not stop a run
            _logger.warning("Document # check failed for %s (%s)", path, type(exc).__name__)
            result = DocumentNumberCheck(original, ERROR)
        values.append(result.value)
        statuses.append(result.status)
        if result.status == REPAIRED:
            _logger.info(
                "Document # repaired from PDF text | file=%s azure=%r value=%r",
                os.path.basename(str(path)),
                original,
                result.value,
            )
    if has_ids:
        out[DOCUMENT_ID_COLUMN] = values
    out[AZURE_COLUMN] = originals
    out[STATUS_COLUMN] = statuses
    return out
