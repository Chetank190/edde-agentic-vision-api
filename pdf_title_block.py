"""
The sheet number and title printed in a PDF's own title block.

Used by field_corrections to fill a Document # or Description that is still blank after
Azure and the other checks; never to replace a value. Two pieces of evidence, most trusted
first:

1. A sheet-number-shaped token printed beside a "SHEET NO." / "DWG NO." / "DRAWING NO."
   label: below it within a few lines, or to its right on the same line. Among several,
   the one in larger type, standing alone, nearer the bottom-right corner, with a
   discipline prefix wins ("SEE A-501" callouts in the notes lose).
2. A title line: exactly one line in the page's largest type that reads
   "<sheet number> [-] <title>" (CN Tower SK and TM sheets: "SK7 - INTERIOR ELEVATIONS",
   "TM-1.1 HR DEPARTMENT PLAN - HVAC DEMOLITION"). It also gives the title.

The label wins when both exist (UHN prints "M12 - DEMOLITION PART PLAN" in big type, where
M12 is a room and the sheet beside DRAWING NO. is S2-01).

Its unlabelled guess (largest standalone token) is not
ported: on EDDE's labelled drawings it filled 13 of 29 blank Document #s wrongly (postal
codes "M5G", fixture tags "P1"). Measured on 209 labelled text-layer PDFs: 21 of 29 blank
Document #s filled, all 21 as in Echo; 17 of 20 blank Descriptions filled, 15 as in Echo
(2 keep the longer printed title). On 59 unseen CN Tower PDFs both finders matched Echo
whenever they answered.

Scans, non-PDF inputs and unreadable pages give nothing. Nothing here raises.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

_logger = logging.getLogger(__name__)

LABEL_RULE = "pdf_sheet_label"
TITLE_LINE_RULE = "pdf_title_line"

# Letter runs that start tokens shaped like sheet numbers but are not: revisions,
# notes, units, phone and job numbers (sheets.rs NOT_DISCIPLINES).
NOT_DISCIPLINES = frozenset(
    {
        "REV",
        "R",
        "NO",
        "NOS",
        "NUM",
        "NTS",
        "SHT",
        "DWG",
        "PH",
        "TEL",
        "FAX",
        "FT",
        "IN",
        "LF",
        "SF",
        "SQ",
        "EA",
        "TYP",
        "MIN",
        "MAX",
        "OF",
        "AT",
        "BY",
        "JOB",
        "PROJ",
        "ISSUE",
    }
)
# Discipline letters (US National CAD Standard and common variants).
DISCIPLINES = frozenset(
    {
        "A",
        "AD",
        "AS",
        "C",
        "CS",
        "D",
        "E",
        "ED",
        "EP",
        "FP",
        "G",
        "GN",
        "I",
        "ID",
        "L",
        "M",
        "P",
        "PL",
        "Q",
        "S",
        "SD",
        "T",
        "TC",
        "X",
    }
)
_LABELS = frozenset(
    {
        "SHEET NO",
        "SHEET NUMBER",
        "SHEET",
        "SHT NO",
        "DWG NO",
        "DRAWING NO",
        "DRAWING NUMBER",
        "DRAWING",
        "SHEET ID",
    }
)
_TITLE_LINE = re.compile(r"^(\S+)\s+(?:[-–—]\s+)?(\S.*)$")
# A title line is in the page's largest type: at least this share of the largest size.
TITLE_SIZE_SHARE = 0.9
# ... and its title has at least this many letters (MBS "V2 0" is not a title line).
TITLE_MIN_LETTERS = 3


@dataclass(frozen=True)
class TextRun:
    """A run of text; position (top-left) and height as fractions of the page as shown."""

    text: str
    x: float
    y: float
    h: float


@dataclass(frozen=True)
class TitleBlock:
    number: Optional[str]
    number_rule: Optional[str]  # LABEL_RULE | TITLE_LINE_RULE | None
    title: Optional[str]


def sheet_token(token: str) -> Optional[str]:
    """The sheet number in a token when it looks like one: "A-201", "a2.01" -> "A2.01",
    "(M-3)" -> "M-3", "SK7". Dates, scales, job numbers and plain numbers give None."""
    t = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", str(token or ""))
    if len(t) < 2 or len(t) > 12 or not t.isascii():
        return None
    letters = re.match(r"[A-Za-z]*", t).group(0)
    if not letters or len(letters) > 4 or letters.upper() in NOT_DISCIPLINES:
        return None
    rest = t[len(letters) :]
    if rest[:1] in ("-", ".", "_", " "):
        rest = rest[1:]
    if not rest[:1].isdigit():
        return None
    # Digits with at most two separators, then up to two letters ("A-201a", "S1.01B").
    body = rest.rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
    if len(rest) - len(body) > 2 or body.endswith((".", "-")):
        return None
    digits = sum(ch.isdigit() for ch in body)
    separators = sum(ch in ".-" for ch in body)
    if (
        digits == 0
        or digits > 6
        or separators > 2
        or ".." in body
        or "--" in body
        or any(not ch.isdigit() and ch not in ".-" for ch in body)
    ):
        return None
    return t.upper()


def tokens(line: str) -> List[str]:
    """Every sheet-number-shaped token in a line; "5538-A2.01" gives "A2.01"."""
    out = []
    for word in re.split(r"[\s,;/|]", str(line or "")):
        found = sheet_token(word)
        if not found and "-" in word:
            found = sheet_token(word.split("-", 1)[1])  # a job-number prefix glued on
        if found:
            out.append(found)
    return out


def is_number_label(text: str) -> bool:
    """A label that says "the sheet number is next to me"."""
    words = " ".join(
        "".join(
            ch for ch in str(text or "").upper() if ch.isalpha() or ch == " "
        ).split()
    )
    return words in _LABELS or words.startswith(("SHEET NO", "DRAWING NO", "DWG NO"))


def _discipline_bonus(number: str) -> float:
    return 1.0 if re.match(r"[A-Z]*", number).group(0) in DISCIPLINES else 0.0


def _beside(run: TextRun, label: TextRun) -> bool:
    dx, dy = run.x - label.x, run.y - label.y
    below = -0.04 < dx < 0.12 and -0.005 < dy < 0.05
    right_on_same_line = 0.0 < dx < 0.2 and abs(dy) < max(label.h, 0.004) * 1.5
    return below or right_on_same_line


def labelled_number(runs: List[TextRun]) -> Optional[str]:
    """The sheet number printed beside a sheet-number label, or None (no label, nothing beside it)."""
    if not runs:
        return None
    max_h = max(r.h for r in runs)
    if max_h <= 0:
        return None
    labels = [r for r in runs if is_number_label(r.text)]
    if not labels:
        return None
    best: Optional[Tuple[float, str]] = None
    for r in runs:
        found = tokens(r.text)
        alone = len(found) == 1 and sheet_token(r.text.strip()) is not None
        if not found or not any(_beside(r, label) for label in labels):
            continue
        for t in found:
            score = (
                6.0
                + 4.0 * r.h / max_h
                + (2.0 if alone else 0.0)
                + (r.x + r.y) / 2.0
                + _discipline_bonus(t)
            )
            if best is None or score > best[0]:
                best = (score, t)
    return best[1] if best else None


def title_line(runs: List[TextRun]) -> Optional[Tuple[str, str]]:
    """(number, title) of the one "<sheet number> [-] <title>" line in the largest type."""
    if not runs:
        return None
    max_h = max(r.h for r in runs)
    found = set()
    for r in runs:
        if max_h <= 0 or r.h < TITLE_SIZE_SHARE * max_h:
            continue
        match = _TITLE_LINE.match(r.text.strip())
        if not match:
            continue
        number, title = sheet_token(match.group(1)), match.group(2).strip()
        if number and sum(ch.isalpha() for ch in title) >= TITLE_MIN_LETTERS:
            found.add((number, title))
    return found.pop() if len(found) == 1 else None


def text_runs(pdf_path, page_number=0) -> Optional[List[TextRun]]:
    """The page's text runs (PyMuPDF spans), or None for a scan, a non-PDF or an unreadable page."""
    from document_number_check import MIN_WORDS, _page_index

    path = str(pdf_path or "")
    if not path.lower().endswith(".pdf") or not os.path.exists(path):
        return None
    try:
        import fitz

        with fitz.open(path) as doc:
            index = _page_index(page_number)
            if index >= len(doc):
                return None
            page = doc[index]
            if len(page.get_text().split()) < MIN_WORDS:
                return None
            shown, matrix = page.rect, page.rotation_matrix
            runs = []
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        text = span["text"].strip()
                        if not text:
                            continue
                        box = fitz.Rect(span["bbox"]) * matrix
                        runs.append(
                            TextRun(
                                text,
                                (box.x0 - shown.x0) / shown.width,
                                (box.y0 - shown.y0) / shown.height,
                                span["size"] / shown.height,
                            )
                        )
            return runs
    except Exception as exc:  # noqa: BLE001 - a PDF must never stop a run
        _logger.debug(
            "PDF title block unreadable for %s (%s)", path, type(exc).__name__
        )
        return None


def title_block_values(pdf_path, page_number=0) -> Optional[TitleBlock]:
    """Sheet number (label first, then the title line) and title of a text-layer PDF page."""
    runs = text_runs(pdf_path, page_number)
    if not runs:
        return None
    line = title_line(runs)
    number = labelled_number(runs)
    if number:
        return TitleBlock(number, LABEL_RULE, line[1] if line else None)
    if line:
        return TitleBlock(line[0], TITLE_LINE_RULE, line[1])
    return None
