"""A short, readable digest of a sheet's text layer for the first message (from ``summary_bench``).

Reading order is kept; tokens that are only numbers (dimensions, coordinates) are dropped, and
a word already seen three times (legends, schedules) is not repeated. Codes with letters
(``PC350``, ``A-TGH``) stay, and so does a number right after a place word (``LEVEL 2``).
"""

import collections
import re
from typing import Optional

STOP = set("the and to of a an in on for with be is are as at by or all from this that not no shall will see "
           "under per new existing".split())
PLACE = set("level levels floor floors room rooms suite zone phase sector area bulletin addendum unit".split())


def digest(text: Optional[str], max_chars: int = 1500) -> str:
    seen = collections.Counter()
    kept = []
    for tok in (text or "").split():
        letters = sum(c.isalpha() for c in tok)
        digits = sum(c.isdigit() for c in tok)
        after_place = bool(kept) and kept[-1].lower().strip(".,:#") in PLACE
        if letters < 2 and not (letters >= 1 and digits >= 1) and not (after_place and digits):
            continue
        key = tok.lower().strip(".,;:()[]\"'")
        seen[key] += 1
        if key not in STOP and seen[key] > 3:
            continue
        kept.append(tok)
    s = " ".join(kept)
    if len(s) > max_chars:
        s = s[:max_chars].rsplit(" ", 1)[0]
    return s


_TITLE_BLOCK_LABEL = re.compile(
    r"\b(?:PROJECT|PROJET|JOB|TITLE|TITRE|DRAWING|DWG|DESSIN|SHEET|DATE|REV|REVISION|REVISIONS|SCALE|ECHELLE"
    r"|CONTRACT|CLIENT|OWNER|ARCHITECTS?|ENGINEERS?|CONSULTANTS?|CONTRACTOR|DRAWN|CHECKED|APPROVED|DESIGNED"
    r"|NUMBER|NO\.|AS[\s-]?BUILT|ISSUED|STAMP|SEAL)\b", re.I)


def ocr_digest(text: Optional[str], max_chars: int = 2500, after: int = 2) -> str:
    """A scan's OCR text (Document Intelligence Read, reading order) for the model's first message: the lines at and
    just after a title-block label (PROJECT, TITLE, JOB NO., DATE, REV...) first, then the other lines in order,
    up to ``max_chars``, joined with `` | ``. Lines without a letter or a digit are left out, repeats once."""
    lines, seen = [], set()
    for line in (text or "").splitlines():
        line = " ".join(line.split())
        if not re.search(r"[A-Za-z0-9]", line) or line.lower() in seen:
            continue
        seen.add(line.lower())
        lines.append(line)
    near = set()
    for i, line in enumerate(lines):
        if _TITLE_BLOCK_LABEL.search(line):
            near.update(range(max(0, i - 1), min(len(lines), i + after + 1)))
    ordered = [lines[i] for i in sorted(near)] + [line for i, line in enumerate(lines) if i not in near]
    out, size = [], 0
    for line in ordered:
        if size + len(line) + 3 > max_chars:
            break
        out.append(line)
        size += len(line) + 3
    return " | ".join(out)


def summary_words(text: Optional[str], max_words: int = 250) -> str:
    """A scan's printed words for its summary (2026-12-22, learning/45): the OCR text's words of 3 letters or more
    with no digit in them, each once (case aside), in reading order, up to ``max_words``. A token with a digit
    (A-101, E1.215, 2'-6", 1-EAST) is left out whole: the OCR hint pulled hand-lettered numbers toward Read's
    misreads (learning/35), and these words are for the summary only."""
    out, seen = [], set()
    for tok in (text or "").split():
        word = tok.strip(".,;:()[]{}\"'|/*#&")
        if len(word) < 3 or re.search(r"[0-9]", word) or not re.fullmatch(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]", word):
            continue
        if word.lower() in seen:
            continue
        seen.add(word.lower())
        out.append(word)
        if len(out) >= max_words:
            break
    return " ".join(out)

