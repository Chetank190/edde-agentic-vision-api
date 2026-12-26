"""Feet and inches as drawings print them, read one way everywhere (2026-12-23).

``calibrate`` (dimensions), ``heights`` (ceiling tags, door heights) and ``levels`` (level marks) each decide what
may stand around a number: a sign or EL for a level, CLG or AFF for a ceiling, nothing for a dimension. The number
itself is read here: feet, inches and a fraction, and a stacked fraction the PDF runs together (2'-9 3/8" comes out
as 2'-938": 47 such texts in the three jobs, GEN-07268 first; learning/45). Before this, only dimensions knew the
run-together fraction, and a level mark or ceiling tag with 12 or more inches was read as printed.

``QUOTES`` straightens the quote marks PDFs use for feet and inches. ``calibrate`` keeps its narrower set for now:
straightening the curly double quote too would make about 500 words like "1\u201d" in the jobs' notes read as
dimensions, which needs its own before-and-after (learning/46).
"""
from typing import Optional, Tuple

QUOTES = str.maketrans({"\u2032": "'", "\u2019": "'", "\u2018": "'", "\u2033": '"', "\u201d": '"', "\u201c": '"'})
FRACTION_DENOMINATORS = (2, 4, 8, 16, 32, 64)


def clean(text: Optional[str]) -> str:
    """Straight quote marks and single spaces."""
    return " ".join((text or "").translate(QUOTES).split())


def run_together(digits: str) -> Optional[Tuple[int, float]]:
    """``"938"`` -> (9, 3/8): inches 0-11 then an odd numerator over 2, 4, 8 ... 64, the one reading there is; None
    when there is none or more than one (a feet-and-inches dimension never prints 12 inches or more)."""
    found = []
    for i in (1, 2):
        whole, rest = digits[:i], digits[i:]
        if not rest or int(whole) > 11:
            continue
        for j in range(1, len(rest)):
            num, den = int(rest[:j]), int(rest[j:])
            if rest[0] != "0" and rest[j] != "0" and den in FRACTION_DENOMINATORS and num % 2 == 1 and num < den:
                found.append((int(whole), num / den))
    return found[0] if len(found) == 1 else None


def inches(ft: Optional[str], inch: Optional[str], num: Optional[str] = None, den: Optional[str] = None
           ) -> Optional[float]:
    """All the inches in feet, inches and a fraction as printed (digit strings, or None for a part not printed).
    With feet, 12 inches or more and no fraction is a run-together fraction, or no reading (None). A zero
    denominator is no fraction."""
    whole = int(inch or 0)
    frac = int(num) / int(den) if num and den and int(den) else 0.0
    if ft and whole >= 12 and not frac:
        split = run_together(inch)
        if split is None:
            return None
        whole, frac = split
    return int(ft or 0) * 12 + whole + frac
