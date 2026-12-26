"""
Phrases a zone label may appear as on a drawing.

A taxonomy says "Floor 03"; the sheet says "3RD FLOOR", "LEVEL 3" or "FLR 3".
Requiring the taxonomy spelling verbatim is why SO-24250115's zone
corroboration matched a revision date ("OCT. 03. 2023") instead of the floor
the sheet actually names. Every phrase returned here is normalized (lowercase,
punctuation collapsed) and meant to be matched on token boundaries, so
"level 3" never fires inside "level 30" and the room number "C3155" is one
token that matches nothing.

Level-name suffixes ("Floor 2 - Main Floor") are taken only from an
allowlist: an arbitrary suffix such as "Mechanical Room" appears on far too
many drawings to be evidence of a floor.
"""
from __future__ import annotations

import re
from typing import List

from .value_normalize import is_missing

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_LEVEL_WORDS = ("floor", "level", "lvl", "flr", "fl")
_ORDINAL_WORDS = ("floor", "flr", "level", "fl")
_NUMBERED = re.compile(
    r"^(?:(?:floor|level|lvl|flr|fl|storey|story)\s+)?0*(\d{1,3})(?:\s+(.+))?$"
)
_LETTERED = re.compile(r"^(?:floor|level|lvl|flr|fl)\s+([a-z]{1,2})$")

# Level names that may follow a number ("Floor 2 - Main Floor") and are
# distinctive enough to stand as evidence on their own.
_LEVEL_NAMES = frozenset(
    {
        "basement", "sub basement", "penthouse", "roof", "mezzanine",
        "ground floor", "ground level", "main floor", "lower floor",
        "upper floor", "lower level", "upper level", "parking", "concourse",
    }
)
_WORD_ORDINALS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
}
_LETTER_NAMES = {
    "m": ("mezzanine", "mezz"),
    "g": ("ground floor", "ground level"),
    "b": ("basement",),
    "p": ("penthouse",),
}
_SYNONYMS = {
    "mezzanine": ("mezz",),
    "ground floor": ("ground level",),
    "ground level": ("ground floor",),
    "basement": ("bsmt",),
}


def _norm(value) -> str:
    if is_missing(value):
        return ""
    return _NON_ALNUM.sub(" ", str(value).lower()).strip()


def ordinal(n: int) -> str:
    """1 -> "1st", 2 -> "2nd", 11 -> "11th", 21 -> "21st"."""
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def is_level_label(value) -> bool:
    """
    True for a label that names a level: "Floor 03", "Level 2", "03", "Floor M".

    Some organizations file their levels in the *building* field (ns_health's
    Colchester site lists "Level 1".."Level 4 Penthouses" as buildings), so the
    building matcher needs the same test the zone matcher uses.
    """
    key = _norm(value)
    return bool(key) and bool(_NUMBERED.match(key) or _LETTERED.match(key))


_LEVEL_WORD_FIRST = re.compile(r"^(?:floor|level|lvl|flr|fl|storey|story)\s")


def is_level_building_name(value) -> bool:
    """
    True for a *building* name that is a level ("Floor 02", "Level 4 Penthouses", "03", "2 Main Floor"), so the
    building matcher may give it the zone spellings. A number followed by other words is a numbered building, not a
    level: toh's Civic Campus files "07 - Emergency" and "13 - V - Grimes Lodge", which ``is_level_label`` accepts,
    so "LEVEL 7" and "FLOOR 13" on General Campus sheets wrote those buildings (SO-20260397, learning/35).
    """
    key = _norm(value)
    if not key:
        return False
    if _LETTERED.match(key):
        return True
    numbered = _NUMBERED.match(key)
    if not numbered:
        return False
    if _LEVEL_WORD_FIRST.match(key):
        return True
    suffix = (numbered.group(2) or "").strip()
    return not suffix or suffix in _LEVEL_NAMES


def zone_variants(leaf) -> List[str]:
    """Every normalized phrase ``leaf`` may appear as, longest first."""
    key = _norm(leaf)
    if not key:
        return []
    out = {key}
    numbered = _NUMBERED.match(key)
    if numbered:
        n = int(numbered.group(1))
        suffix = (numbered.group(2) or "").strip()
        for word in _LEVEL_WORDS:
            out.add(f"{word} {n}")
            out.add(f"{word} {n:02d}")
        for word in _ORDINAL_WORDS:
            out.add(f"{ordinal(n)} {word}")
        if n in _WORD_ORDINALS:
            out.add(f"{_WORD_ORDINALS[n]} floor")
            out.add(f"{_WORD_ORDINALS[n]} level")
        if suffix in _LEVEL_NAMES:
            out.add(suffix)
            out.update(_SYNONYMS.get(suffix, ()))
    else:
        lettered = _LETTERED.match(key)
        if lettered:
            letter = lettered.group(1)
            for word in _LEVEL_WORDS:
                out.add(f"{word} {letter}")
            out.update(_LETTER_NAMES.get(letter, ()))
        elif key.endswith(" wing"):
            out.add(f"wing {key[:-5]}")
    out.update(_SYNONYMS.get(key, ()))
    return sorted(out, key=lambda phrase: (-len(phrase), phrase))
