"""Dates written with a month name: copied from edde-api ``utils.month_name_date`` (2026-12-01, commit 808f3d7).

edde-vision cannot import ``utils`` (it loads torch). The tables and patterns below are EDDE's, unchanged;
``month_name_iso`` returns ISO instead of EDDE's MM/DD/YYYY. Keep in step with EDDE by hand.
"""
import re
import unicodedata
from datetime import date, datetime
from typing import Optional

# Month names datefinder can't read (Spanish, French, "SEPT."), with accents removed.
_MONTH_NAMES = {
    **dict.fromkeys(("JANUARY", "JAN", "ENERO", "ENE", "JANVIER", "JANV"), 1),
    **dict.fromkeys(("FEBRUARY", "FEB", "FEBRERO", "FEVRIER", "FEVR", "FEV"), 2),
    **dict.fromkeys(("MARCH", "MAR", "MARZO", "MARS"), 3),
    **dict.fromkeys(("APRIL", "APR", "ABRIL", "ABR", "AVRIL", "AVR"), 4),
    **dict.fromkeys(("MAY", "MAYO", "MAI"), 5),
    **dict.fromkeys(("JUNE", "JUN", "JUNIO", "JUIN"), 6),
    **dict.fromkeys(("JULY", "JUL", "JULIO", "JUILLET", "JUIL"), 7),
    **dict.fromkeys(("AUGUST", "AUG", "AGOSTO", "AGO", "AOUT"), 8),
    **dict.fromkeys(("SEPTEMBER", "SEPT", "SEP", "SEPTIEMBRE", "SETIEMBRE", "SEPTEMBRE"), 9),
    **dict.fromkeys(("OCTOBER", "OCT", "OCTUBRE", "OCTOBRE"), 10),
    **dict.fromkeys(("NOVEMBER", "NOV", "NOVIEMBRE", "NOVEMBRE"), 11),
    **dict.fromkeys(("DECEMBER", "DEC", "DICIEMBRE", "DIC", "DECEMBRE"), 12),
}
_MONTH = r"(?<![A-Z])(?P<month>[A-Z]{3,10})\.?"
_YEAR = r"(?P<year>\d{4}|\d{2})(?!\d)"
_JOIN = r"(?:\s*(?:,|/|-|'|’|\.)\s*|\s+)(?:(?:DE|DEL)\s+)?"
# Most specific first: "21 DE JUNIO 2010", "SEPT. 4/84", "DICIEMBRE / 2011".
_MONTH_NAME_PATTERNS = (
    re.compile(r"(?<!\d)(?P<day>\d{1,2})" + _JOIN + _MONTH + _JOIN + _YEAR),
    re.compile(_MONTH + _JOIN + r"(?P<day>\d{1,2})" + _JOIN + _YEAR),
    re.compile(_MONTH + r"(?:" + _JOIN + r")?" + _YEAR),
)


def month_name_date(text, today=None):
    """MM/DD/YYYY of the one date in ``text`` written with a month name (English,
    Spanish, French; "SEPT.", "DE", "DEL"), or None. A two-digit year is in the past
    century when this one would put it in the future; no day means the 1st (as EDDE
    does for "MAY 2023"). None for no such date, two of them, or a date in the future."""
    today = today or datetime.now().date()
    plain = "".join(
        c for c in unicodedata.normalize("NFKD", str(text or "").upper()) if not unicodedata.combining(c)
    )
    for pattern in _MONTH_NAME_PATTERNS:
        found = []
        for match in pattern.finditer(plain):
            month = _MONTH_NAMES.get(match.group("month"))
            if not month:
                continue
            year = int(match.group("year"))
            if year < 100:
                year += 2000 if 2000 + year <= today.year else 1900
            day = int(match.groupdict().get("day") or 1)
            try:
                found.append(date(year, month, day))
            except ValueError:
                return None
        if found:
            if len(set(found)) != 1 or not date(1900, 1, 1) <= found[0] <= today:
                return None
            return found[0].strftime("%m/%d/%Y")
    return None


def month_name_iso(text, today=None) -> Optional[str]:
    """``month_name_date`` as YYYY-MM-DD."""
    got = month_name_date(text, today)
    if not got:
        return None
    m, d, y = got.split("/")
    return f"{y}-{m}-{d}"
