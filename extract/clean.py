"""From what the vision agent read to what the cleaned Echo file may say.

Steps (1-2 from EDDE's ``field_corrections``, the rest from EDDE's ``utils_dataclean`` and the
summary bench; see ``echo_rules`` and ``summary_check``):

1. the evidence rule: on a sheet with a text layer, a value not printed in that text is blanked
   (a name is dropped, an ISO date without its parts printed is dropped). Scans cannot be
   checked and are left as read.
2. the org's own lists, through EDDE's ``field_corrections`` functions unchanged: Site -> one of
   the org's sites, Authors -> the org's spelling, Revision Status -> the org's status list,
   Revision Number cleanup, drafter initials dropped, Revision Name -> the printed phrase.

Nothing here invents a value. Every change is returned as a note for the raw file's
``vision_corrections`` column.
"""

import datetime
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config
from extract import echo_rules
from extract import revision_table as rt
from extract.evidence import authors_list, printed_in, unglue_dates
from extract.summary_check import check_summary
from extract.schema import ANSWER_TEXT_FIELDS, EVIDENCE_FIELDS, blank, iso_date, text_or_none

CONFIG_INI = os.path.join(config.VISION_ROOT, "config.ini")


@dataclass
class OrgContext:
    org: str = ""
    ctx: object = None  # field_corrections.FieldCorrectionContext, or None without an org
    summary: Dict[str, object] = field(default_factory=dict)
    # the org's buildings as (building, site), from its location tree (baseline-cad-api /taxonomy):
    # a building printed on the sheet tells its site (site_of_printed_building)
    buildings: List[tuple] = field(default_factory=list)


def is_placeholder_site(name) -> bool:
    """A site-list entry that is no site: the taxonomy's bucket for buildings without one (``__unassigned__``, a
    ``__name__`` key) or a stand-in such as ``TBD`` / ``None Assigned``. toh's list from baseline-cad-api carries
    ``__unassigned__``; given to the model as a known site it was the answer on GEN-07649 and GEN-07603
    (SO-20260397, 2026-12-08, learning/35)."""
    import field_corrections as fc

    s = str(name or "").strip()
    return (s.startswith("__") and s.endswith("__")) or s.lower() in fc._PLACEHOLDER_SITES


def real_site_names(site_names) -> List[str]:
    """The org's site names without placeholders (``is_placeholder_site``), in their order."""
    return [str(s).strip() for s in site_names or [] if not is_placeholder_site(s)]


def org_buildings(org: str, site_names, waits=(3, 8)) -> List[tuple]:
    """``[(building, site)]``: the depth-0 nodes of the org's location tree under one of its own sites; ``[]`` when
    the API has no tree for the org (a new client) or does not answer. Never raises."""
    from vision_engine.org_locations_fetch import get_org_locations

    sites = {str(s).strip() for s in site_names or [] if str(s).strip()}
    for wait in (0,) + tuple(waits):
        if wait:
            time.sleep(wait)
        try:
            tree = get_org_locations(org) or {}
        except Exception:  # noqa: BLE001
            continue
        return [(str(n["value"]).strip(), site) for site, nodes in tree.items() if site in sites
                for n in nodes or [] if isinstance(n, dict) and str(n.get("depth", "")) == "0" and n.get("value")]
    return []


def load_org_context(org: str, config_path: str = CONFIG_INI) -> OrgContext:
    """The org's sites, authors, statuses and projects from baseline-cad-api; never raises
    (``prepare_field_corrections`` logs and leaves a rule off when a list is unavailable)."""
    org = (org or "").strip()
    if not org:
        return OrgContext(summary={"org": "", "note": "no org: only the evidence rule runs"})
    import field_corrections as fc

    ctx = fc.prepare_field_corrections(org, config_path)
    ctx.site_names = real_site_names(ctx.site_names)  # never offer or keep a bucket key as a site
    # the cloud API answers 504 now and then on a cold index: ask again for each list that came
    # back empty before the rule is left off (an empty list is also what a failed fetch leaves)
    from vision_engine import edde_authors

    wanted = [
        ("authors_from_org_list", "authors", lambda: fc.build_author_index(edde_authors.get_org_authors(org))),
        ("revision_status_from_org_list", "revision_statuses",
         lambda: edde_authors.get_org_field_values(org, fc.REVISION_STATUS_FIELD)),
        ("site_from_project_name", "projects",
         lambda: edde_authors.get_org_field_values(org, fc.PROJECT_NAME_FIELD)),
    ]
    for switch, attr, fetch in wanted:
        if not ctx.settings.get(switch) or getattr(ctx, attr):
            continue
        for wait in (3, 8, 15):
            time.sleep(wait)
            try:
                got = fetch()
            except Exception:  # noqa: BLE001
                continue
            if got:
                setattr(ctx, attr, got)
                break
    buildings = org_buildings(org, ctx.site_names) if ctx.site_names else []
    return OrgContext(org, ctx, {
        "org": org, "sites": len(ctx.site_names), "buildings": len(buildings), "authors": len(ctx.authors),
        "revision_statuses": len(ctx.revision_statuses), "projects": len(ctx.projects)}, buildings)


@dataclass
class Cleaned:
    values: Dict[str, object]
    notes: List[str] = field(default_factory=list)
    blanked: List[str] = field(default_factory=list)
    summary_check: Dict[str, object] = field(default_factory=dict)
    # firms kept as read from the image only, beside an org author: the job's other sheets must show them too
    # (``jobwide.author_support``)
    unverified_authors: List[str] = field(default_factory=list)


def iso_supported(iso: Optional[str], printed: Optional[str]) -> bool:
    """The ISO date's parts are all in the printed date (``06 2017`` cannot give a day)."""
    if not iso or not printed:
        return False
    y, m, d = (int(p) for p in iso.split("-"))
    nums = [int(n) for n in re.findall(r"\d+", printed)]
    year_ok = y in nums or (y % 100) in nums
    if re.search(r"[A-Za-z]{3}", printed):  # a month name: month cannot be compared by number
        return year_ok and d in nums
    return year_ok and m in nums and d in nums


_OLDEST = datetime.date(1950, 1, 1)


def _year_of(token: str, today: datetime.date) -> Optional[int]:
    if len(token) == 4:
        return int(token)
    if len(token) == 2:
        n = int(token)
        return 2000 + n if n <= today.year % 100 else 1900 + n
    return None


def date_readings(printed: Optional[str], today: Optional[datetime.date] = None) -> Dict[str, str]:
    """Every real, non-future ISO date a numeric date ``a b c`` can mean, by order (YMD / DMY /
    MDY). Empty when the text names a month or has no three numbers (``06 2017``)."""
    today = today or datetime.date.today()
    if not printed or re.search(r"[A-Za-z]{3}", printed):
        return {}
    nums = re.findall(r"\d+", printed)
    if len(nums) != 3:
        return {}
    a, b, c = nums
    out = {}
    for order, (y, m, d) in {"YMD": (a, b, c), "DMY": (c, b, a), "MDY": (c, a, b)}.items():
        year = _year_of(y, today)
        if year is None:
            continue
        try:
            dt = datetime.date(year, int(m), int(d))
        except ValueError:
            continue
        if _OLDEST <= dt <= today:
            out[order] = dt.isoformat()
    return out


def hint_order(hint: Optional[str]) -> Optional[str]:
    """``YMD`` / ``DMY`` / ``MDY`` from a printed format such as ``YY/MM/DD`` or ``DY MM YR``."""
    if not hint:
        return None
    words = [w for w in re.split(r"[^A-Za-z]+", hint.upper()) if w]
    if len(words) == 3:
        order = "".join(w[0] for w in words)
    else:
        order = "".join(dict.fromkeys(re.sub(r"[^DMY]", "", hint.upper())))
    return order if order in {"YMD", "DMY", "MDY"} else None


def date_order_vote(printed: Optional[str]) -> Optional[str]:
    """``DMY`` or ``MDY`` when a numeric date with a four-digit year can only be read one of
    those ways (``09/24/2021`` is month first), else None. These votes make an org's convention."""
    nums = re.findall(r"\d+", printed or "")
    if not printed or re.search(r"[A-Za-z]{3}", printed) or len(nums) != 3 or len(nums[2]) != 4:
        return None
    ok = [o for o in date_readings(printed) if o in ("DMY", "MDY")]
    return ok[0] if len(ok) == 1 else None


_NUMERIC_DATE = re.compile(r"(?<![\d/.\-])(\d{1,4})([-/.])(\d{1,2})\2(\d{2,4})(?![\d/.\-])")


def _date_shape(m) -> tuple:
    return m.group(2), len(m.group(1)), len(m.group(4))


def sheet_date_order(printed: Optional[str], text: str, today: Optional[datetime.date] = None) -> Optional[str]:
    """The order the sheet itself writes numeric dates in: other dates of the same shape (separator,
    digits before the first and after the last separator) that can only be read one way.
    ``28/03/24`` next to ``03/04/24`` makes the sheet day-first (CNT-09142); ``09/13/22`` next to
    ``05/05/25`` makes it month-first (CNT-08988). None when they disagree or there are none."""
    m = _NUMERIC_DATE.search(printed or "")
    if not m:
        return None
    shape = _date_shape(m)
    orders = set()
    for other in _NUMERIC_DATE.finditer(text or ""):
        if _date_shape(other) != shape or other.group(0) == m.group(0):
            continue
        readings = date_readings(other.group(0), today)
        if len(readings) == 1:
            orders.add(next(iter(readings)))
    return orders.pop() if len(orders) == 1 else None


SEQUENCE_MIN_DATES = 3


def revision_sequence_order(printed: Optional[str], text: str, today: Optional[datetime.date] = None) -> Optional[str]:
    """The one order in which the sheet's dates of ``printed``'s shape, as the text layer lists them, are all real
    dates running in sequence (a revision table, top down or bottom up), or None. At least three distinct dates.
    Elekta's ``12/05/23``, ``13/06/23``, ``03/10/23`` (rows A, B, C) run in order only day-first: year-first they
    jump 2012, 2013, 2003, and ``13/06`` has no month-first reading (GEN-07332..07371, learning/30)."""
    m = _NUMERIC_DATE.search(printed or "")
    if not m:
        return None
    shape = _date_shape(m)
    seq: List[str] = []
    for other in _NUMERIC_DATE.finditer(text or ""):
        if _date_shape(other) == shape and other.group(0) not in seq:
            seq.append(other.group(0))
    if m.group(0) not in seq or len(seq) < SEQUENCE_MIN_DATES:
        return None
    fits = []
    for order in ("DMY", "MDY", "YMD"):
        isos = [date_readings(d, today).get(order) for d in seq]
        if None in isos:
            continue
        if all(a <= b for a, b in zip(isos, isos[1:])) or all(a >= b for a, b in zip(isos, isos[1:])):
            fits.append(order)
    return fits[0] if len(fits) == 1 else None


def org_date_orders(printed_dates_by_org: Dict[str, List[str]], min_votes: int = 2) -> Dict[str, str]:
    """Per org, the date order its sheets in this run agree on: at least ``min_votes`` sheets
    that can only be read one way, and none that can only be read the other way."""
    import collections

    out = {}
    for org, dates in printed_dates_by_org.items():
        votes = collections.Counter(v for v in (date_order_vote(d) for d in dates) if v)
        if len(votes) == 1 and sum(votes.values()) >= min_votes:
            out[org] = next(iter(votes))
    return out


# a folder's date order travels as "folder:DMY" in the one ``date_order`` value (``run_extract.order_of``)
FOLDER_ORDER = "folder:"


def folder_date_vote(printed: Optional[str]) -> Optional[str]:
    """``DMY`` or ``MDY`` when a numeric date (two- or four-digit year last) has exactly one real reading and it is
    that one: ``15/11/75`` is day first. ``23/11/15`` votes nothing (it may be year first, as UHN prints
    ``23/02/07``). Unlike ``date_order_vote`` a two-digit year counts: it is only used for the sheets of one
    folder, which come from one office (``folder_date_orders``), and only for dates that are day-or-month-first."""
    nums = re.findall(r"\d+", printed or "")
    if (not printed or re.search(r"[A-Za-z]{3}", printed) or len(nums) != 3 or len(nums[0]) > 2
            or len(nums[2]) not in (2, 4)):
        return None
    ok = list(date_readings(printed))
    return ok[0] if len(ok) == 1 and ok[0] in ("DMY", "MDY") else None


def folder_date_orders(printed_by_folder: Dict[object, List[str]], min_votes: int = 2) -> Dict[object, str]:
    """Per folder of one job, the date order its sheets agree on: at least ``min_votes`` dates that can only be
    read one way, none the other way. Used when the org has none: SO-20260397's 1977 originals print 15/11/75 on
    15 sheets, and 04/11/85 on one of them was blanked as ambiguous (learning/35)."""
    import collections

    out = {}
    for folder, dates in printed_by_folder.items():
        votes = collections.Counter(v for v in (folder_date_vote(d) for d in dates) if v)
        if len(votes) == 1 and sum(votes.values()) >= min_votes:
            out[folder] = next(iter(votes))
    return out


_MONTH_NAME = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3, "apr": 4, "april": 4,
    "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7, "aug": 8, "august": 8, "sep": 9,
    "sept": 9, "september": 9, "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12,
    "december": 12,
}
_MONTH_DATE = re.compile(
    r"(?i)(?<![\dA-Za-z])(\d{1,2})[.\-/\s]+([A-Za-z]{3,9})[.\-/\s]+(\d{2,4})(?![\dA-Za-z])"
    r"|(?<![\dA-Za-z])([A-Za-z]{3,9})[.\-/\s]+(\d{1,2})[,.\-/\s]+(\d{2,4})(?![\dA-Za-z])"
)


def iso_from_printed_date(printed: Optional[str], today: Optional[datetime.date] = None) -> Optional[str]:
    """Best single ISO date from a printed revision/issue string (numeric or month name)."""
    today = today or datetime.date.today()
    readings = date_readings(printed, today)
    if readings:
        distinct = set(readings.values())
        if len(distinct) == 1:
            return next(iter(distinct))
    m = _MONTH_DATE.search(printed or "")
    if not m:
        return None
    if m.group(1):
        d, mon, y = m.group(1), m.group(2), m.group(3)
    else:
        mon, d, y = m.group(4), m.group(5), m.group(6)
    month = _MONTH_NAME.get(mon.lower())
    year = _year_of(y, today)
    if not month or year is None:
        return None
    try:
        dt = datetime.date(year, month, int(d))
    except ValueError:
        return None
    if _OLDEST <= dt <= today:
        return dt.isoformat()
    return None


NEAR_LABEL_FRACTION = 0.12  # EDDE's field_corrections.NEAR_LABEL_FRACTION: a share of the page's diagonal


def _text_lines(words) -> list:
    """``[(text, cx, cy)]``: PyMuPDF words (x0, y0, x1, y1, word, block, line, n) joined into lines."""
    lines: Dict[tuple, list] = {}
    for w in words or []:
        lines.setdefault((w[5], w[6]), []).append(w)
    out = []
    for ws in lines.values():
        ws.sort(key=lambda w: w[7])
        x0, y0 = min(w[0] for w in ws), min(w[1] for w in ws)
        x1, y1 = max(w[2] for w in ws), max(w[3] for w in ws)
        out.append((" ".join(w[4] for w in ws), (x0 + x1) / 2, (y0 + y1) / 2))
    return out


def nearby_label_order(printed: Optional[str], words) -> Optional[str]:
    """The order (``DMY`` / ``MDY`` / ``YMD``) of the date-format label printed nearest to where the text
    layer prints ``printed``, within ``NEAR_LABEL_FRACTION`` of the page's diagonal; else None. EDDE's
    ``nearby_date_order`` on the PDF's own text: a label counts only for the date it is printed near,
    never the whole sheet (UHN-000019: "DY MM YR" over the revision dates, not the title block's date).
    The page is measured by the extent of its words (a little smaller than the page: a stricter reach)."""
    import math

    import field_corrections as fc

    target = " ".join(str(printed or "").split())
    if not target or not words:
        return None
    lines = _text_lines(words)
    width = max(w[2] for w in words)
    height = max(w[3] for w in words)
    reach = NEAR_LABEL_FRACTION * math.hypot(width, height)
    labels = [(order, x, y) for t, x, y in lines for order in [fc.date_order_label(t)] if order]
    best = None
    for t, x, y in lines:
        if target not in " ".join(t.split()):
            continue
        for order, lx, ly in labels:
            d = math.hypot(lx - x, ly - y)
            if d <= reach and (best is None or d < best[0]):
                best = (d, order, lx, ly)
    if not best:
        return None
    _, order, lx, ly = best
    # A template heading the sheet's own dates do not follow says nothing: UHN-000062 prints "DY MM YR" over
    # "22 10 05" and "23 05 31", and 23 05 31 cannot be day-month-year. Every date of the same shape near the
    # label must be readable in its order.
    shape = _shape_of(target)
    for t, x, y in lines:
        if math.hypot(lx - x, ly - y) > reach:
            continue
        for m in _SPACED_DATE.finditer(t):
            readings = date_readings(m.group(0))
            if _shape_of(m.group(0)) == shape and readings and order not in readings:
                return None
    return order


_SPACED_DATE = re.compile(r"(?<![\d/.\-])\d{1,4}([-/. ])\d{1,2}\1\d{2,4}(?![\d/.\-])")


def _shape_of(date_text: str) -> Optional[tuple]:
    """(separator, digits before the first separator, digits after the last) of a numeric date."""
    m = _SPACED_DATE.search(date_text or "")
    if not m:
        return None
    parts = re.split(r"[-/. ]", m.group(0))
    return m.group(1), len(parts[0]), len(parts[-1])


def unambiguous_dates(text: Optional[str], today: Optional[datetime.date] = None) -> set:
    """Every date printed on the sheet that can be read one way only: a numeric date with one real
    reading (``2021-10-01``, ``13/02/2024``) or one naming its month (``FEB 15, 2024``)."""
    today = today or datetime.date.today()
    out = set()
    for m in _NUMERIC_DATE.finditer(text or ""):
        readings = date_readings(m.group(0), today)
        if len(set(readings.values())) == 1:
            out.add(next(iter(readings.values())))
    for m in _MONTH_DATE.finditer(text or ""):
        iso = iso_from_printed_date(m.group(0), today)
        if iso:
            out.add(iso)
    return out


def _day_equals_month(readings: Dict[str, str]) -> bool:
    """``05/05/25``: day first and month first give the same date and the only other reading is year first.
    Echo has the year-last date on 12 of 12 such labelled dates, year first on none (learning/22). Not for
    ``24/10/18`` (year first or day first: UHN prints year first) nor a real three-way date (``12-02-19``)."""
    return (set(readings) == {"YMD", "DMY", "MDY"} and readings["DMY"] == readings["MDY"]
            and readings["YMD"] != readings["DMY"])


def resolve_date(iso: Optional[str], printed: Optional[str], hint: Optional[str], org_order: Optional[str] = None,
                 sheet_order: Optional[str] = None, label_order: Optional[str] = None,
                 same_dates: Optional[set] = None, sequence_order: Optional[str] = None):
    """``(iso, note)``: the ISO date the printed date supports, or None.

    A numeric date whose parts fit one real date only gives that date (the model's guess is not
    needed and cannot override it). Several dates (``06-07-2021``): the sheet's own printed
    format decides (the one the agent read, else a format label the text layer prints near the
    date, ``nearby_label_order``), else the order of the sheet's other unambiguous dates of the same
    shape (``sheet_date_order``), else one reading printed plainly elsewhere on the sheet
    (``same_dates``: the plot stamp ``2021-10-01`` beside ``01.10.2021``), else the org's convention
    from this run (``org_date_orders``), else, when day and month are the same number
    (``05/05/25``), the year-last date (``_day_equals_month``), else the date is left blank rather
    than guessed. A date naming a month, or a partial one, keeps the model's ISO only if its parts
    are printed."""
    folder_order = None
    if org_order and str(org_order).startswith(FOLDER_ORDER):
        folder_order, org_order = str(org_order)[len(FOLDER_ORDER):], None
    readings = date_readings(printed)
    if readings:
        order = hint_order(hint)
        distinct = set(readings.values())
        elsewhere = distinct & set(same_dates or ())
        if order in readings:
            chosen, why = readings[order], f"printed format {hint!r}"
        elif len(distinct) == 1:
            chosen, why = next(iter(distinct)), "the only real reading"
        elif label_order in readings:
            chosen, why = readings[label_order], f"format label printed near it reads {label_order}"
        elif sheet_order in readings:
            chosen, why = readings[sheet_order], f"sheet's own dates read {sheet_order}"
        elif sequence_order in readings:
            chosen, why = readings[sequence_order], f"the sheet's dates run in sequence only read {sequence_order}"
        elif len(elsewhere) == 1:
            chosen, why = next(iter(elsewhere)), "the same date is printed plainly elsewhere on the sheet"
        elif org_order in readings:
            chosen, why = readings[org_order], f"org convention {org_order} (unambiguous dates in this run)"
        elif folder_order and set(readings) <= {"DMY", "MDY"} and folder_order in readings:
            # only day-or-month-first: a folder's two-digit-year dates say nothing about a year-first reading
            chosen, why = readings[folder_order], f"the folder's own dates read {folder_order}"
        elif _day_equals_month(readings):
            chosen, why = readings["DMY"], "day and month are the same number: day first and month first agree"
        else:
            options = ", ".join(sorted(set(readings.values())))
            return None, f"ambiguous {printed!r}: could be {options}; the sheet states no format"
        return chosen, ("" if chosen == iso else f"{printed!r} -> {chosen} ({why})")
    if iso and iso_supported(iso, printed):
        return iso, ""
    # Month-name / single unambiguous printed date with no usable model ISO
    from_printed = iso_from_printed_date(printed)
    if from_printed:
        return from_printed, ("" if from_printed == iso else f"{printed!r} -> {from_printed} (printed)")
    # EDDE's month-name reading (Spanish / French too); a month and year with no day is the 1st (learning/29)
    from extract.month_names import month_name_iso
    named = month_name_iso(printed)
    if named:
        return named, ("" if named == iso else f"{printed!r} -> {named} (month name; no day printed is the 1st, as EDDE)")
    if iso:
        return None, f"{iso!r} not supported by printed {printed!r}"
    return None, ""


_BULLETIN_NO = re.compile(r"\bBULLETIN\s*(?:NO\b\.?|NUMBER\b|#)\s*(?=\d)", re.I)
_NEGATED = re.compile(r"\b(?:not|no)\b(?!\.?\s*\d)", re.I)  # "NO. 157" is a number, not a negation
# AS BUILT in every spelling EDDE's status rule reads as one (RECORD DRAWINGS is its synonym)
AS_BUILT_WORDS = re.compile(r"\bAS[\s\-‐-―]*BUILTS?\b|\bASBUILTS?\b|\bRECORD\s+DRAWINGS?\b", re.I)
_MONTHS = r"(?:JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)[A-Z]*\.?"
_DATE_ON_LINE = re.compile(rf"(?<!\d)\d{{1,4}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}(?!\d)|\b{_MONTHS}\s*\d{{1,2}},?\s*\d{{2,4}}\b"
                           rf"|\b\d{{1,2}}[-\s.]*{_MONTHS}[-\s.,]*\d{{2,4}}\b", re.I)
REVISION_ROW_MAX_WORDS = 12


def as_built_rows_only(text: Optional[str]) -> str:
    """The sheet's text with AS BUILT kept only on a revision row: a short line with a date on it
    (UHN-000049 ``7  2023-02-02  AS-BUILT``). In the notes AS BUILT says what the contractor must deliver,
    not what the sheet is: ``24. AS-BUILTS 24.1 AT THE COMPLETION ...`` read as a revision row turned
    CNT-09143's ISSUED FOR TENDER into As Built, ``CAD AS-BUILT DRAWINGS shall be completed`` filled
    CNT-09155's blank, ``INCORPORATED IN THE AS-BUILT DRAWINGS`` UHN-000109's PRICING (2026-11-28)."""
    out = []
    for line in str(text or "").splitlines():
        if AS_BUILT_WORDS.search(line) and not (_DATE_ON_LINE.search(line)
                                                and len(line.split()) <= REVISION_ROW_MAX_WORDS):
            line = AS_BUILT_WORDS.sub(" ", line)
        out.append(line)
    # words broken over two lines are notes too, never a one-line revision row (UHN-000098: "ONE HARD COPY
    # OF AS / BUILT DRAWINGS")
    return AS_BUILT_WORDS.sub(lambda m: " " if "\n" in m.group(0) else m.group(0), "\n".join(out))


# "NOT FOR CONSTRUCTION", "NOT TO BE USED FOR CONSTRUCTION", "NOT VALID FOR TENDER": what a stamp denies.
_NEGATED_PHRASE = re.compile(r"\bNOT\s+(?:(?:TO\s+BE\s+USED|VALID|ISSUED)\s+)?FOR\s+[A-Z][A-Z-]*(?:\s+(?:USE|PURPOSES))?\b",
                             re.I)


def without_negations(said: Optional[str]) -> str:
    """The wording left once each denied stage is cut out: "PRELIMINARY - NOT FOR CONSTRUCTION" ->
    "PRELIMINARY" (STM-0219 and the other Blue Imp layouts, learning/25), "NOT FOR CONSTRUCTION" -> ""."""
    return re.sub(r"^[\s\-/,;:.]+|[\s\-/,;:.]+$", "", _NEGATED_PHRASE.sub(" ", said or "")).strip()


def names_as_built(stamp: Optional[str]) -> bool:
    """A stamp that says AS BUILT and does not deny it (``NOT AN AS-BUILT``)."""
    return bool(stamp and AS_BUILT_WORDS.search(stamp) and not _NEGATED.search(stamp))


def bulletin_plain(text: Optional[str]) -> str:
    """``BULLETIN NO. 157`` / ``BULLETIN #157`` -> ``BULLETIN 157``, the form EDDE's status rule reads."""
    return _BULLETIN_NO.sub("BULLETIN ", text or "")


# "CONTROL ROOM UPDATED", "CRANE WALL SETTING OUT REVISED": a sentence that says what changed, not an issue status
_CHANGE_SENTENCE = re.compile(r"^(?:\S+\s+)+(?:UPDATED|REVISED|MODIFIED|AMENDED|CHANGED|ADDED|REMOVED|RELOCATED|"
                              r"CORRECTED|DELETED)$", re.I)


def is_change_description(row: Optional[str]) -> bool:
    """True when every sentence of a revision row only says what changed (``CONTROL ROOM UPDATED``,
    ``ARCHITECTURE UPDATED. TECHNICAL ROOM MODIFIED.``). ``REVISED`` alone, ``REVISED PER BULLETIN 3`` and issue
    phrases (``ISSUED FOR TENDER``) are not (learning/30)."""
    sentences = [s.strip() for s in re.split(r"[.;\n]+", str(row or "")) if s.strip()]
    return bool(sentences) and all(_CHANGE_SENTENCE.match(s) for s in sentences)


_HEADING_STATUSES = {"GENERAL", "NOTES", "GENERAL NOTES"}


def printed_status_line(fc, text: Optional[str], statuses) -> Optional[str]:
    """The one org status (used on enough drawings, EDDE's ``STATUS_MIN_DOCUMENTS``) that the text layer prints as
    a line of its own (``FINAL`` in Elekta's DRAWING STATUS box), or None when none or several are."""
    names = {fc._author_text(e.get("name")) for e in statuses or []
             if int(e.get("document_count") or 0) >= fc.STATUS_MIN_DOCUMENTS and str(e.get("name") or "").strip()}
    # a line "GENERAL" heads the general notes (toh's status General matched it on GEN-07352); read by the model
    # or named in the revision row it still counts
    names -= _HEADING_STATUSES
    found = {}
    for line in str(text or "").splitlines():
        key = fc._author_text(line)
        if key and key in names:
            found.setdefault(key, line.strip())
    return next(iter(found.values())) if len(found) == 1 else None


def map_revision_status(fc, row: Optional[str], stamp: Optional[str], text: str, usable_text: bool,
                        statuses) -> tuple:
    """``(status, rule)`` from the org's list through EDDE's ``correct_revision_status``.

    The revision row's wording is tried first, then a stamp (the stamp first when the row only says what
    changed, ``is_change_description``); a negated phrase ("NOT FOR
    CONSTRUCTION") never maps to the status it denies. On a sheet without a usable text layer
    (a scan, a partial layer) the stamp and the row the agent read stand in for the OCR text EDDE
    would have, so EDDE's AS BUILT and bulletin rules can see them.

    An AS BUILT stamp comes first: it is put on after construction, over a revision table whose last
    row is still an earlier stage (UHN-000096..107: a contractor's AS-BUILT box over ISSUED FOR
    CONSTRUCTION; UHN-000116: FURCON AS-BUILT over PRICING; EDDE's lifecycle, the later stage wins).
    In the sheet's own text AS BUILT counts only on a revision row (``as_built_rows_only``).

    Note: Echo mixes ``Bulletin N`` and ``General Revisions`` on the same org — do not collapse
    one into the other.
    """
    row, stamp = bulletin_plain(row), bulletin_plain(stamp)
    if names_as_built(stamp):
        new, rule = fc.correct_revision_status(None, stamp, "", statuses)
        if rule == "named_in_revision_field" and AS_BUILT_WORDS.search(str(new)):
            return text_or_none(new), "as_built_stamp"
    own = as_built_rows_only(text)
    sheet = bulletin_plain(own) if usable_text else bulletin_plain("\n".join(p for p in (own, stamp, row) if p))
    tried = list(dict.fromkeys(p for p in (row, stamp) if p.strip())) or [""]
    # a row that only says what changed gives way to the status the sheet prints (Elekta: "CONTROL ROOM UPDATED"
    # under a DRAWING STATUS box that says FINAL, GEN-07332..07371, learning/30); when the model did not read
    # that box, the one org status the text layer prints on a line of its own (GEN-07349, third run)
    if is_change_description(row):
        if not stamp.strip() and usable_text:
            stamp = printed_status_line(fc, text, statuses) or ""
        if stamp.strip():
            tried = list(dict.fromkeys(p for p in (stamp, row) if p.strip()))
    if AS_BUILT_WORDS.search(own):
        # what as_built_rows_only kept is a dated AS-BUILT revision row: the sheet's own table says it
        # (UHN-000049, the red row "7 2023-02-02 AS-BUILT" over the row the agent read, 6 ISSUED FOR
        # CONSTRUCTION; EDDE's own AS BUILT revision-row rule wants a digit after the words)
        new, rule = fc.correct_revision_status(None, "AS BUILT", "", statuses)
        if rule == "named_in_revision_field":
            return text_or_none(new), "as_built_revision_row"
    for said in tried:
        # a stamp that also denies a stage ("PRELIMINARY - NOT FOR CONSTRUCTION") is read for what it says
        said = without_negations(said) or said
        new, rule = fc.correct_revision_status(None, said, sheet, statuses)
        if rule == "named_in_revision_field" and _NEGATED.search(said):
            continue
        if rule:
            return text_or_none(new), rule
    return None, ""


# words of a firm's name that say what it is, not who: dropped before two spellings are compared (with EDDE's
# _GENERIC_AUTHOR_WORDS: ARCHITECTS, ENGINEERS, LTD, AND ...)
_FIRM_ABBREVIATIONS = frozenset({"ARCH", "ARCHS", "ARCHT", "ARCHTS", "ENG", "ENGS", "ENGR", "ENGRS", "CONST", "CO",
                                 "CORP", "ASSOC", "ASSOCS", "INTL", "LTEE", "CONS", "IN", "ASSOCIATION"})
_FIRM_KEYS: Dict[int, Dict[str, str]] = {}


def firm_words(name) -> List[str]:
    """The words of a firm's own name, profession and company words aside."""
    import field_corrections as fc

    return [w for w in fc.author_core(name).split() if w not in fc._GENERIC_AUTHOR_WORDS and w not in _FIRM_ABBREVIATIONS]


def firm_letters(name) -> str:
    """The letters of a firm's own name: ``Bregman & Hamann arch.`` and ``BREGMAN AND HAMANN ARCHITECTS`` are both
    ``BREGMANHAMANN``."""
    return "".join(firm_words(name))


def one_edit_apart(a: str, b: str) -> bool:
    """Equal, or one letter missing, extra or wrong, or two neighbours swapped (``BERGMAN`` / ``BREGMAN``)."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                  and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = 0
    while i < len(short) and short[i] == long_[i]:
        i += 1
    return short[i:] == long_[i + 1:]


def org_author_one_typo_off(name, index) -> Optional[str]:
    """The org's spelling of the one org author whose firm name is ``name``'s but for one typo, profession and company
    words aside, or None. A scan's logo is read from the image, and a name read from a logo takes the org's spelling
    (user rule, 2026-12-02); EDDE's snap needs the whole name one character off, so on SO-20260397's APV sheets
    ``Bregmann & Hamann``, ``Bergman & Hamann`` and ``Bregman & Hamann arch.`` stayed as read on 8 sheets while 23
    read ``Bregman + Hamann Architects`` and took toh's ``Bregman and Hamann Architects`` (2026-12-08, learning/35).
    Eight letters or more, and one firm only: the org's spellings of it (HONEYWELL, HONEYWELL DESIGN) give its most-used
    spelling; two different firms a typo away give none."""
    import field_corrections as fc

    core = firm_letters(name)
    # two words of its own at least: a lone "Bradford" (SO-20260391 GEN-07246) may be any org firm with that word,
    # which is why EDDE's containment leaves it alone; "MJMA + Stantec" and "Bregmann & Hamann" are two
    if len(core) < 5 or not index or len(firm_words(name)) < 2:
        return None
    keys = _FIRM_KEYS.get(id(index))
    if keys is None:
        keys = {k: firm_letters(k) for k in index if not fc._is_generic_author(k)}
        _FIRM_KEYS.clear()
        _FIRM_KEYS[id(index)] = keys
    # the same letters from five on (G. GRANEK & ASSOC = G. Granek and Associates); a typo only from eight on
    hits = [k for k, letters in keys.items()
            if letters == core or (len(core) >= 8 and len(letters) >= 8 and one_edit_apart(core, letters))]
    # spellings of one firm in the org's list (toh: "J Chisvin and Associates", "J. Chisvin and Association Electrical
    # Engineers") are one hit: the most-used one; two different firms are no hit
    if not hits or len({keys[k] for k in hits}) != 1:
        return None
    return index[max(hits, key=lambda k: index[k].count)].name


_UNSURE_MARKS = re.compile(r"\.\.\.|…|\?|\[|\]")


def same_firm(a, b) -> bool:
    """Two spellings of one firm: their own words (``firm_letters``) equal or a typo apart, or one's words all in the
    other's (``Stantec Architecture Ltd.`` / ``Stantec``)."""
    la, lb = firm_letters(a), firm_letters(b)
    if not la or not lb:
        return False
    if one_edit_apart(la, lb):
        return True
    wa, wb = set(firm_words(a)), set(firm_words(b))
    return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)


def genuine_printed_author(name, values: dict, org_db: str = "") -> bool:
    """A name the model read as an author that is a firm's name as printed: not initials, not the org itself, not the
    sheet's owner / client / site / project, no unsure marks (``Brisbin + H... Architects``, ``HHA Argu[s]``: a part of
    the name could not be read), and a word of its own besides ARCHITECTS / LTD ..."""
    import field_corrections as fc

    s = str(name or "").strip()
    words = firm_words(s)
    if not s or fc.is_initials(s) or _UNSURE_MARKS.search(s) or not words:
        return False
    if any(c.isalpha() and not unicodedata.name(c, "").startswith("LATIN") for c in s):
        return False  # G. GRANек: Cyrillic letters in a read name
    # a word of four letters, or a capitals acronym of 2-5 letters (DCM Inc., MTE: labelled sheets Echo files that way);
    # drafter initials (C.McF, B.H.) are neither
    acronym = any(re.fullmatch(r"[A-Z]{2,5}", t) for t in re.split(r"[^A-Za-z]+", s))
    if max(len(w) for w in words) < 4 and not acronym:
        return False
    if fc.is_own_org_name(s, org_db) or is_org_own_name(s, org_db):
        return False
    # a place, not a firm: Howell Mill Road, Atlanta, GA (labelled Mercedes-Benz sheets), or a part of the address read
    if _STREET_END.search(s) or _STATE_END.search(s):
        return False
    address = firm_letters(values.get("building_address")) if not is_blank_value(values.get("building_address")) else ""
    if address and len(firm_letters(s)) >= 6 and firm_letters(s) in address:
        return False
    owners = [values.get(k) for k in ("client", "site", "project_name")]
    return not any(o and not is_blank_value(o) and firm_letters(o) == firm_letters(s) for o in owners)


_STREET_END = re.compile(r"\b(?:ROAD|RD|STREET|AVENUE|AVE|BOULEVARD|BLVD|DRIVE|LANE|HIGHWAY|HWY|PARKWAY|PKWY|CRESCENT|"
                         r"SQUARE)\.?$", re.I)
# "City, ST" with a US state / Canadian province code (PA and PC are also company types: not in the list)
_STATE_END = re.compile(r",\s*(?:AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|"
                        r"NM|NY|NC|ND|OH|OK|OR|RI|SC|SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC|ON|QC|BC|AB|MB|SK|NS|NB|NL|PE|"
                        r"NT|YT|NU)\.?$")


def likely_same_firm(a, b) -> bool:
    """``same_firm``, or a misread of it beside it: two of the shorter name's own words (3+ letters) and two thirds of
    them shared (Hammond / Hellmuth, Obata + Kassabaum), or eight letters or more two letters apart (EXDworks /
    Ecoworks Studio LLC). Used only to keep a misread from being listed beside the firm it misreads."""
    if same_firm(a, b):
        return True
    wa = {w for w in firm_words(a) if len(w) >= 3}
    wb = {w for w in firm_words(b) if len(w) >= 3}
    short = min(len(wa), len(wb))
    if short >= 2 and len(wa & wb) >= 2 and len(wa & wb) * 3 >= short * 2:
        return True
    la, lb = firm_letters(a), firm_letters(b)
    if min(len(la), len(lb)) >= 8 and len(la) == len(lb):
        return sum(x != y for x, y in zip(la, lb)) <= 2
    return False


def printed_and_org_authors(read: List[str], org_names: List[str], values: dict, ctx, each: Optional[dict] = None):
    """``(authors, unverified)``: each read name in its order, as the org spells it when it is one of the org's
    authors (``org_names``, EDDE's match), else as read when ``genuine_printed_author`` and no firm already listed;
    then the org authors of ``org_names`` no read name gave (printed in the text layer on their own line).

    ``unverified``: the names kept as read that the text layer does not print (``each``: evidence per name), on a
    sheet where an org author was found. On a scan the model also writes out a logo it cannot read (B+H as
    "Breuer + Hansen Architect", "Begley Hannan Architects" on SO-20260397): such a name stays only when another sheet
    of the job shows the same firm (``jobwide.author_support``). With no org author on the sheet the names stay as
    read, as before."""
    import field_corrections as fc

    each = each or {}
    out: List[str] = []
    unverified: List[str] = []
    for n in read:
        mine = [m for m in fc.match_authors([n], "", values.get("site") or "", ctx.authors, ctx.site_names,
                                            org_db=ctx.org_db) if m in org_names]
        if mine:
            out += [m for m in mine if m not in out]
        elif genuine_printed_author(n, values, ctx.org_db) and not any(likely_same_firm(n, o) for o in out + org_names):
            out.append(n)
            if org_names and each.get(n) != "printed":
                unverified.append(n)
    return out + [m for m in org_names if m not in out], unverified


# A revision mark that is one letter I / l / O alone is the digit: revision letters skip I and O (ASME Y14.35), and
# Echo stores "I" 107 times against "1" 51,400 times, with no roman series (II, III); its "I"s sit among digit marks
# (toh CP 526: 7, 8, 9, I). SO-20260397 GEN-07382 prints its mark in the italic face whose 1 looks like I, the same
# glyph that ends its drawing number 788705-1 (2026-12-08, learning/35; 0 of the 725 labelled rows change).
LONE_LOOKALIKE_MARK = {"I": "1", "l": "1", "O": "0", "o": "0"}


def phrase_copied_from_revision_name(number, name) -> bool:
    """A revision mark that is the revision row's description again: words, no digit, the same as the Revision Name
    (SO-20260397 GEN-07599 "ISSUED FOR CONSTRUCTION" in both cells). Echo stores such a phrase as a revision number
    about 20 times in 397,606 (``Issued For Construction`` 9, ``As Built`` 6); a single mark letter is never one."""
    if is_blank_value(number) or is_blank_value(name):
        return False
    n = str(number).strip()
    if re.search(r"\d", n) or len(re.findall(r"[A-Za-z]{2,}", n)) < 2:
        return False
    key = lambda s: re.sub(r"[^A-Z0-9]", "", str(s).upper())  # noqa: E731
    return key(n) == key(name)


def _show(v) -> str:
    return "None" if v is None or v == [] else repr(v if not isinstance(v, list) else "; ".join(v))


# Scan OCR often swaps these pairs in document / project numbers (CNT-00140: 707 vs 907).
_CONFUSABLE_PAIRS = frozenset({
    ("7", "9"), ("9", "7"), ("0", "O"), ("O", "0"), ("1", "I"), ("I", "1"),
    ("1", "L"), ("L", "1"), ("5", "S"), ("S", "5"), ("8", "B"), ("B", "8"),
})


def matches_org_site(value, site_names) -> bool:
    """True when ``value`` is (or clearly names) one of the org's site list entries."""
    if not value or not site_names:
        return False
    from vision_engine.edde_building import _norm, canonical_site

    current = str(value).strip()
    sites = [s for s in site_names if str(s).strip()]
    if current in sites:
        return True
    canon = canonical_site(current, sites)
    if canon in sites:
        return True
    padded = f" {_norm(current)} "
    return any(_norm(s) and f" {_norm(s)} " in padded for s in sites)


# Words every school / hospital name of a kind shares: they do not tell one site from another.
_GENERIC_SITE_WORDS = {"CATHOLIC", "SCHOOL", "SCHOOLS", "PUBLIC", "SEPARATE", "ELEMENTARY", "SECONDARY", "HIGH",
                       "ECOLE", "HOSPITAL", "THE"}
_SAINT = {"ST": "SAINT", "STE": "SAINTE"}


def _site_words(text) -> List[str]:
    words = re.findall(r"[A-Z0-9]+", str(text or "").upper().replace("'", "").replace("’", ""))
    return [_SAINT.get(w, w) for w in words]


def site_by_words(value, site_names) -> Optional[str]:
    """The one org site whose own words (its name without the generic ones: Catholic, School...; ST = SAINT)
    are printed, in order, in ``value``; None when no site or several match, or a site has fewer than two
    such words. "HOLY SAVIOUR SCHOOL/ECOLE CATHOLIQUE VAL-DES-BOIS" names Holy Saviour Catholic School,
    "ST. MARTIN SCHOOL" Saint Martin Catholic School (learning/24); "OUR LADY" names no one school."""
    have = [w for w in _site_words(value) if w not in _GENERIC_SITE_WORDS]
    if not have:
        return None
    hits = []
    for site in site_names or []:
        own = [w for w in _site_words(site) if w not in _GENERIC_SITE_WORDS]
        if len(own) < 2:
            continue
        if any(have[i:i + len(own)] == own for i in range(len(have) - len(own) + 1)):
            hits.append(site)
    return hits[0] if len(hits) == 1 else None


def site_from_org(values: dict, text: str, ctx, name_rules: bool = True, project_rules: bool = True):
    """``(site, rule)`` from the org's lists; rule "" = the model's value stands.

    EDDE's chain (``fc.correct_site``), with two rules on the project name the model read from the
    title block put in front of EDDE's last one. EDDE's project rule looks for org project names
    anywhere in the sheet's text, so it also matches ordinary words: org projects "Floor Plate" (TGH)
    and "Nurses Station" (PMCC) wrote the wrong site on UHN-000026 / 52 / 54, whose title block says
    "TWH UHN Fluoroscopy" (2026-11-19, learning/17). Order:

    1. EDDE's name rules: one-site org, a site named in the value or printed by name on the sheet,
       a site's initials in the value;
    2. ``initials_in_project``: the initials of exactly one site as a word of that name (TWH);
    3. ``project_in_answer``: an org project with one site named in that name (EDDE's thresholds);
    4. EDDE's ``project_named_in_ocr`` on the whole text, as before.

    Steps 2-4 run, as in EDDE, only when the value is not an org site already.
    """
    import field_corrections as fc

    value = values.get("site")
    if name_rules:
        new, rule = fc.correct_site(value, text, ctx.site_names, projects=None, name_rules=True)
        if rule:
            return new, rule
    sites = [s for s in ctx.site_names or [] if str(s).strip()]
    current = "" if is_blank_value(value) else str(value).strip()
    if name_rules and current and current not in sites:
        named = site_by_words(current, sites)
        if named:
            return named, "site_words_in_value"
    if not project_rules or current in sites:
        return value, ""
    # a training / test site is never inferred from a project: toh's "THE OTTAWA HOSPITAL" (7 drawings, all in
    # User Admin Training Site) matched inside every printed "THE OTTAWA HOSPITAL CANCER CENTRE" (learning/30).
    # A project named after the org can still point to a real site: coca_cola's "COCA-COLA", 313 of 366 at
    # Ruben Dario, where Echo files Coca-Cola Mexico (JAN7071).
    projects = ctx.projects
    sites = [s for s in sites if not _NOT_A_REAL_SITE.search(str(s))]
    project = " ".join(str(values.get(k) or "") for k in ("project_name", "project_number")).strip()
    if project:
        # the school the project name itself names comes before a project-list match: OLF-0119's
        # "Our Lady Of Fatima Junior Playground Replacement" matched Holy Saviour's "Junior Playground
        # Replacement" (learning/24)
        named = site_by_words(values.get("project_name"), sites)
        if named and named != current:
            return named, "site_words_in_project"
        words = set(re.findall(r"\b[A-Z]{3,5}\b", project))
        by_initials = [s for s in sites if len(fc._initials(s)) >= 3 and fc._initials(s) in words]
        if len(by_initials) == 1 and by_initials[0] != current:
            return by_initials[0], "initials_in_project"
        site = fc.site_from_project(project, sites, projects)
        if site and site != current:
            # the place the model read as the site, when it names another site, comes before the work's name:
            # GEN-07432 prints "OTTAWA GENERAL HOSPITAL" over "EMERGENCY POWER SYSTEM UPGRADING", an org project
            # at Civic Campus (SO-20260397, 2026-12-08, learning/35; 0 of the 725 labelled rows have both rules
            # naming different sites)
            printed = fc.site_from_project(current, sites, projects) if current else None
            if printed and printed != site:
                return printed, "project_in_site_line"
            return site, "project_in_answer"
    # the site / client line the model read, by the same project-list rule: on a scan (no text for step 4) an
    # "Ottawa General Hospital" read as the site rather than the project went blank while the same name read as the
    # project gave General Campus (SO-20260397: 46 rows blank, 110 General Campus; learning/35)
    lines = " ".join(str(values.get(k) or "") for k in ("site", "client")
                     if not is_blank_value(values.get(k))).strip()
    if lines:
        site = fc.site_from_project(lines, sites, projects)
        if site and site != current:
            return site, "project_in_site_line"
    site = fc.site_from_project(text, sites, projects)
    return (site, "project_named_in_ocr") if site and site != current else (value, "")


def document_number_from_ocr(cleaned: "Cleaned", ocr_text: Optional[str]) -> None:
    """A scan's Document # against the Buildings pass's Read OCR text, by EDDE's own check
    (``document_number_check.check_document_number``): repaired only where the text prints the value in one
    look-alike form (a letter read for a printed digit: "PI01" -> "P101", CN Tower Downsview, learning/25) or
    without a stray short token. A value the OCR text lacks stays: OCR misses things too."""
    import document_number_check as dnc

    value = cleaned.values.get("document_number")
    if is_blank_value(value) or not str(ocr_text or "").strip():
        return
    result = dnc.check_document_number(value, ocr_text)
    new = str(result.value or "")
    # OCR is not exact like a text layer: a leading letter is the number's prefix, kept (HS-0071 prints
    # "I14591", Read OCR reads "114591"; the look-alike repair would make the OCR's error the value)
    if len(new) == len(str(value)) and new[:1].upper() != str(value)[:1].upper():
        return
    if result.status == dnc.REPAIRED and result.value != value:
        cleaned.notes.append(f"Document #: {value!r} -> {result.value!r} (printed so in the OCR text)")
        cleaned.values["document_number"] = result.value


def summary_from_ocr(cleaned: "Cleaned", answer: Optional[dict], ocr_text: Optional[str]) -> None:
    """A scan's summary checked again, against the Buildings pass's Read OCR text, once that text is there (no new
    call). Before, a scan's summary was checked against the agent's own fields only: 267 of SO-20260397's 287
    were never checked, and true details were cut where the fields lacked a word (GEN-07421 left empty for
    "HOSPITAL"). With the OCR text 269 of 276 are checked; a term the OCR text lacks goes, as on a text layer."""
    from extract.summary_check import check_summary

    if not str(ocr_text or "").strip() or not answer or not text_or_none(answer.get("summary")):
        return
    a = dict(answer)
    a["key_details"] = cleaned.values.get("key_details") or a.get("key_details")
    res = check_summary(text_or_none(answer.get("summary")), "", a, False, ocr_text=ocr_text, fields=cleaned.values)
    cleaned.summary_check = res
    cleaned.values["summary"], cut = echo_rules.tidy_value("summary", res["kept"])  # as clean_answer's step 6
    if cut:
        cleaned.notes.append(f"summary: clipped to {echo_rules.LIMITS['summary']} characters (Echo's limit)")
    cleaned.blanked[:] = [b for b in cleaned.blanked if not b.startswith("summary:")]
    cleaned.notes[:] = [n for n in cleaned.notes if not n.startswith("summary: written from the fields")]
    if res.get("status") == "from_fields":
        cleaned.notes.append(f"summary: written from the fields (too little printed: {res['unsupported']})")
    elif res["kept"] != text_or_none(answer.get("summary")) and res.get("unsupported"):
        cleaned.blanked.append(f"summary: not supported {res['unsupported']}")


AUTHOR_LINE_SHARE = 0.5  # the name's words are at least this share of the line's


def named_on_its_own_line(name: str, text: Optional[str], index) -> bool:
    """Is the org author ``name`` printed on a line that is mostly that name (``ABLE Energy Management &
    Design``, ``Khafra Engineering Consultants, Inc.``), not inside a sentence of the notes?"""
    import field_corrections as fc

    keys = [k for k, a in (index or {}).items() if getattr(a, "name", None) == name]
    for line in str(text or "").splitlines():
        words = fc._author_text(line).split()
        padded = f" {' '.join(words)} "
        for key in keys:
            if f" {key} " in padded and len(key.split()) / max(len(words), 1) >= AUTHOR_LINE_SHARE:
                return True
    return False


def is_blank_value(v) -> bool:
    return v is None or (isinstance(v, str) and not v.strip())


def fix_confusable_id(value: Optional[str], anchor: Optional[str]) -> Optional[str]:
    """One confusable-digit flip in ``value`` so its alnum prefix matches ``anchor``.

    Used on scans when Document # is image-only and the project number is clearer.
    Returns the corrected string, or None when there is not exactly one safe flip.
    """
    if not value or not anchor:
        return None
    v_chars = re.findall(r"[0-9A-Za-z]", value)
    a_chars = re.findall(r"[0-9A-Za-z]", anchor)
    if len(a_chars) < 2 or len(v_chars) < len(a_chars):
        return None
    flips = []
    for i, (vc, ac) in enumerate(zip(v_chars, a_chars)):
        vu, au = vc.upper(), ac.upper()
        if vu == au:
            continue
        if (vu, au) in _CONFUSABLE_PAIRS:
            flips.append((i, ac))
        else:
            return None
    if len(flips) != 1:
        return None
    idx, new_ch = flips[0]
    out, n = [], 0
    for ch in value:
        if re.match(r"[0-9A-Za-z]", ch):
            out.append(new_ch if n == idx else ch)
            n += 1
        else:
            out.append(ch)
    fixed = "".join(out)
    return fixed if fixed != value else None


def same_mark(a, b) -> bool:
    """One revision mark, ignoring case, a float's ``.0`` and leading zeros (EDDE's ``_same_mark``)."""
    def key(v):
        t = str(v).strip().upper()
        if re.fullmatch(r"\d+\.0+", t):
            t = t.split(".")[0]
        return (t.lstrip("0") or "0") if t.isdigit() else t
    return key(a) == key(b)


# A revision mark is a number or one letter (Echo: 197,345 marks are; the rest are mostly words such as
# Stamped / N/A). EDDE's row rule takes any 1-3 character token before the date, so the BY column's
# initials (Elekta's "C  CM  03/10/23", GEN-07332..07371) became the mark (learning/30).
_REVISION_MARK = re.compile(r"\d{1,3}|[A-Za-z]")


def _pdf_row_mark(words, hit, dates) -> Optional[str]:
    """EDDE's ``field_corrections._row_mark`` (text layer), with the mark a number or one letter: the nearest
    such token before the row's description and date."""
    import field_corrections as fc

    x0, y0 = min(w[0] for w in hit), min(w[1] for w in hit)
    x1, y1 = max(w[2] for w in hit), max(w[3] for w in hit)
    order = fc._reading_order(words, hit)
    if order is None:
        return None
    if x1 - x0 >= y1 - y0:
        centre, half = (y0 + y1) / 2, (y1 - y0) * fc._ROW_BAND
        row = [w for w in words if abs((w[1] + w[3]) / 2 - centre) <= half]
    else:
        centre, half = (x0 + x1) / 2, (x1 - x0) * fc._ROW_BAND
        row = [w for w in words if abs((w[0] + w[2]) / 2 - centre) <= half]
    on_date = [w for w in row if fc._date_readings(w[4]) & dates]
    if not on_date:
        return None
    span = [*hit, *on_date]
    start = min(order(w)[0] for w in span)
    length = max(order(w)[1] for w in span) - start
    before = [w for w in row
              if w not in span and order(w)[1] <= start and start - order(w)[1] <= length
              and _REVISION_MARK.fullmatch(str(w[4])) and not fc._date_readings(w[4])]
    return str(max(before, key=lambda w: order(w)[1])[4]) if before else None


def latest_revision_row(text: Optional[str], printed: Optional[str], iso: Optional[str]):
    """``(mark, printed date, ISO, description)`` of the latest row of the revision table the read date belongs to,
    when that is a later row, else None. A row is a text-layer line holding only a date of the read date's shape,
    read in the order the read date was, with a mark (a number or one letter) within the three lines above it and
    its description on the next line (Elekta: ``C / CM / 03/10/23 / CONTROL ROOM UPDATED``), or the three on one
    line (UHN-000049's ``7  2023-02-02  AS-BUILT``). At least two rows, one of them the read one, marks running the
    way the dates do; dates with no mark over them (a plot stamp, notes) are no rows (learning/30)."""
    m = _NUMERIC_DATE.fullmatch(str(printed or "").strip())
    if not m or not iso:
        return None
    order = next((o for o, v in date_readings(printed).items() if v == iso), None)
    if not order:
        return None
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    rows = []
    for line in lines:
        # a row added later on one line: UHN-000049's red "7  2023-02-02  AS-BUILT" under rows 1-6 cell by cell
        one = re.fullmatch(r"(\d{1,3}|[A-Za-z])\s+(\S+)\s+(.*[A-Za-z]{3}.*)", line)
        dm = _NUMERIC_DATE.fullmatch(one.group(2)) if one else None
        if dm and _date_shape(dm) == _date_shape(m):
            when = date_readings(one.group(2)).get(order)
            if when:
                rows.append((when, one.group(1), one.group(2), one.group(3).strip()))
    for i, line in enumerate(lines):
        dm = _NUMERIC_DATE.fullmatch(line)
        if not dm or _date_shape(dm) != _date_shape(m) or i + 1 >= len(lines):
            continue
        when = date_readings(line).get(order)
        mark = next((lines[j] for j in range(i - 1, max(-1, i - 4), -1) if _REVISION_MARK.fullmatch(lines[j])), None)
        name = lines[i + 1]
        if when and mark and re.search(r"[A-Za-z]{3}", name) and not _NUMERIC_DATE.search(name):
            rows.append((when, mark, line, name))
    if len(rows) < 2 or iso not in {r[0] for r in rows}:
        return None
    # the marks must run the way the dates do (A, B, C or 1, 2, 3): CN Tower's rev 1 06.08.2021 / rev 2 01.10.2021
    # read month first put rev 1 last, and 7 stored CNT sheets went from rev 2 to rev 1 without this check
    def rank(m):
        return (0, int(m)) if m.isdigit() else (1, m.upper()) if len(m) == 1 else None
    ranks = [rank(r[1]) for r in sorted(rows)]
    if None in ranks or len({k[0] for k in ranks}) > 1 or any(a > b for a, b in zip(ranks, ranks[1:])):
        return None
    when, mark, line, name = max(rows)
    return (mark, line, when, name) if when > iso else None


def revision_from_table(values: dict, table: Optional["rt.Table"]) -> Optional[tuple]:
    """``(rule, changes)`` when the text layer's revision table (``revision_table.read``) shows the agent's revision
    to be missing or another row's, else None. Only a fully numbered table, or one whose only unnumbered row is newer
    than every numbered one (an as-built line added on top), is trusted (learning/34):

    - ``table_newest_row``: nothing read (no mark, no date): the newest row, its mark blank when it has none
      (SO-20260391: the agent never opened the Matter sheets' table, 13 sheets);
    - ``table_newest_row_date``: the newest row's mark read without its date (UHN-000029);
    - ``mark_of_another_row``: the unnumbered newest row read with the mark of a row below it (VH-32664 ``2``);
    - ``newer_unnumbered_row``: an older numbered row read (its mark and date) under a newer unnumbered line
      (VH-32667..71 read ``3. 2024.10.15 ISSUED FOR CONSTRUCTION`` under ``2025.04.10 AS-BUILT BY: ...``).

    Measured by re-cleaning stored answers: on 725 labelled sheets (15 orgs) one change, UHN-000029's date, right by
    Echo; none on SO-20260400 (183, hpha); on SO-20260391 19 sheets, every one to the reviewer's values (a looser
    reading of the same tables was worse than the agent on Echo's labels and made 13 wrong hpha changes)."""
    if table is None:
        return None
    full, added = rt.fully_numbered(table), rt.added_on_top(table)
    if not (full or added):
        return None
    newest = table.newest
    num = text_or_none(values.get("revision_number"))
    iso = values.get("revision_date_iso")

    def whole(row, rule, mark):
        return rule, {"revision_number": mark, "revision_date_printed": row.date_text,
                      "revision_date_iso": row.date.isoformat(), "revision_name": row.name}

    if not num and not iso:
        return whole(newest, "table_newest_row", newest.mark)
    if full and not iso and same_mark(num, newest.mark):
        changes = {"revision_date_printed": newest.date_text, "revision_date_iso": newest.date.isoformat()}
        if not values.get("revision_name"):
            changes["revision_name"] = newest.name
        return "table_newest_row_date", changes
    if not added or not num:
        return None
    if iso == newest.date.isoformat() and any(same_mark(num, r.mark) for r in table.numbered):
        return "mark_of_another_row", {"revision_number": None}
    if any(iso == r.date.isoformat() and same_mark(num, r.mark) for r in table.numbered):
        return whole(newest, "newer_unnumbered_row", None)
    return None


_TIME_OF_DAY = re.compile(r"(?<![0-9])\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AP]\.?M\.?)?(?![0-9])", re.I)


def printed_only_with_time(printed: Optional[str], text: Optional[str]) -> bool:
    """Every text-layer line printing this date also prints a time of day: a plot / print stamp
    (``2024-10-08 2:51:15 PM``, SO-20260391 VH-32654; UHN-000086), never the sheet's issue date (learning/31)."""
    p = str(printed or "").strip()
    if not p:
        return False
    if _TIME_OF_DAY.search(p):
        return True  # read with its time: a stamp by itself
    lines = [line for line in unglue_dates(text).splitlines() if p in line]
    return bool(lines) and all(_TIME_OF_DAY.search(line.replace(p, " ")) for line in lines)


def part_of_project_title(value, project_name) -> bool:
    """The Document # is a whole word of the printed project title: the room or job code in
    ``LHSC VH LRCP ETHOS A1-938 INTERIOR RENOVATION`` (SO-20260391 VH-32641, EQM-00233, EQM-00236), not a sheet
    number. Never seen on the 725 stored labelled sheets (learning/34)."""
    v, p = str(value or "").strip(), str(project_name or "")
    return bool(v) and bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(v)}(?![A-Za-z0-9])", p, re.I))


def revision_mark_from_pdf_row(revision_field, dates, words) -> Optional[str]:
    """EDDE's ``revision_number_from_pdf_row`` on the text layer, with ``_pdf_row_mark``: the mark of the one
    revision row printing a Revision Field line and the revision date."""
    import field_corrections as fc

    if not dates or not words or fc.is_blank(revision_field):
        return None
    upper = [str(w[4]).upper() for w in words]
    marks = set()
    for line in str(revision_field).splitlines():
        tokens = line.upper().split()
        if not tokens or not any(sum(ch.isalpha() for ch in t) >= 3 for t in tokens):
            continue
        for i in range(len(words) - len(tokens) + 1):
            if upper[i:i + len(tokens)] == tokens:
                mark = _pdf_row_mark(words, words[i:i + len(tokens)], dates)
                if mark:
                    marks.add(mark)
    return marks.pop() if len(marks) == 1 else None


_SHEET_CODE = re.compile(r"(?=[A-Za-z0-9.]*[A-Za-z])(?=[A-Za-z0-9.]*\d)[A-Za-z0-9][A-Za-z0-9.]{0,7}")


def sheet_code_printed_alone(value, text: Optional[str]) -> Optional[str]:
    """The last part of a document number the text layer does not print whole, when that part is a sheet code
    (letters and digits) printed on a line of its own. Elekta's ``003750-ELK-XX-XX-DR-E.10`` is printed as
    ``003750`` and ``-ELK-XX-XX-DR-E.10``; ``E.10`` stands alone beside the title, and Echo files toh's Elekta
    sheets by that code (C1, A1, E2a; GEN-07363, learning/30)."""
    value = str(value or "").strip()
    parts = [p for p in re.split(r"[-_\s/]+", value) if p]
    if len(parts) < 2:
        return None
    code = parts[-1]
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    upper = {line.upper() for line in lines}
    whole = printed_in_pieces(value, upper)
    # a digits-only code (the coversheet's 00.00, GEN-07332) only when the full number is printed: a lone number
    # line is often a dimension
    if code.upper() in upper and (_SHEET_CODE.fullmatch(code) or (whole and re.fullmatch(r"[0-9.]{2,8}", code))):
        return code
    if not whole or not _SHEET_CODE.fullmatch(code):
        return None
    # the number field and the code beside the title disagree (GEN-07345: -ELK-XX-XX-DR-A.10, copied from
    # GEN-07344, beside "A.11" and its title, which the coversheet register lists as A.11): the one code of the
    # same form printed on its own wins
    shape = re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "A", code))
    same = {line for line in lines if re.sub(r"\d", "9", re.sub(r"[A-Za-z]", "A", line)) == shape}
    return same.pop() if len(same) == 1 else None


def printed_in_pieces(value: str, lines) -> bool:
    """``value`` printed as two whole lines of the text layer, its head and the rest from a separator on
    (``003750`` and ``-ELK-XX-XX-DR-E.10``): a document number the title block splits into two fields."""
    up = str(value or "").upper()
    for i, ch in enumerate(up):
        if ch in "-_/ " and i >= 3 and up[:i] in lines and up[i:] in lines:
            return True
    return False


def is_org_own_name(name, org_db) -> bool:
    """EDDE's ``is_own_org_name``, plus the initials of every word, THE included: toh is "The Ottawa Hospital",
    which EDDE's check (initials without THE: OH) never recognised (learning/30)."""
    import field_corrections as fc

    if fc.is_own_org_name(name, org_db):
        return True
    code = re.sub(r"[^A-Z0-9]", "", str(org_db or "").upper())
    words = fc._author_text(name).split()
    return len(code) >= 3 and len(words) >= 2 and "".join(w[0] for w in words) == code


_NOT_A_REAL_SITE = re.compile(r"\b(?:training|test|demo|sandbox)\b", re.I)
_FACILITY_WORD = re.compile(
    r"\b(?:CENTRE|CENTER|HOSPITAL|CAMPUS|BUILDING|TOWER|PAVILION|INSTITUTE|CLINIC|HALL|WING|SCHOOL|COLLEGE|PLANT|"
    r"FACILITY|OFFICES?|LAB|LABS|LABORATORY|ANNEX|PARK|PLAZA|STATION|WAREHOUSE|ARENA|STADIUM|LIBRARY|RESIDENCE)\b",
    re.I)


def org_firm_printed_alone(text: Optional[str], index, org_db) -> Optional[str]:
    """The one org author printed on a line of its own with a company type (``ELEKTA LIMITED``), in the org's
    spelling with the printed type ("Elekta Limited"), or None. For a sheet whose authors the model did not read
    (GEN-07356, second run); the org itself never counts (learning/30)."""
    import field_corrections as fc

    found = {}
    previous = ""
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        # under a form label ("Submitted To:", "Reviewed By:", "Returned To:") a firm is a role, not the author:
        # CN Tower submittals name the reviewing architect so (learning/30)
        label, previous = previous, line
        key = fc.author_core(line)
        if (not _company_type(line) or not key or key not in index or fc._is_generic_author(key)
                or is_org_own_name(line, org_db) or label.endswith(":")):
            continue
        found.setdefault(key, line)
    if len(found) != 1:
        return None
    key, line = next(iter(found.items()))
    return keep_printed_company_type([line], [index[key].name], text, index)[0]


def org_facility(client, org_db) -> Optional[str]:
    """``client`` when it is the org's own name followed by a facility (``THE OTTAWA HOSPITAL CANCER CENTRE`` for
    toh). The org's name alone, another firm, or the org's name and a country (``COCA-COLA de MEXICO``) is None."""
    words = str(client or "").split()
    for k in range(1, len(words)):
        if is_org_own_name(" ".join(words[:k]), org_db) and _FACILITY_WORD.search(" ".join(words[k:])):
            return " ".join(words)
    return None


# Tree nodes that hold drawings without naming a place ("None Assigned", "Not Required", "In Progress").
_PLACEHOLDER_BUILDINGS = {"NONE ASSIGNED", "NOT REQUIRED", "IN PROGRESS", "NOT APPLICABLE", "TBD", "ARCHIVED"}
_SPELLING = {"CENTRE": "CENTER", "THEATRE": "THEATER", "METRE": "METER"}


def _place_words(value) -> str:
    """Upper-case words, ``&`` as AND, British -re spellings as -er: ``Cancer Centre`` = ``CANCER CENTER``."""
    words = re.findall(r"[A-Z0-9]+", str(value or "").upper().replace("&", " AND ").replace("'", "").replace("’", ""))
    return " ".join(_SPELLING.get(w, w) for w in words)


# Words that say what kind of place a building is, not which one. A building name made only of them ("Cancer Centre",
# "Parking Garage", "North Tower") names that building only when it is the whole printed value: inside a longer name
# it is a part of another place's name. Queensway Carleton's "Cancer Centre" matched inside OTTAWA REGIONAL CANCER
# CENTRE, a General Campus building (SO-20260397, 4 sheets; learning/35).
GENERIC_PLACE_WORDS = frozenset("""
    THE OF AND AT NEW OLD MAIN NORTH SOUTH EAST WEST CENTRAL UPPER LOWER
    CANCER CENTER HOSPITAL BUILDING BUILDINGS TOWER WING LINK BLOCK PAVILION PAVILLION ANNEX ADDITION EXPANSION
    PARKING GARAGE HOUSE LODGE RESEARCH CLINIC CLINICS HEALTH SCIENCE SCIENCES INSTITUTE MEDICAL OFFICE OFFICES
    RESIDENCE POWER PLANT LAUNDRY MAINTENANCE ADMINISTRATION EDUCATION LABORATORY LABORATORIES SERVICE SERVICES
    PATIENT EMERGENCY CRITICAL CARE TUNNEL BASEMENT SITE BOILER LOADING DOCK MACHINE ROOM ROOMS ELECTRICAL
    MECHANICAL HIGH VOLTAGE SCHOOL GYM GYMNASIUM LIBRARY CAFETERIA CHAPEL CENTRE REHAB REHABILITATION CHILDRENS
    PLAZA PARK CAMPUS GENERAL REGIONAL
""".split())


def generic_place_name(key: str) -> bool:
    """A ``_place_words`` key made only of ``GENERIC_PLACE_WORDS``."""
    words = key.split()
    return bool(words) and all(w in GENERIC_PLACE_WORDS for w in words)


def site_of_printed_building(printed: List[Optional[str]], buildings: List[tuple]) -> Optional[tuple]:
    """``(site, building)`` when the printed values (the client line, the site line) name exactly one of the org's
    buildings, as whole words: THE OTTAWA HOSPITAL CANCER CENTRE names toh's building "The Ottawa Hospital Cancer
    Center", which is under General Campus. A building of one word ("Main", "Tunnel") names nothing on its own; of
    two buildings named, the longer wins when it holds the shorter ("Cancer Centre" inside "The Ottawa Hospital
    Cancer Center"). None when the names point to more than one site, or to none."""
    hay = [f" {_place_words(v)} " for v in printed if v and _place_words(v)]
    if not hay:
        return None
    hits = []
    for name, site in buildings or []:
        key = _place_words(name)
        if len(key.split()) < 2 or key in _PLACEHOLDER_BUILDINGS:
            continue
        if generic_place_name(key):
            # only the whole value, or the value with its own site's name: CANCER CENTRE and QUEENSWAY CARLETON
            # HOSPITAL - CANCER CENTRE name Queensway's building, OTTAWA REGIONAL CANCER CENTRE does not
            own = set(_place_words(site).split()) | {"THE", "AND", "AT", "OF"}
            if any(f" {key} " in h and set(h.replace(f" {key} ", " ").split()) <= own for h in hay):
                hits.append((key, name, site))
        elif any(f" {key} " in h for h in hay):
            hits.append((key, name, site))
    hits = [h for h in hits if not any(h[0] != o[0] and f" {h[0]} " in f" {o[0]} " for o in hits)]
    sites = {site for _k, _n, site in hits}
    if len(sites) != 1:
        return None
    return sites.pop(), hits[0][1]


def exact_org_site(value, site_names) -> Optional[str]:
    """The org's site whose name ``value`` is, letter case aside (``GENERAL CAMPUS`` -> ``General Campus``), else
    None. The wizard's upload check accepts only an org site, written exactly as Echo has it."""
    exact = str(value or "").strip()
    names = [str(s).strip() for s in site_names or [] if str(s).strip()]
    if exact and exact in names:
        return exact
    want = exact.casefold()
    hits = [s for s in names if s.casefold() == want]
    return hits[0] if want and len(set(hits)) == 1 else None


_COMPANY_TYPES = {"INC": "INC", "INCORPORATED": "INC", "LTD": "LTD", "LIMITED": "LTD", "CORP": "CORP",
                  "CORPORATION": "CORP", "LLC": "LLC", "LLP": "LLP", "PLC": "PLC", "ULC": "ULC"}
_TYPE_AT_END = re.compile(r"[\s,]+(?:inc|incorporated|ltd|limited|corp|corporation|llc|llp|plc|ulc)\.?\s*$", re.I)


def _company_type(name) -> Optional[str]:
    import field_corrections as fc

    words = fc._author_text(name).split()
    return _COMPANY_TYPES.get(words[-1]) if words else None


def keep_printed_company_type(read: List[str], names: List[str], text: Optional[str], index) -> List[str]:
    """The org-list names, except where a name read from the sheet and printed whole in its text layer has
    another company type than the org's spelling: ELEKTA LIMITED is not toh's "Elekta, Inc". There the sheet
    wins, in the org's spelling of the firm: "Elekta Limited". A name read only from a logo keeps the org's
    spelling (Cleland Jardine Engineering Inc. -> Ltd). The user's rule (2026-12-02): what the sheet prints
    beats the stored list when we are sure of it."""
    import field_corrections as fc

    hay = f" {fc._author_text(text)} "
    out = list(names)
    for n in read:
        key = fc._snap_author(n, index)
        org_name = index[key].name if key else None
        if not org_name or org_name not in out or f" {fc._author_text(n)} " not in hay:
            continue
        printed, stored = _company_type(n), _company_type(org_name)
        if not printed or not stored or printed == stored:
            continue
        word = str(n).split()[-1]
        word = word.capitalize() if word.isupper() else word
        out[out.index(org_name)] = f"{_TYPE_AT_END.sub('', org_name).strip()} {word}"
    return out


_NOT_A_PROFESSION = {"AND", "THE", "OF", "INC", "LTD", "LIMITED", "INCORPORATED", "COMPANY", "CORPORATION", "LLC"}


def generic_words_moved(name) -> Optional[str]:
    """``architects TILLMANN RUTH ROBINSON inc.`` -> ``TILLMANN RUTH ROBINSON architects inc.``: the profession words a
    name starts with (EDDE's generic author words: architects, engineering, consulting...) put after the firm's own
    words and before its company type, the order the org's list writes them in. None when the name starts with no
    such word, or has nothing else."""
    import field_corrections as fc

    words = str(name or "").split()
    professions = fc._GENERIC_AUTHOR_WORDS - _NOT_A_PROFESSION
    lead = []
    while len(words) > 1 and re.sub(r"[^A-Z]", "", words[0].upper()) in professions:
        lead.append(words.pop(0))
    tail = [words.pop()] if len(words) > 1 and _TYPE_AT_END.search(" " + words[-1]) else []
    if not lead or not any(re.sub(r"[^A-Z0-9]", "", w.upper()) not in fc._GENERIC_AUTHOR_WORDS for w in words):
        return None
    return " ".join(words + lead + tail)


_COMMA_BEFORE_TYPE = re.compile(
    r",\s*(?=(?:inc|incorporated|ltd|limited|corp|corporation|co|company|llc|llp|plc|ulc|lp)\.?\s*$)", re.I)


def author_display(name) -> str:
    """No comma before the company type in an Authors cell: "Elekta, Inc" -> "Elekta Inc" (the user's ask,
    2026-12-02)."""
    return _COMMA_BEFORE_TYPE.sub(" ", str(name)).strip()


def clean_answer(answer: Optional[dict], evidence: Dict[str, object], text: str,
                 org: Optional[OrgContext] = None, date_order: Optional[str] = None,
                 pdf_words: Optional[list] = None, file_stem: Optional[str] = None,
                 revision_table: Optional["rt.Table"] = None) -> Cleaned:
    """``pdf_words``: PyMuPDF words of the page's text layer, for EDDE's revision-row rule.
    ``file_stem``: the file's name without extension (its filing ID when named after the sticker).
    ``revision_table``: the text layer's revision table (``revision_table.read``), for ``revision_from_table``."""
    answer = answer or {}
    values: Dict[str, object] = {f: text_or_none(answer.get(f)) for f in ANSWER_TEXT_FIELDS}
    values["authors"] = authors_list(answer)
    out = Cleaned(values)

    def note(column, old, new, rule=""):
        if old != new:
            out.notes.append(f"{column}: {_show(old)} -> {_show(new)}" + (f" ({rule})" if rule else ""))

    # 1. the evidence rule
    ctx_early = org.ctx if org and org.ctx is not None else None
    for f in EVIDENCE_FIELDS:
        if f in ("authors", "title"):
            # authors: judged name by name below. title: a heading drawn as outlines is not in the
            # text layer but is read faithfully from the image (UHN-000113 'DEMOLITION', the label
            # agrees); its status stays in the raw file. Values the model could infer (address,
            # client, site, authors, status) are the ones the rule is for.
            continue
        if evidence.get(f) == "not_printed" and values.get(f) is not None:
            # Org site names that match the org list stay: a title-block site is often drawn as
            # vectors / a logo and never lands in the text layer (UHN-000047).
            # ... unless the sheet prints the org's own facility instead: the model then picked an org site from
            # its list (GEN-07346: "University of Ottawa Heart Institute" on a Cancer Centre sheet, learning/30).
            # A printed building of the org under that same site still keeps it. (``client`` comes before
            # ``site`` in EVIDENCE_FIELDS: an unprinted client is already blank here.)
            facility = org_facility(values.get("client"), getattr(ctx_early, "org_db", "")) if ctx_early else None
            place = site_of_printed_building([values.get("client")], getattr(org, "buildings", None) or [])
            other_place = bool(place) and place[0] != exact_org_site(values[f], getattr(ctx_early, "site_names", None))
            if (f == "site" and ctx_early is not None
                    and matches_org_site(values[f], getattr(ctx_early, "site_names", None))
                    and not other_place
                    and not (not place and facility and printed_in(facility, text, "client"))):
                out.notes.append(f"site: kept org site {values[f]!r} (not in text layer)")
                continue
            # An AS-BUILT stamp is a contractor's box or rubber stamp, an image: the text layer never has
            # it (UHN-000096, 103..107; every one checked on the drawing, 2026-11-28).
            if f == "revision_status" and names_as_built(values[f]):
                out.notes.append(f"revision_status: kept AS-BUILT stamp {values[f]!r} (a stamp is an image)")
                continue
            out.blanked.append(f"{f}: {values[f]!r}")
            values[f] = None
    if (evidence.get("document_number") == "not_printed" and values.get("document_number") is None
            and evidence.get("has_text") and answer.get("document_number")):
        code = sheet_code_printed_alone(answer["document_number"], text)
        if code:
            same = str(answer["document_number"]).strip().upper().endswith(code.upper())
            note("Document #", answer["document_number"], code,
                 "sheet_code_printed_alone" if same else "sheet_code_printed_alone, not the number field's (QC)")
            values["document_number"] = code
    # a document number never starts with a dash: the model read only the tail of a split number
    # (GEN-07333 "-ELK-XX-XX-DR-G.01", third run, learning/30)
    dn = values.get("document_number")
    if dn and re.match(r"[-_/.]", str(dn)) and evidence.get("has_text"):
        tail = sheet_code_printed_alone(dn, text) or str(dn).lstrip("-_/. ") or None
        note("Document #", dn, tail, "tail_of_a_split_number")
        values["document_number"] = tail
    if part_of_project_title(values.get("document_number"), values.get("project_name")):
        out.blanked.append(f"document_number: {values['document_number']!r} (a word of the project title)")
        values["document_number"] = None
    each = evidence.get("authors_each") or {}
    dropped = [n for n in values["authors"] if each.get(n) == "not_printed"]
    if dropped:
        out.blanked.append("authors: " + "; ".join(repr(n) for n in dropped))
        values["authors"] = [n for n in values["authors"] if n not in dropped]
    # The filing sticker read as the project number (MEX-03944 and 4 other Coca-Cola scans, learning/26): a file is
    # named after its sticker, and no project number is the sheet's own filing ID. (Not done for the Document #:
    # consultants' files are often named after their sheet number, LA-310.)
    squash = lambda v: re.sub(r"[^0-9A-Z]", "", str(v or "").upper())  # noqa: E731
    if file_stem and values.get("project_number") and squash(values["project_number"]) == squash(file_stem):
        out.blanked.append(f"project_number: {values['project_number']!r} (the file's own filing ID: a sticker)")
        values["project_number"] = None
    # a plot / print stamp is never the issue date (the prompt says so since 2026-12-03; VH-32654 still read one)
    if (values.get("issue_date_printed") and evidence.get("has_text") and not evidence.get("text_incomplete")
            and printed_only_with_time(values["issue_date_printed"], text)):
        out.blanked.append(f"issue_date: {values['issue_date_printed']!r} (printed only with a time of day: a plot stamp)")
        values["issue_date_printed"] = values["issue_date_iso"] = None
    # Revision-row date first: resolve revision_date before issue_date so sheet_date_order for the
    # issue date can see the revision row's reading (not a plot-stamp year).
    for iso_f, printed_f in (("revision_date_iso", "revision_date_printed"),
                             ("issue_date_iso", "issue_date_printed")):
        asked = values.get(iso_f)
        iso = iso_date(asked)
        if asked and not iso:
            out.blanked.append(f"{iso_f}: {asked!r} (not a real past date)")
        # holds for scans too: the ISO form may not say more than the printed date does
        # the sheet's own other dates: its text layer, plus the dates the agent read (a scan has no layer)
        others = "\n".join(str(v) for v in (text, values.get("issue_date_printed"), values.get("revision_date_printed"))
                           if v)
        printed = values.get(printed_f)
        final, why = resolve_date(iso, printed, values.get("date_format_printed"), date_order,
                                  sheet_date_order(printed, others),
                                  label_order=nearby_label_order(printed, pdf_words),
                                  same_dates=unambiguous_dates(others),
                                  sequence_order=revision_sequence_order(printed, others))
        if why:
            (out.blanked if final is None else out.notes).append(f"{iso_f}: {why}")
        values[iso_f] = final

    # Revision Date must come from a printed revision-row string (not a bare model ISO / plot stamp).
    if values.get("revision_date_iso") and not values.get("revision_date_printed"):
        out.blanked.append(
            f"revision_date_iso: {values['revision_date_iso']!r} (no revision_date_printed)")
        values["revision_date_iso"] = None

    # Distinct printed revision vs issue must not collapse to the issue ISO (model copy error).
    if (values.get("revision_date_printed") and values.get("issue_date_printed")
            and str(values["revision_date_printed"]).strip() != str(values["issue_date_printed"]).strip()
            and values.get("revision_date_iso") and values.get("issue_date_iso")
            and values["revision_date_iso"] == values["issue_date_iso"]):
        rebuilt = iso_from_printed_date(values["revision_date_printed"])
        if rebuilt and rebuilt != values["issue_date_iso"]:
            note("Revision Date", values["revision_date_iso"], rebuilt, "re-resolve_printed_row")
            values["revision_date_iso"] = rebuilt
        elif not iso_supported(values["revision_date_iso"], values["revision_date_printed"]):
            out.blanked.append(
                f"revision_date_iso: collapsed to issue {values['revision_date_iso']!r}; "
                f"printed revision {values['revision_date_printed']!r} unsupported")
            values["revision_date_iso"] = None

    # The latest row of the revision table is the sheet's revision: the model sometimes reads the first row
    # (GEN-07336 / GEN-07361: A 12/05/23 read, C 03/10/23 printed below it; learning/30)
    if evidence.get("has_text") and not evidence.get("text_incomplete"):
        later = latest_revision_row(text, values.get("revision_date_printed"), values.get("revision_date_iso"))
        if later:
            mark, printed, iso, name = later
            note("Revision", f"{values.get('revision_number')} {values.get('revision_date_printed')}",
                 f"{mark} {printed}", "a later revision row of the same table")
            values.update(revision_number=mark, revision_date_printed=printed, revision_date_iso=iso,
                          revision_name=name)

    # When a revision table row exists, its date wins over copying the issue / plot stamp into
    # revision_date (common on CN scans). If both printed strings are identical but the model
    # invented different ISOs, drop the unsupported revision ISO rather than keep a stamp year.
    if (values.get("revision_number") or values.get("revision_name")) and values.get("revision_date_printed"):
        if (values.get("revision_date_iso") and values.get("issue_date_printed")
                and values.get("revision_date_printed") == values.get("issue_date_printed")
                and values.get("revision_date_iso") != values.get("issue_date_iso")
                and not iso_supported(values.get("revision_date_iso"), values.get("revision_date_printed"))):
            out.notes.append(
                f"revision_date_iso: dropped stamp-like {values['revision_date_iso']!r} "
                f"(prefer revision row / issue reading)")
            values["revision_date_iso"] = values.get("issue_date_iso")

    # Bulletin / revision-name rows: if the printed revision date parses and differs from issue,
    # prefer that parse even when the model left revision blank.
    if (not values.get("revision_date_iso") and values.get("revision_date_printed")
            and (values.get("revision_number") or values.get("revision_name"))):
        rebuilt = iso_from_printed_date(values["revision_date_printed"])
        if rebuilt:
            note("Revision Date", None, rebuilt, "printed_revision_row")
            values["revision_date_iso"] = rebuilt

    # 2. EDDE's own rules, with the org's lists
    ctx = ctx_early
    on = ctx.settings if ctx is not None else {}
    import field_corrections as fc

    # Scans: one confusable-digit flip in Document # when Project Number anchors it (7↔9, 0↔O…).
    if (evidence.get("document_number") == "image_only" and values.get("document_number")
            and values.get("project_number")):
        fixed = fix_confusable_id(str(values["document_number"]), str(values["project_number"]))
        if fixed:
            note("Document #", values["document_number"], fixed, "confusable_digit")
            values["document_number"] = fixed

    if on.get("revision_number_cleanup", True) and values.get("revision_number"):
        new, rule = fc.correct_revision_number(values["revision_number"])
        if rule:
            note("Revision Number", values["revision_number"], new, rule)
            values["revision_number"] = text_or_none(new)
    if phrase_copied_from_revision_name(values.get("revision_number"), values.get("revision_name")):
        note("Revision Number", values["revision_number"], None, "same_phrase_as_revision_name")
        values["revision_number"] = None
    # a revision row's description that is only a firm of the sheet's own authors is the BY / contractor column read as
    # the description (SO-20260397 GEN-07385 / 07399 "Tristan Construction": 2 of 675 read revision names, both wrong)
    rn_firm = firm_letters(values.get("revision_name")) if not is_blank_value(values.get("revision_name")) else ""
    if len(rn_firm) >= 5 and any(firm_letters(a) == rn_firm for a in (answer.get("authors") or [])
                                 if isinstance(a, str)):
        note("Revision Name", values["revision_name"], None, "revision_name_is_an_author")
        values["revision_name"] = None
    digit = LONE_LOOKALIKE_MARK.get(str(values.get("revision_number") or "").strip())
    if digit:
        note("Revision Number", values["revision_number"], digit, "lone_lookalike_letter")
        values["revision_number"] = digit
    # Not done: dropping a leading zero ("02" -> "2"). Echo rarely stores one (48 of ~24,000 numeric
    # marks), but on the sheets that print one it kept it 3 times of 4 (CNT-09041/47/50 "03"/"04";
    # only CNT-09031 "02" -> "2"). Measured 2026-11-17, rejected.
    if on.get("revision_field_from_pdf_text", True) and values.get("revision_name") and evidence.get("has_text") \
            and not evidence.get("text_incomplete"):
        new, rule = fc.printed_revision_field(values["revision_name"], text)
        if rule:
            note("Revision Name", values["revision_name"], new, rule)
            values["revision_name"] = text_or_none(new)
    # EDDE's revision_number_from_pdf_row: the mark of the one PDF revision row that prints both the
    # row's description and its date (UHN-000057: the agent read "Issued for TENDER", "23 05 31" and
    # no mark). As in EDDE it also replaces a mark that row contradicts (revision_number_replace_from_row).
    if (on.get("revision_number_from_pdf_row", True) and pdf_words and values.get("revision_name")
            and evidence.get("has_text") and not evidence.get("text_incomplete")):
        current = values.get("revision_number")
        if not current or on.get("revision_number_replace_from_row", True):
            dates = set(fc.azure_revision_dates(values.get("revision_date_printed")))
            if values.get("revision_date_iso"):
                dates.add(datetime.date.fromisoformat(values["revision_date_iso"]))
            mark = revision_mark_from_pdf_row(values["revision_name"], dates, pdf_words)
            if mark and (not current or not same_mark(current, mark)):
                note("Revision Number", current, mark, "pdf_revision_row")
                values["revision_number"] = mark
    if revision_table is not None and evidence.get("has_text") and not evidence.get("text_incomplete"):
        found = revision_from_table(values, revision_table)
        if found:
            rule, changes = found
            note("Revision", " | ".join(_show(values.get(k)) for k in changes),
                 " | ".join(_show(v) for v in changes.values()), rule)
            values.update(changes)
    if on.get("drop_author_initials", True):
        initials = [n for n in values["authors"] if fc.is_initials(n)]
        if initials:
            note("Authors", values["authors"], [n for n in values["authors"] if n not in initials], "initials")
            values["authors"] = [n for n in values["authors"] if n not in initials]
    if is_placeholder_site(values.get("site")) and not is_blank_value(values.get("site")):
        # a read made while the prompt still listed the bucket key as a site (``is_placeholder_site``)
        note("Site", values["site"], None, "placeholder_site")
        values["site"] = None
    if ctx is not None:
        if on.get("site_from_org_sites") or on.get("site_from_project_name"):
            new, rule = site_from_org(values, text, ctx, name_rules=bool(on.get("site_from_org_sites")),
                                      project_rules=bool(on.get("site_from_project_name")))
            if rule:
                note("Site", values.get("site"), new, rule)
                values["site"] = text_or_none(new)
        if on.get("site_from_org_sites"):
            site_names = ctx.site_names
            current = values.get("site")
            exact = exact_org_site(current, site_names)
            if exact is None:
                # no org site on the sheet: a building of the org printed as the client or site line gives its site.
                # THE OTTAWA HOSPITAL CANCER CENTRE on Elekta's sheets is toh's building "The Ottawa Hospital Cancer
                # Center", under General Campus; it was written as the Site until 2026-12-03, which is no toh site
                # (the wizard's upload check rejects it).
                place = site_of_printed_building([values.get("client"), current], getattr(org, "buildings", None) or [])
                if place:
                    note("Site", current, place[0], f"site_of_printed_building: {place[1]}")
                    values["site"] = place[0]
            elif exact != current:
                note("Site", current, exact, "org_site_spelling")
                values["site"] = exact
            # Site is one of the org's sites or blank: Echo has no other (the wizard's upload check rejects any other
            # value, letter case included). A new client's empty site list leaves the value as read.
            if site_names and not is_blank_value(values.get("site")) and exact_org_site(values["site"], site_names) is None:
                out.blanked.append(f"site: {values['site']!r} (not one of the org's sites)")
                values["site"] = None
        if on.get("revision_status_from_org_list") and ctx.revision_statuses:
            # Echo's Revision Status is the org's own list: map what the sheet says onto it, and
            # leave blank what the list has no value for (EDDE does the same: blank until named)
            # the revision row's own wording first; a stamp ("NOT FOR CONSTRUCTION") is only a
            # fallback and a negated status is never mapped to the status it denies
            usable = bool(evidence.get("has_text")) and not evidence.get("text_incomplete")
            mapped, rule = map_revision_status(fc, values.get("revision_name"), values.get("revision_status"),
                                               text, usable, ctx.revision_statuses)
            if mapped != values.get("revision_status"):
                note("Revision Status", values.get("revision_status"), mapped, rule or "not_in_org_list")
            values["revision_status"] = mapped
        own = [n for n in values["authors"] if fc.is_own_org_name(n, ctx.org_db)]
        if own:
            note("Authors", values["authors"], [n for n in values["authors"] if n not in own], "own_org")
            values["authors"] = [n for n in values["authors"] if n not in own]
        if on.get("authors_from_org_list") and ctx.authors:
            # a logo that sets the profession above the firm's name is read profession first: "architects TILLMANN
            # RUTH ROBINSON inc." matched none of hpha's authors, so it was dropped beside WalterFedy (32 sheets) or
            # kept as read (34), where "Tillmann Ruth Robinson Architects" is in the list (SO-20260400, 2026-12-04)
            moved = {}
            for n in values["authors"] + dropped:
                alt = generic_words_moved(n)
                if alt and fc._snap_author(n, ctx.authors) is None and fc._snap_author(alt, ctx.authors) is not None:
                    moved[n] = alt
            if moved:
                note("Authors", values["authors"], [moved.get(n, n) for n in values["authors"]], "profession_word_first")
                values["authors"] = [moved.get(n, n) for n in values["authors"]]
                dropped = [moved.get(n, n) for n in dropped]
            typo = {n: hit for n in values["authors"] if fc._snap_author(n, ctx.authors) is None
                    for hit in [org_author_one_typo_off(n, ctx.authors)] if hit}
            if typo:
                new = list(dict.fromkeys(typo.get(n, n) for n in values["authors"]))
                note("Authors", values["authors"], new, "org_author_one_typo_off")
                values["authors"] = new
        if on.get("authors_from_org_list") and ctx.authors and dropped:
            # A firm's name in its logo is drawn, not typed: the model reads it from the image and
            # the text layer never has it (MULVEY & BANANI, BRANCH AUDIOVISUAL, superkül inc.).
            # EDDE's Azure OCR reads logos too. Such a name comes back only when it is one of the
            # org's own authors (EDDE's snap: same core, unique containment or close spelling),
            # in the org's spelling; a name the org has never used stays dropped.
            restored = []
            for n in dropped:
                if fc.is_initials(n) or fc.is_own_org_name(n, ctx.org_db):
                    continue
                for name in fc.match_authors([n], "", values.get("site") or "", ctx.authors, ctx.site_names,
                                             org_db=ctx.org_db):
                    if name not in values["authors"] and name not in restored:
                        restored.append(name)
            if restored:
                note("Authors", values["authors"], values["authors"] + restored, "org_author_in_image")
                values["authors"] = values["authors"] + restored
        if on.get("authors_from_org_list") and ctx.authors:
            names = fc.match_authors(values["authors"], text, values.get("site") or "", ctx.authors,
                                     ctx.site_names, org_db=ctx.org_db)
            if names:
                # EDDE adds org authors printed anywhere in the text; a name only in the notes ("COORDINATE …
                # WITH ARCHITECTURAL, CIVIL, BLUE IMP DRAWINGS", HA-0063) is not the sheet's author. Text-only
                # additions stay when a line is mostly that name: a title-block or consultant-list entry.
                read = fc.match_authors(values["authors"], "", values.get("site") or "", ctx.authors,
                                        ctx.site_names, org_db=ctx.org_db)
                kept = [n for n in names if n in read or named_on_its_own_line(n, text, ctx.authors)]
                for n in names:
                    if n not in kept:
                        out.notes.append(f"Authors: {n!r} only in the notes, not added")
                # EDDE never adds the org itself from the text (its client line; added 4 times, right 0), but its
                # check misses toh ("The Ottawa Hospital"): a name the model read stays (learning/30)
                own = [n for n in kept if n not in read and is_org_own_name(n, ctx.org_db)]
                for n in own:
                    out.notes.append(f"Authors: {n!r} is the org itself, not added from the text")
                names = [n for n in kept if n not in own]
            names = keep_printed_company_type(values["authors"], names, text, ctx.authors)
            # the firms the sheet prints stay, matched or not (user rule, 2026-12-08: "if those authors are genuine
            # and are on the sheet then we will keep it after matching with the toh's list"): EDDE's rule dropped every
            # name outside the org list once one matched, so SO-20260397's APV sheets lost APV Canada Inc. and Tristan
            # Construction beside Bregman and Hamann Architects. Each read name in its order: the org's spelling when it
            # is an org author, else as read when it is a firm's name (``genuine_printed_author``); then the org
            # authors only the text layer prints (own line, as above).
            names, out.unverified_authors = printed_and_org_authors(values["authors"], names, values, ctx,
                                                                    evidence.get("authors_each") or {})
            if names != values["authors"]:
                note("Authors", values["authors"], names, "org_list")
                values["authors"] = names
        if on.get("authors_from_org_list") and ctx.authors and not values["authors"] and evidence.get("has_text"):
            firm = org_firm_printed_alone(text, ctx.authors, ctx.org_db)
            if firm:
                note("Authors", values["authors"], [firm], "org_firm_printed_alone")
                values["authors"] = [firm]
    shown = [author_display(n) for n in values["authors"]]
    if shown != values["authors"]:
        note("Authors", values["authors"], shown, "no_comma_before_company_type")
        values["authors"] = shown

    # 3. a project name that only repeats the hospital or the client is kept (2026-12-08, learning/35): it is what the
    #    sheet prints as the project ("PROJECT: Ottawa General Hospital."). Blanking it was wrong on all 13 labelled
    #    rows it fired on (Echo's project name was that name on 9 and held it on 4); toh files 223 sheets under the
    #    project "Ottawa General Hospital".

    # 4. key details: each one printed on a sheet with a text layer
    # a partial text layer (title block drawn as outlines) proves nothing: treat as a scan
    has_text = bool(evidence.get("has_text")) and not evidence.get("text_incomplete")
    details: List[str] = []
    for d in (answer.get("key_details") or [])[:8] if isinstance(answer.get("key_details"), list) else []:
        d = text_or_none(d)
        if d and d not in details:
            details.append(d)
    if has_text and details:
        printed = [d for d in details if printed_in(d, text, "key_details")]
        # most items printed: the layer covers this content, so an unprinted one is suspect and goes.
        # Most unprinted: the layer does not cover it (a spec page drawn as outlines): keep them all.
        if len(printed) * 2 >= len(details):
            for d in details:
                if d not in printed:
                    out.blanked.append(f"key_details: {d!r}")
            details = printed
        else:
            out.notes.append(f"key_details: {len(details) - len(printed)} of {len(details)} not in the text layer; "
                             "kept (the layer does not cover that content)")
    values["key_details"] = details[:6]

    # 5. the summary: every specific term must appear in the text layer and/or vision fields;
    #    scans are checked against vision fields + key_details only. Filler stripped; title echo
    #    enriched with printed key_details when present.
    answer_for_summary = dict(answer or {})
    answer_for_summary["key_details"] = values.get("key_details") or answer_for_summary.get("key_details")
    out.summary_check = check_summary(values.get("summary"), text, answer_for_summary, has_text, fields=values)
    if out.summary_check.get("status") == "from_fields":
        out.notes.append("summary: written from the fields (" + ("nothing to check the sentences against)"
                         if out.summary_check.get("proof") == "vision_fields"
                         else f"too little printed: {out.summary_check['unsupported']})"))
    elif out.summary_check["kept"] != values.get("summary"):
        out.blanked.append(f"summary: not supported {out.summary_check['unsupported']}")
    if out.summary_check.get("title_echo") and out.summary_check.get("kept"):
        out.notes.append(
            f"summary: title_echo_ratio={out.summary_check.get('title_echo_ratio')} "
            f"(enriched with key_details when possible)")
    values["summary"] = out.summary_check["kept"]

    # 6. EDDE's text tidy and Echo's character limits
    out.notes.extend(echo_rules.apply_to_values(values))
    return out
