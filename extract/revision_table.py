"""A drawing's revision table read from its PDF text layer, by word position (learning/34).

The agent picks the parts of a sheet it looks at, and a revision table away from the title block can go unseen:
on SO-20260391's Matter sheets (``/Rotate 180``) the ``ISSUED FOR / DATE / NO.`` table sits mid-height in the
right-hand column, and on all 13 sheets where revision 17 was missed no tile the agent opened covered it. This
module finds such a table in the text layer itself, so the cleaner can check the agent's reading against it.

``read(page)`` -> ``Table`` or None. A row is a text line holding exactly one numeric date, a description of
three letters or more and at most one revision mark (a number or one letter) next to the date, either before it
(``17  2024.10.08  CONSTRUCTION  JD``) or right after it (``2024-06-10  7.  ISSUED FOR ...``). A table is two or
more rows stacked in one column (left edges or date columns aligned, each row close to the next) whose dates read
in one order run one way down the table. Words are taken in the page's view space and in each line's own
direction, so a rotated page or a vertical table reads like any other. One table on the page, or None.

The rules that use it (``clean.revision_from_table``) act only on a fully numbered table, or one whose only
unnumbered row is newer than all the numbered ones (an as-built line added on top: SO-20260391 VH-32664..71).
"""

from __future__ import annotations

import datetime
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import fitz

NUMERIC_DATE = re.compile(r"(?<![\d])(\d{1,4})([-/.])(\d{1,2})\2(\d{2,4})(?![\d])")
MARK_BEFORE = re.compile(r"^(\d{1,3}|[A-Za-z])\.?$")
MARK_AFTER = re.compile(r"^(\d{1,3}\.?|[A-Za-z]\.)$")
INITIALS = re.compile(r"^[A-Z]{1,4}([&,/.+][A-Z]{1,4})*\.?$")
ROW_GAP = 6.0       # x text height: the largest gap between two cells of one row
MAX_ROW_WORDS = 14
STACK_GAP = 5.0     # x text height: the largest step from one row to the next
ALIGN = 4.0         # x text height: left edges or date columns this close are one column


@dataclass(frozen=True)
class Row:
    mark: Optional[str]
    date_text: str
    date: datetime.date
    name: str


@dataclass(frozen=True)
class Table:
    rows: Tuple[Row, ...]   # top to bottom
    order: str              # ymd | dmy | mdy

    @property
    def newest(self) -> Row:
        return max(self.rows, key=lambda r: r.date)

    @property
    def numbered(self) -> List[Row]:
        return [r for r in self.rows if r.mark is not None]


def date_readings(token: str, today: Optional[datetime.date] = None) -> dict:
    """``{'ymd' | 'dmy' | 'mdy': date}``: every reading of a numeric date token that is a real past date."""
    m = NUMERIC_DATE.fullmatch(str(token or "").strip().rstrip("."))
    if not m:
        return {}
    today = today or datetime.date.today()
    a, _, b, c = m.groups()

    def year(s):
        y = int(s)
        if len(s) == 2:
            y += 2000 if y <= today.year % 100 else 1900
        elif len(s) != 4:
            return None
        return y if 1900 <= y <= today.year else None

    def day(y, mo, d):
        try:
            v = datetime.date(y, mo, d)
        except (TypeError, ValueError):
            return None
        return v if v <= today else None

    out = {}
    if len(a) == 4:
        y = year(a)
        v = day(y, int(b), int(c)) if y else None
        if v:
            out["ymd"] = v
        return out
    y = year(c)
    if y:
        for order, (mo, d) in (("dmy", (int(b), int(a))), ("mdy", (int(a), int(b)))):
            v = day(y, mo, d)
            if v:
                out[order] = v
    if len(a) == 2 and len(c) == 2:  # yy/mm/dd
        y2 = year(a)
        v = day(y2, int(b), int(c)) if y2 else None
        if v:
            out["ymd"] = v
    return out


def _frame(rect: fitz.Rect, angle: int) -> Tuple[float, float, float, float]:
    """A view-space box in the frame where text at ``angle`` reads left to right."""
    if angle == 0:
        return rect.x0, rect.y0, rect.x1, rect.y1
    if angle == 180:
        return -rect.x1, -rect.y1, -rect.x0, -rect.y0
    if angle == 90:
        return rect.y0, -rect.x1, rect.y1, -rect.x0
    return -rect.y1, rect.x0, -rect.y0, rect.x1


def words(page) -> List[dict]:
    """The text layer's words in view space, each in its line's reading frame, a date glued to the next cell's
    text split off (``2024.10.15ISSUED``)."""
    rot = page.rotation_matrix
    origin = fitz.Point(0, 0) * rot
    out: List[dict] = []
    # text only: with image blocks (rawdict's default) a page with a large picture took 10 s (BENZ-007569), without 0
    flags = fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES
    for block in page.get_text("rawdict", flags=flags).get("blocks", []):
        for line in block.get("lines", []):
            d = fitz.Point(line["dir"]) * rot - origin
            angle = round(math.degrees(math.atan2(d.y, d.x))) % 360
            if angle not in (0, 90, 180, 270):
                continue
            chars = [c for s in line.get("spans", []) for c in s.get("chars", [])]
            cur: list = []
            for c in chars + [None]:
                if c is not None and c["c"].strip():
                    cur.append(c)
                    continue
                if cur:
                    box = fitz.Rect(cur[0]["bbox"])
                    for x in cur[1:]:
                        box |= fitz.Rect(x["bbox"])
                    x0, y0, x1, y1 = _frame(box * rot, angle)
                    out.extend(_unglued({"t": "".join(x["c"] for x in cur), "x0": x0, "y0": y0, "x1": x1,
                                         "y1": y1, "angle": angle}))
                cur = []
    return out


def _unglued(w: dict) -> List[dict]:
    m = NUMERIC_DATE.match(w["t"])
    if not (m and m.end() < len(w["t"]) and w["t"][m.end()].isalpha()):
        return [w]
    cut = w["x0"] + (w["x1"] - w["x0"]) * m.end() / len(w["t"])
    return [{**w, "t": w["t"][:m.end()], "x1": cut}, {**w, "t": w["t"][m.end():], "x0": cut}]


def _rows(ws: List[dict]) -> List[dict]:
    rows = []
    for d in ws:
        if not date_readings(d["t"]):
            continue
        h = max(d["y1"] - d["y0"], 1.0)
        mid = (d["y0"] + d["y1"]) / 2
        line = sorted((w for w in ws if w["angle"] == d["angle"] and abs((w["y0"] + w["y1"]) / 2 - mid) <= 0.45 * h
                       and abs((w["y1"] - w["y0"]) - h) <= 0.6 * h), key=lambda w: w["x0"])
        i = line.index(d)
        lo = hi = i
        while lo > 0 and line[lo]["x0"] - line[lo - 1]["x1"] <= ROW_GAP * h:
            lo -= 1
        while hi < len(line) - 1 and line[hi + 1]["x0"] - line[hi]["x1"] <= ROW_GAP * h:
            hi += 1
        seg = line[lo:hi + 1]
        if len(seg) > MAX_ROW_WORDS or sum(1 for w in seg if date_readings(w["t"])) != 1:
            continue
        at = seg.index(d)
        before, after = seg[:at], seg[at + 1:]
        mark = None
        if before and MARK_BEFORE.match(before[-1]["t"]):
            mark, before = before[-1]["t"].rstrip("."), before[:-1]
        elif after and MARK_AFTER.match(after[0]["t"]):
            mark, after = after[0]["t"].rstrip("."), after[1:]
        # NO. DATE DESCRIPTION BY: the description follows the date; the words before it only when none do
        desc = after if any(re.search(r"[A-Za-z]{3}", w["t"]) for w in after) else before
        # the BY column's initials ("JD", "C&B") are a cell of their own: a wider gap than a word space
        while len(desc) > 1 and INITIALS.match(desc[-1]["t"]) and desc[-1]["x0"] - desc[-2]["x1"] > 1.2 * h:
            desc = desc[:-1]
        name = " ".join(w["t"] for w in desc).strip()
        if not re.search(r"[A-Za-z]{3}", name):
            continue
        rows.append({"date": d, "mark": mark, "name": name, "left": seg[0]["x0"], "mid": mid, "h": h,
                     "angle": d["angle"]})
    return rows


def _stacks(rows: List[dict]) -> List[List[dict]]:
    stacks: List[List[dict]] = []
    for r in sorted(rows, key=lambda r: (r["angle"], r["mid"])):
        for s in stacks:
            last = s[-1]
            h = max(r["h"], last["h"])
            if (r["angle"] == last["angle"] and 0 < r["mid"] - last["mid"] <= STACK_GAP * h
                    and (abs(r["left"] - last["left"]) <= ALIGN * h
                         or abs(r["date"]["x0"] - last["date"]["x0"]) <= ALIGN * h)):
                s.append(r)
                break
        else:
            stacks.append([r])
    return [s for s in stacks if len(s) >= 2]


def _rank(mark: str):
    return (0, int(mark)) if mark.isdigit() else (1, mark.upper())


def read(page) -> Optional[Table]:
    """The page's one revision table, or None (no table, or several)."""
    found = []
    for stack in _stacks(_rows(words(page))):
        fits = []
        for order in ("ymd", "dmy", "mdy"):
            dates = [date_readings(r["date"]["t"]).get(order) for r in stack]
            if None in dates:
                continue
            if all(a <= b for a, b in zip(dates, dates[1:])) or all(a >= b for a, b in zip(dates, dates[1:])):
                fits.append((order, dates))
        # every reading order that fits must give the same newest row on the same day (05/06/23 read day first
        # and month first are two days: no answer), and that row must be the only newest
        if not fits or len({(ds.index(max(ds)), max(ds)) for _, ds in fits}) > 1:
            continue
        order, dates = fits[0]
        if dates.count(max(dates)) != 1:
            continue
        found.append(Table(tuple(Row(r["mark"], r["date"]["t"], d, r["name"]) for r, d in zip(stack, dates)), order))
    return found[0] if len(found) == 1 else None


def is_numbered(table: Table) -> bool:
    """Two or more numbered rows whose marks (all numbers, or all letters) rise with their dates."""
    marked = sorted(table.numbered, key=lambda r: r.date)
    ranks = [_rank(r.mark) for r in marked]
    return (len(marked) >= 2 and len({k[0] for k in ranks}) == 1
            and all(a < b for a, b in zip(ranks, ranks[1:])))


def fully_numbered(table: Table) -> bool:
    return is_numbered(table) and len(table.numbered) == len(table.rows) and len(table.rows) >= 3


def added_on_top(table: Table) -> bool:
    """One unnumbered row, newer than every numbered row: a line added later (``2025.04.10 AS-BUILT BY: ...``)."""
    unmarked = [r for r in table.rows if r.mark is None]
    newest = table.newest
    return (is_numbered(table) and len(unmarked) == 1 and unmarked[0] is newest
            and all(newest.date > r.date for r in table.numbered))
