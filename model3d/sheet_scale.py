"""A view's scale from what its sheet prints about itself (2026-12-22, learning/48).

A floor plan's scale is its printed label unless the view's own dimensions confirm it (``calibrate``). HPHA's
plans print no dimensions, and their PDFs measure 1.348 times their printed scales (learning/47): the label was
off on every sheet and nothing could tell. What a sheet prints about its own sizes can:

* **level marks** in a section or elevation: each level's printed elevation, and the gap the view draws between
  two levels at the view's printed scale. HPHA-06806's section prints Level 3 +23'-0" and Level 4 +34'-6"
  (11'-6") and draws them 69.7 pt apart: 15.5 ft at its 1/16" = 1'-0", so 11.5 / 15.5 = 0.742;
* **travel distances** on a life-safety plan: the printed length against the drawn line from its start dot
  (``fire.FirePlan.route_checks``).

Each gives an ``Estimate``: printed size / drawn size at the printed scale, 1.0 when the label is right. ``decide``
keeps a factor only when at least ``MIN_AGREE`` estimates lie within ``TOL`` of each other and they are most of
them; a factor within ``MIN_DEV`` of 1 confirms the label instead of changing it. A sheet that prints no such
sizes can take its job's factor (``levels.job_scale``: the sections of other sheets of the same page size).
Code only, no AI.
"""
import math
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence

import fitz

from model3d import calibrate as cal
from model3d.levels import REACH_PT, datum_m, level_name

TOL = 0.01        # estimates within 1 % of one another agree (HPHA's: 0.737-0.743, level marks 0.7411-0.7419)
MIN_DEV = 0.02    # within 2 % of 1, the printed label is confirmed rather than changed
MIN_AGREE = 3     # estimates that must agree
MAJORITY = 0.6    # ... and be this share of all of them
FACTOR_RANGE = (0.2, 5.0)  # an estimate outside it is a mismatched pair, not a scale


@dataclass
class Estimate:
    factor: float  # printed size / drawn size at the printed scale
    kind: str      # "level marks" or "travel distance"
    where: str     # the view or sheet it came from

    def summary(self) -> dict:
        return {**asdict(self), "factor": round(self.factor, 4)}


def decide(estimates: Sequence[Estimate], tol: float = TOL, min_dev: float = MIN_DEV, min_agree: int = MIN_AGREE,
           majority: float = MAJORITY) -> Optional[dict]:
    """The factor most estimates agree on: ``{factor, agree, of, kinds, corrects}``; None when fewer than
    ``min_agree`` agree within ``tol`` or they are not ``majority`` of all. ``corrects``: the factor is more than
    ``min_dev`` from 1, so the printed scale is off by it."""
    est = [e for e in estimates if e.factor and FACTOR_RANGE[0] <= e.factor <= FACTOR_RANGE[1]]
    if len(est) < min_agree:
        return None
    med = statistics.median(e.factor for e in est)
    best = max(est, key=lambda c: (sum(1 for e in est if abs(e.factor - c.factor) <= tol * c.factor),
                                   -abs(c.factor - med)))
    agree = [e for e in est if abs(e.factor - best.factor) <= tol * best.factor]
    if len(agree) < min_agree or len(agree) < majority * len(est):
        return None
    f = statistics.median(e.factor for e in agree)
    return {"factor": round(f, 4), "agree": len(agree), "of": len(est), "kinds": dict(Counter(e.kind for e in agree)),
            "corrects": abs(f - 1.0) > min_dev}


def kinds_text(kinds: dict) -> str:
    """{"level marks": 4, "travel distance": 2} -> "4 level marks, 2 travel distances"."""
    return ", ".join(f"{n} {k if n == 1 or k.endswith('s') else k + 's'}" for k, n in kinds.items())


def _lines(page):
    """(text, rect in view space) of every text line on a ``page_source.Page``."""
    out = []
    for b in page.pdf_page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            t = " ".join("".join(s["text"] for s in ln["spans"]).split())
            if t:
                out.append((t, page.to_view(fitz.Rect(ln["bbox"]))))
    return out


def _centre(r):
    return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


def level_gap_factors(page, views) -> List[Estimate]:
    """One estimate for each pair of consecutive level marks down a column of a view that prints a scale: the
    printed height between them over the gap drawn at that scale. A mark is a signed height ("+23' - 0\"")
    beside a level's name ("LEVEL 3", ``levels.level_name``), read across the page; pairs never cross views."""
    lines = _lines(page)
    names = [(level_name(t), r) for t, r in lines]
    names = [(n, r) for n, r in names if n]
    if not names:
        return []
    marks = []
    for t, r in lines:
        v = datum_m(t)
        if v is None or r.width <= r.height:  # read across the page: the gap is measured down it
            continue
        c = _centre(r)
        _, rn = min(names, key=lambda nr: math.dist(c, _centre(nr[1])))
        if math.dist(c, _centre(rn)) <= REACH_PT:
            marks.append((round(v, 4), r))
    out: List[Estimate] = []
    for view in views:
        if not view.ratio or not view.region:
            continue
        box = fitz.Rect(*page.frac_to_view(view.region))
        cols = {}
        for v, r in marks:
            if box.contains(fitz.Point(*_centre(r))):
                cols.setdefault(round(r.x0 / 3), {}).setdefault(v, (r.y0 + r.y1) / 2)
        mm_per_pt = cal.mm_per_pt_for_ratio(view.ratio)
        where = f"{view.title} ({view.scale_text or '1:%d' % view.ratio})"
        for col in cols.values():
            pts = sorted(col.items())  # by elevation
            for (v1, y1), (v2, y2) in zip(pts, pts[1:]):
                gap = abs(y2 - y1)
                if v2 > v1 and gap > 1:
                    out.append(Estimate((v2 - v1) * 1000 / (gap * mm_per_pt), "level marks", where))
    return out


def sheet_text_pt(pdf_page, min_chars: int = 200) -> Optional[dict]:
    """The size most of a sheet's text is set in: ``{pt, share, chars}`` (font size in points, rounded to a quarter;
    its share of the characters), None with fewer than ``min_chars`` characters. Drafting standards letter a sheet
    at a fixed height on paper (3/32" general text: 9.5 pt on HPHA's and VH's full-size sheets), so text far smaller
    than any standard prints it says the sheet is a reduced print (learning/49)."""
    sizes: Counter = Counter()
    for b in pdf_page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                t = s["text"].strip()
                if len(t) >= 2 and 1 <= s["size"] <= 40:
                    sizes[round(s["size"] * 4) / 4] += len(t)
    n = sum(sizes.values())
    if n < min_chars:
        return None
    pt, k = sizes.most_common(1)[0]
    return {"pt": pt, "share": round(k / n, 2), "chars": n}


def doors_veto(doors, printed_mm_per_pt: float, factor: float, good: float = 0.6, margin: float = 0.3) -> Optional[dict]:
    """Whether a view's own doors refuse a borrowed factor: at least ``good`` of them standard leaf widths at the
    printed scale (``quality.door_leaves``) and ``margin`` fewer at the factor. HPHA-06874's HVAC plans: 80-86 %
    at the printed 1/4", none at x0.742. ``doors``: found at the printed scale (``openings.find_doors``)."""
    from model3d.quality import door_leaves
    at_printed = door_leaves([d.radius_pt * printed_mm_per_pt for d in doors])
    at_job = door_leaves([d.radius_pt * printed_mm_per_pt * factor for d in doors])
    if at_printed and at_job and at_printed["standard"] >= good and at_printed["standard"] - at_job["standard"] >= margin:
        return {"doors": at_printed["doors"], "standard_at_printed": at_printed["standard"],
                "standard_at_job": at_job["standard"]}
    return None
