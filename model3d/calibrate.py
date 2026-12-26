"""Scale calibration from printed dimensions (the two-point caliper).

The title-block scale is a hint only: sheets get resized when printed to PDF, and one sheet
can carry views at 1:100 and 1:50 (UHN-000026). So the scale is measured: a printed
dimension ("974", "12'-6\"") sits beside its dimension line; the line's length in points
and the printed value give mm per point. Every dimension in the view gives one estimate;
the scale is their median, accepted only when

- at least ``min_inliers`` estimates agree within ``tolerance`` (3%), and
- the inliers include both a horizontal and a vertical dimension (the perpendicular
  cross-check), or, when they all run one way, a title-block scale agrees within the
  same tolerance; ``require_perpendicular=False`` drops this check.

All geometry here is in unrotated PDF points (what ``get_drawings`` / ``get_text`` return).
"""

import math
import re
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import fitz

from model3d.ftin import FRACTION_DENOMINATORS, inches as _inches, run_together as _run_together  # noqa: F401

PAPER_MM_PER_PT = 25.4 / 72.0

_IMPERIAL = re.compile(
    r"""^(?:(?P<ft>\d+)\s*'\s*-?\s*)?(?:(?P<in>\d+)(?:\s+(?P<num>\d+)/(?P<den>\d+))?\s*(?:"|''))?$""")
_METRIC = re.compile(r"^\d{2,6}(?:\.\d+)?$")
# 1:50, not a time: a plot stamp's "1:22:54 PM" read as 1:22 kept HPHA-06756's years as dimensions (2026-12-22)
_SCALE = re.compile(r"\b1\s*:\s*(\d{1,4})\b(?!\s*:\s*\d)")
# 1/4"=1'-0" -> 48, 1 1/2"=1'-0" -> 8, 1"=20' -> 240: inches of paper to feet of building
_IMPERIAL_SCALE = re.compile(r"""(?:(?<![\d/])(\d{1,2})\s+)?(?<![\d/])(\d{1,2})(?:\s*/\s*(\d{1,3}))?\s*"\s*=\s*(\d{1,3})\s*'""")


def parse_dimension(text: str, units: str = "auto") -> Optional[float]:
    """Printed dimension -> millimetres. ``units``: auto | mm | imperial.

    auto: feet/inch marks mean imperial, a bare number means millimetres.
    """
    t = (text or "").strip().replace("\u2032", "'").replace("\u2033", '"').replace("\u2019", "'")
    if not t:
        return None
    if units in ("auto", "imperial") and ("'" in t or '"' in t):
        m = _IMPERIAL.match(t)
        if not m or not (m.group("ft") or m.group("in")):
            return None
        # model3d/ftin.py: a stacked fraction run together (2'-9 3/8" as 2'-938") is read there for every reader
        inches = _inches(m.group("ft"), m.group("in"), m.group("num"), m.group("den"))
        return inches * 25.4 if inches else None
    if units in ("auto", "mm") and _METRIC.match(t):
        v = float(t)
        return v if 50 <= v <= 200000 else None
    return None


def scale_units(text: str) -> str:
    """"imperial" when the scales printed in ``text`` are all feet and inches (1/8" = 1'-0"): a bare number there is
    a year, a duct size or a tag, never a dimension (HPHA-06901, 06902, 06874 were graded Low on "1948", "2021",
    "215" read as millimetres, 2026-12-22); "auto" otherwise (a 1:N scale, both kinds, or none printed)."""
    t = (text or "").replace("\u2032", "'").replace("\u2019", "'").replace("\u2033", '"').replace("\u201d", '"')
    return "imperial" if _IMPERIAL_SCALE.search(t) and not _SCALE.search(t) else "auto"


def title_scale(text: str) -> List[int]:
    """Scale ratios printed on the sheet ("SCALE 1 : 50" -> 50, 'SCALE 1/4" = 1'-0"' -> 48)."""
    t = (text or "").replace("\u2032", "'").replace("\u2019", "'").replace("\u2033", '"').replace("\u201d", '"')
    found = {int(m) for m in _SCALE.findall(t)}
    for whole, num, den, feet in _IMPERIAL_SCALE.findall(t):
        inches = (int(whole) if whole else 0) + (int(num) / int(den) if den else int(num))
        if inches > 0:
            found.add(round(12 * int(feet) / inches))
    return sorted(r for r in found if 1 <= r <= 5000)


def mm_per_pt_for_ratio(ratio: int) -> float:
    return PAPER_MM_PER_PT * ratio


def two_point(p1: Sequence[float], p2: Sequence[float], value_mm: float) -> float:
    """mm per point from two points a known distance apart."""
    d = math.dist(p1, p2)
    if d <= 0:
        raise ValueError("points coincide")
    return value_mm / d


def check_two_point(mm_per_pt: float, p3: Sequence[float], p4: Sequence[float], value_mm: float) -> float:
    """Relative error of a second known distance measured with the calibration."""
    return (math.dist(p3, p4) * mm_per_pt - value_mm) / value_mm


@dataclass
class DimText:
    text: str
    mm: float
    center: Tuple[float, float]
    direction: Tuple[float, float]  # unit vector along the text baseline
    height: float
    length: float


@dataclass
class Estimate:
    dim: DimText
    line_length_pt: float
    mm_per_pt: float
    orientation: str  # h | v | other
    p0: Tuple[float, float] = (0.0, 0.0)  # measured dimension-line ends (unrotated pt)
    p1: Tuple[float, float] = (0.0, 0.0)


@dataclass
class Calibration:
    mm_per_pt: Optional[float]
    ok: bool
    reason: str
    estimates: List[Estimate] = field(default_factory=list)
    inliers: List[Estimate] = field(default_factory=list)
    holdout_errors: List[float] = field(default_factory=list)
    title_ratios: List[int] = field(default_factory=list)

    @property
    def implied_ratio(self) -> Optional[float]:
        return self.mm_per_pt / PAPER_MM_PER_PT if self.mm_per_pt else None

    def summary(self) -> dict:
        return {
            "mm_per_pt": round(self.mm_per_pt, 4) if self.mm_per_pt else None,
            "implied_scale": f"1:{self.implied_ratio:.1f}" if self.implied_ratio else None,
            "title_block_scales": [f"1:{r}" for r in self.title_ratios],
            "ok": self.ok, "reason": self.reason,
            "estimates": len(self.estimates), "inliers": len(self.inliers),
            "holdout_abs_error_pct": (round(100 * statistics.mean(abs(e) for e in self.holdout_errors), 2)
                                      if self.holdout_errors else None),
            "holdout_max_error_pct": (round(100 * max(abs(e) for e in self.holdout_errors), 2)
                                      if self.holdout_errors else None),
            "dimensions": [{"text": e.dim.text, "mm": e.dim.mm, "line_pt": round(e.line_length_pt, 2),
                            "mm_per_pt": round(e.mm_per_pt, 4), "orientation": e.orientation,
                            "inlier": e in self.inliers} for e in self.estimates],
        }


def dimension_texts(page: fitz.Page, clip: Optional[fitz.Rect] = None, units: str = "auto") -> List[DimText]:
    out = []
    for block in page.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            text = "".join(s["text"] for s in line["spans"]).strip()
            mm = parse_dimension(text, units)
            if mm is None:
                continue
            x0, y0, x1, y1 = line["bbox"]
            dx, dy = line["dir"]
            horiz = abs(dx) >= abs(dy)
            w, h = x1 - x0, y1 - y0
            out.append(DimText(text=text, mm=mm, center=((x0 + x1) / 2, (y0 + y1) / 2),
                               direction=(dx, dy), height=h if horiz else w, length=w if horiz else h))
    return out


Segment = Tuple[Tuple[float, float], Tuple[float, float], str]


def line_segments(page: fitz.Page, clip: Optional[fitz.Rect] = None, layers: Optional[re.Pattern] = None
                  ) -> List[Segment]:
    segs: List[Segment] = []
    for path in page.get_drawings():
        name = path.get("layer") or ""
        if layers is not None and not layers.search(name):
            continue
        r = fitz.Rect(path["rect"])
        if clip is not None and not (r.x1 >= clip.x0 and r.x0 <= clip.x1 and r.y1 >= clip.y0 and r.y0 <= clip.y1):
            continue
        for item in path["items"]:
            if item[0] == "l":
                segs.append(((item[1].x, item[1].y), (item[2].x, item[2].y), name))
    return segs


def _local(dim: DimText, p):
    """Point -> (t along the text direction, s across it), origin at the text centre."""
    ux, uy = dim.direction
    dx, dy = p[0] - dim.center[0], p[1] - dim.center[1]
    return dx * ux + dy * uy, dx * -uy + dy * ux


def _measure(dim: DimText, segs: List[Segment], angle_tol_deg: float = 2.0):
    """``(length, end0, end1)`` of the dimension line belonging to ``dim``.

    The dimension line is a run of segments parallel to the text, nearest offset first,
    spanning the text centre. Its *measured* length is tick to tick: the nearest crossing
    of a non-parallel segment (tick, arrow, extension line) on each side of the text,
    because CAD dimension lines overshoot their extension lines (UHN-000026: line
    999.9..1088.9, ticks at 1005.6 and 1083.3 = 1370 mm at 1:50). Segments inside the box
    around the text are ignored: CAD exports draw a text mask there (a rectangle with
    diagonals) that otherwise looks like a short dimension line.
    """
    ux, uy = dim.direction
    nx, ny = -uy, ux
    cx, cy = dim.center
    # the mask is wider than the text bbox and off-centre (UHN-000026: 27 pt for 19.8 pt text)
    half_t, half_s = dim.length / 2 + max(4.0, dim.length / 2), dim.height / 2 + 4.0
    cos_tol = math.cos(math.radians(angle_tol_deg))
    max_off = 3.0 * max(dim.height, 1.0)
    parallel, crossing = {}, []
    for p1, p2, _layer in segs:
        t1, s1 = _local(dim, p1)
        t2, s2 = _local(dim, p2)
        if abs(t1) <= half_t and abs(t2) <= half_t and abs(s1) <= half_s and abs(s2) <= half_s:
            continue  # text mask
        L = math.hypot(t2 - t1, s2 - s1)
        if L < 0.3:
            continue
        if abs(t2 - t1) / L >= cos_tol:
            off = (s1 + s2) / 2
            if 0.05 * dim.height <= abs(off) <= max_off:
                parallel.setdefault(round(off * 2) / 2, []).append((min(t1, t2), max(t1, t2)))
        elif abs(t2 - t1) / L <= 0.94:  # more than ~20 deg off: tick / arrow / extension
            crossing.append((t1, s1, t2, s2))
    for off, spans in sorted(parallel.items(), key=lambda kv: abs(kv[0])):
        spans.sort()
        merged = [list(spans[0])]
        for a, b in spans[1:]:
            if a <= merged[-1][1] + max(dim.length * 1.5, 2.0):  # bridge the gap left for the text
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            if not (a <= 0.0 <= b and (b - a) > dim.length):
                continue
            ticks = []
            for t1, s1, t2, s2 in crossing:
                if (s1 - off) * (s2 - off) > 0 and min(abs(s1 - off), abs(s2 - off)) > 1.0:
                    continue  # does not reach the line
                t = t1 if s2 == s1 else t1 + (off - s1) * (t2 - t1) / (s2 - s1)
                if a - 1.5 <= t <= b + 1.5:
                    ticks.append(t)
            left = [t for t in ticks if t < -dim.length / 2]
            right = [t for t in ticks if t > dim.length / 2]
            if not left or not right:
                continue
            ta, tb = max(left), min(right)
            p0 = (cx + ta * ux + off * nx, cy + ta * uy + off * ny)
            p1 = (cx + tb * ux + off * nx, cy + tb * uy + off * ny)
            return tb - ta, p0, p1
    return None


def calibrate(page: fitz.Page, clip: Optional[fitz.Rect] = None, units: str = "auto",
              tolerance: float = 0.03, min_inliers: int = 2, require_perpendicular: bool = True,
              dim_layers: str = r"DIM", skip_points: Sequence[Tuple[float, float]] = ()) -> Calibration:
    """Measure mm per point inside ``clip`` (unrotated PDF rect; None = whole page). A length printed
    at one of ``skip_points`` is not a dimension (a travel distance along an exit route). ``units`` "auto" follows
    the scales printed in the view, else on the sheet (``scale_units``)."""
    view_text = page.get_text("text", clip=clip)
    if units == "auto":
        units = scale_units(view_text) if (_SCALE.search(view_text) or _IMPERIAL_SCALE.search(view_text)) \
            else scale_units(page.get_text("text"))
    dims = [d for d in dimension_texts(page, clip, units)
            if not any(abs(_local(d, p)[0]) <= d.length / 2 + 2 and abs(_local(d, p)[1]) <= d.height / 2 + 2
                       for p in skip_points)]
    lay = re.compile(dim_layers, re.I) if dim_layers else None
    segs = line_segments(page, clip, lay) if lay else []
    if not segs:
        segs = line_segments(page, clip)
    ratios = title_scale(view_text) or title_scale(page.get_text("text"))
    estimates: List[Estimate] = []
    all_segs = None
    for d in dims:
        m = _measure(d, segs)
        if m is None and lay is not None:
            all_segs = all_segs if all_segs is not None else line_segments(page, clip)
            m = _measure(d, all_segs)
        if m is None or m[0] <= 0:
            continue
        L, p0, p1 = m
        ux, uy = d.direction
        orient = "h" if abs(uy) < 0.05 else "v" if abs(ux) < 0.05 else "other"
        estimates.append(Estimate(dim=d, line_length_pt=L, mm_per_pt=d.mm / L, orientation=orient,
                                  p0=p0, p1=p1))
    if not estimates:
        return Calibration(None, False, "no printed dimension with a measurable dimension line",
                           title_ratios=ratios)
    # consensus: the estimate with the most others within tolerance (ties -> median-most)
    vals = sorted(e.mm_per_pt for e in estimates)
    med = statistics.median(vals)
    anchor = max(vals, key=lambda v: (sum(abs(o - v) / v <= tolerance for o in vals), -abs(v - med)))
    inliers = [e for e in estimates if abs(e.mm_per_pt - anchor) / anchor <= tolerance]
    scale = statistics.median(e.mm_per_pt for e in inliers)
    # leave-one-out: each inlier measured with the scale from the others
    holdout = []
    for e in inliers:
        rest = [o.mm_per_pt for o in inliers if o is not e]
        if rest:
            holdout.append((e.line_length_pt * statistics.median(rest) - e.dim.mm) / e.dim.mm)
    orients = {e.orientation for e in inliers}
    title_match = next((r for r in ratios
                        if abs(mm_per_pt_for_ratio(r) - scale) / scale <= tolerance), None)
    agree = f"{len(inliers)} of {len(estimates)} dimensions agree within {tolerance:.0%}"
    if len(inliers) < min_inliers:
        ok, reason = False, f"only {len(inliers)} of {len(estimates)} dimensions agree within {tolerance:.0%}"
    elif require_perpendicular and not {"h", "v"} <= orients:
        if title_match:
            # one axis only, but the printed title-block scale confirms it
            ok, reason = True, agree + f"; one axis, confirmed by title-block scale 1:{title_match}"
        else:
            ok, reason = False, "no perpendicular cross-check (inliers all " + "/".join(sorted(orients)) + ")"
    else:
        ok, reason = True, agree + (f"; title-block 1:{title_match} agrees" if title_match else "")
    return Calibration(scale, ok, reason, estimates, inliers, holdout, ratios)
