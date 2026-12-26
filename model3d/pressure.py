"""Room pressures in a plan view, read through the sheet's own legend.

HPHA-06806 Level 4 outlines some rooms in its "PRESSURIZED ROOMS" line style (a magenta dashed line on
A-MEMBRANE) and prints a signed number in each of them: +10, +7.5, -2.5, -5, -7 (and 0 in the corridor,
the reference). A room's pressure is the number printed in it when the outline runs along at least half
of its walls; the outline also closes the room where its partitions are off the wall layers. A positive room keeps
air from coming in (a clean room), a negative one keeps it from getting out (an isolation room): a
facility manager checks these against the HVAC. The sheet prints no unit (pascals are usual), so the
value is kept exactly as printed. Only a sheet whose legend names pressurized rooms is read: elsewhere a
number in a room is something else.

Geometry is in unrotated PDF points, like ``model3d.walls``.
"""
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import fitz
from shapely.geometry import LineString, Point, box as shp_box
from shapely.ops import unary_union

from model3d.fire import _segments, join_dashes
from model3d.legend import LegendRow, read_legend

PRESSURE_LABEL = re.compile(r"PRESSURI[SZ]ED|\bPRESSURE\b|\bISOLATION\b|\bNEGATIVE\b|\bPOSITIVE\b", re.I)
VALUE = re.compile(r"^(?:[+\-\u2212]\s?\d+(?:\.\d+)?|0(?:\.0+)?)$")  # signed, or a plain 0
NOT_VALUES = re.compile(r"DIM|TTLB|TITLE|BORDER|GRID|REV", re.I)

XY = Tuple[float, float]


@dataclass
class PressurePlan:
    row: LegendRow
    outline_lines: List[LineString] = field(default_factory=list)
    values: List[Tuple[str, XY]] = field(default_factory=list)  # as printed ("+10", "-2.5", "0"), and where


def find_pressures(page, clip, *, rows: Optional[Sequence[LegendRow]] = None) -> Optional[PressurePlan]:
    """The pressurized-room outlines and the pressure values printed in ``clip``; None when the
    sheet's legend names no pressurized rooms."""
    pp = page.pdf_page
    drawings = pp.get_drawings()
    rows = read_legend(page, drawings) if rows is None else rows
    row = next((r for r in rows if PRESSURE_LABEL.search(r.label)), None)
    if row is None:
        return None
    plan = PressurePlan(row=row)
    view = shp_box(clip.x0, clip.y0, clip.x1, clip.y1) if clip is not None else None
    samples = [fitz.Rect(r.sample[0] - 1, r.sample[1] - 1, r.sample[2] + 1, r.sample[3] + 1) for r in rows]
    lines = []
    for d in drawings:
        if not row.matches(d):
            continue
        if any(s.contains(fitz.Rect(d["rect"])) for s in samples):
            continue  # the legend's own sample
        for seg in _segments(d):
            if view is not None:
                seg = seg.intersection(view)
            if not seg.is_empty and seg.length > 0:
                lines.extend(seg.geoms if hasattr(seg, "geoms") else [seg])
    plan.outline_lines = join_dashes(lines)
    for span in pp.get_texttrace():
        text = "".join(chr(c[0]) for c in span["chars"]).strip()
        if not VALUE.match(text) or NOT_VALUES.search(span.get("layer") or ""):
            continue
        x0, y0, x1, y1 = span["bbox"]
        c = ((x0 + x1) / 2, (y0 + y1) / 2)
        if clip is None or clip.contains(fitz.Point(*c)):
            plan.values.append((text.replace("\u2212", "-").replace(" ", ""), c))
    return plan


def room_pressures(rooms, plan: Optional[PressurePlan], mm_per_pt: float, min_share: float = 0.5,
                   reach_mm: float = 300.0) -> Dict[int, str]:
    """Room index -> the pressure printed inside it (two values in one room joined with " / "), for a
    room the legend's line outlines: at least ``min_share`` of its outline within ``reach_mm`` of it. On
    HPHA-06806 Level 4 the pressurized rooms are 72-100 % outlined; a corridor that took in a room through
    a door not closed is 10-38 % (it read "-2.5 / -7"), and the corridor's own "0" is the reference."""
    if plan is None or not plan.outline_lines:
        return {}
    zone = unary_union([ln.buffer(reach_mm / mm_per_pt) for ln in plan.outline_lines])
    out: Dict[int, List[str]] = {}
    for text, xy in plan.values:
        p = Point(xy)
        for i, rm in enumerate(rooms):
            if rm.polygon.contains(p):
                ring = rm.polygon.exterior
                if ring.length and ring.intersection(zone).length >= min_share * ring.length:
                    out.setdefault(i, []).append(text)
                break
    return {i: " / ".join(dict.fromkeys(v)) for i, v in out.items()}
