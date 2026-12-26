"""Fire separations and exit routes in a plan view, read through the sheet's own legend.

Life-safety plans (HPHA-06806 "FIRE SEPARATION & TRAVEL DISTANCE PLAN") draw a fire separation as a
line of its own style along the rated walls and the travel distance as another line through the
corridors to the exits; the legend says which style is which ("1 HR FRR", "TRAVEL DISTANCE"). The
model shows what the drawing says (these walls are marked as a separation, this is the route drawn
to the exit); it does not check either against a building code.

A travel distance starts at a filled dot (HPHA-06806: 12 pt across, drawn in A-HATCH strips; the drafter's
worst-case point, learning/47) and runs to each exit, its length printed beside it. ``route_checks`` pairs each
printed length with the line drawn from the dot to the end it is printed by: printed size against drawn size,
which ``sheet_scale`` uses to check the printed scale.

Geometry is in unrotated PDF points, like ``model3d.walls``.
"""
import heapq
import math
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import fitz
from shapely.geometry import LineString, MultiPolygon, Point as shp_point, Polygon, box as shp_box
from shapely.ops import unary_union

from model3d.calibrate import parse_dimension
from model3d.legend import LegendRow, read_legend

SEPARATION_LABEL = re.compile(r"\bF\.?\s?R\.?\s?R\b|\bFIRE\s+(?:SEPARATION|RATED|WALL|BARRIER)|"
                              r"\bSMOKE\s+(?:SEPARATION|BARRIER)|\b\d+(?:\.\d+)?\s*HRS?\b", re.I)
EGRESS_LABEL = re.compile(r"TRAVEL\s+DISTANCE|EGRESS|EXIT\s+(?:ROUTE|PATH|ACCESS)", re.I)
RATING_TAG = re.compile(r"\bF\.?\s?R\.?\s?R\b|\b\d+(?:\.\d+)?\s*HRS?\b", re.I)
EXIT_TEXT = re.compile(r"^\s*(?:EXIT|STAIR\s*[A-Z0-9]{0,3})\s*$", re.I)

XY = Tuple[float, float]


@dataclass
class FirePlan:
    separation: Optional[LegendRow]
    egress: Optional[LegendRow]
    separation_lines: List[LineString] = field(default_factory=list)
    egress_lines: List[LineString] = field(default_factory=list)
    tags: List[Tuple[str, XY]] = field(default_factory=list)       # "1 HR F.R.R." and where it is
    exits: List[Tuple[str, XY]] = field(default_factory=list)      # "EXIT", "STAIR A"
    distances: List[Tuple[str, XY]] = field(default_factory=list)  # travel distances printed on the route
    route_checks: List[Tuple[str, float, float]] = field(default_factory=list)  # (printed, its mm, drawn pt from the dot)


def _segments(drawing) -> List[LineString]:
    out = []
    for item in drawing["items"]:
        if item[0] == "l":
            pts = [item[1], item[2]]
        elif item[0] == "re":
            r = item[1]
            pts = [fitz.Point(r.x0, r.y0), fitz.Point(r.x1, r.y0), fitz.Point(r.x1, r.y1), fitz.Point(r.x0, r.y1), fitz.Point(r.x0, r.y0)]
        elif item[0] == "qu":
            q = item[1]
            pts = [q.ul, q.ur, q.lr, q.ll, q.ul]
        elif item[0] == "c":
            pts = [item[1], item[4]]
        else:
            continue
        for a, b in zip(pts[:-1], pts[1:]):
            if (a.x, a.y) != (b.x, b.y):
                out.append(LineString([(a.x, a.y), (b.x, b.y)]))
    return out


def join_dashes(lines: Sequence[LineString], max_gap_pt: float = 8.0, angle_tol_deg: float = 3.0,
                offset_pt: float = 0.75) -> List[LineString]:
    """A line drawn dashed (separate short lines) as the straight runs it draws, gaps closed: dashes on
    one line (within ``angle_tol_deg`` and ``offset_pt``) with gaps up to ``max_gap_pt`` become one
    segment, and runs whose ends meet within ``max_gap_pt`` (a corner) are joined. ``max_gap_pt`` is on
    paper, where a line type's dashes are set: HPHA-06806 leaves 4-5 pt between dashes, a doorway at
    1:192 is 13 pt or more. Adding up the dashes alone gave 40.0 m for a 58.8 m route (Level 3)."""
    segs = []
    for ln in lines:
        cs = list(ln.coords)
        segs += [(a, b) for a, b in zip(cs, cs[1:]) if a != b]
    cos_tol = math.cos(math.radians(angle_tol_deg))
    used = [False] * len(segs)
    runs = []
    for i, (a, b) in enumerate(segs):
        if used[i]:
            continue
        L = math.dist(a, b)
        u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
        n = (-u[1], u[0])
        group = [i]
        used[i] = True
        for j, (c, d) in enumerate(segs):
            if used[j]:
                continue
            M = math.dist(c, d)
            if abs((d[0] - c[0]) * u[0] + (d[1] - c[1]) * u[1]) / M < cos_tol:
                continue
            if max(abs((p[0] - a[0]) * n[0] + (p[1] - a[1]) * n[1]) for p in (c, d)) > offset_pt:
                continue
            group.append(j)
            used[j] = True
        # along the line: merge the intervals the dashes cover, bridging gaps up to max_gap_pt
        spans = sorted(sorted(((p[0] - a[0]) * u[0] + (p[1] - a[1]) * u[1]) for p in segs[k]) for k in group)
        merged = [list(spans[0])]
        for lo, hi in spans[1:]:
            if lo <= merged[-1][1] + max_gap_pt:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi])
        for lo, hi in merged:
            runs.append(((a[0] + u[0] * lo, a[1] + u[1] * lo), (a[0] + u[0] * hi, a[1] + u[1] * hi)))
    out = [LineString(r) for r in runs]
    # corners: the nearest pair of ends of two runs, when within a gap
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            d, p, q = min((math.dist(p, q), p, q) for p in runs[i] for q in runs[j])
            if 0 < d <= max_gap_pt:
                out.append(LineString([p, q]))
    return out


def _text_lines(page, clip):
    """(text, unrotated rect, view rect) of each text line in ``clip``."""
    pp = page.pdf_page
    rot = pp.rotation_matrix
    lines = []
    for block in pp.get_text("dict", clip=clip)["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip()
            if text:
                r = fitz.Rect(line["bbox"])
                lines.append((text, r, r * rot))
    return lines


def _text_groups(page, clip, seed) -> List[Tuple[str, fitz.Rect]]:
    """Lines of text matching ``seed``, each with the lines stacked right above or below it (a tag
    written over two or three lines: "EX. 1" / "HR" / "F.R.R."), joined in reading order."""
    pp = page.pdf_page
    lines = _text_lines(page, clip)
    out, used = [], set()
    for i, (text, _, v) in enumerate(lines):
        if i in used or not seed.search(text):
            continue
        group, box = {i}, fitz.Rect(v)
        grown = True
        while grown:
            grown = False
            for j, (_, _, w) in enumerate(lines):
                h = min(box.height, w.height)
                if (j not in group and min(box.x1, w.x1) > max(box.x0, w.x0)
                        and max(w.y0 - box.y1, box.y0 - w.y1) <= 0.6 * h):
                    group.add(j)
                    box |= w
                    grown = True
        used |= group
        ordered = sorted(group, key=lambda j: (lines[j][2].y0, lines[j][2].x0))
        out.append((" ".join(lines[j][0] for j in ordered), box * pp.derotation_matrix))
    return out


def find_fire(page, clip, mm_per_pt: Optional[float] = None, *, rows: Optional[Sequence[LegendRow]] = None,
              route_reach_pt: float = 28.0) -> Optional[FirePlan]:
    """The fire separation and exit route lines in ``clip``, in the styles the sheet's legend gives
    them, with the rating tags, exits and travel distances printed there. None when the legend
    names neither (an ordinary plan). Needs no scale (``mm_per_pt`` is not used): a travel distance
    is a length printed within ``route_reach_pt`` (10 mm on paper) of the route, so it can be found
    before the scale is set and kept out of the scale check."""
    pp = page.pdf_page
    drawings = pp.get_drawings()
    rows = read_legend(page, drawings) if rows is None else rows
    sep = next((r for r in rows if SEPARATION_LABEL.search(r.label)), None)
    egr = next((r for r in rows if EGRESS_LABEL.search(r.label) and r is not sep), None)
    if sep is None and egr is None:
        return None
    plan = FirePlan(separation=sep, egress=egr)
    view = shp_box(clip.x0, clip.y0, clip.x1, clip.y1) if clip is not None else None
    samples = [fitz.Rect(r.sample[0] - 1, r.sample[1] - 1, r.sample[2] + 1, r.sample[3] + 1) for r in rows]
    for d in drawings:
        target = (plan.separation_lines if sep is not None and sep.matches(d)
                  else plan.egress_lines if egr is not None and egr.matches(d) else None)
        if target is None:
            continue
        r = fitz.Rect(d["rect"])
        if any(s.contains(r) for s in samples):
            continue  # the legend's own sample
        for seg in _segments(d):
            if view is not None:
                seg = seg.intersection(view)
            if not seg.is_empty and seg.length > 0:
                target.extend(seg.geoms if hasattr(seg, "geoms") else [seg])

    plan.separation_lines = join_dashes(plan.separation_lines)
    plan.egress_lines = join_dashes(plan.egress_lines)

    def centre(r: fitz.Rect) -> XY:
        return ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)

    if sep is not None:
        plan.tags = [(t, centre(r)) for t, r in _text_groups(page, clip, RATING_TAG)]
    if egr is not None:
        plan.exits = [(t.upper(), centre(r)) for t, r, _ in _text_lines(page, clip) if EXIT_TEXT.match(t)]
        route = unary_union(plan.egress_lines) if plan.egress_lines else None
        reach = route_reach_pt
        for t, r in _text_groups(page, clip, re.compile(r"\d")):
            if route is not None and parse_dimension(t) and route.distance(shp_box(r.x0, r.y0, r.x1, r.y1)) <= reach:
                plan.distances.append((t, centre(r)))
        if route is not None and plan.distances:
            skip = [d for d in drawings if (sep is not None and sep.matches(d)) or egr.matches(d)]
            dots = start_dots(drawings, route, clip, skip=skip)
            plan.route_checks = route_checks(plan.egress_lines, dots, plan.distances, reach)
    return plan


DOT_PT = (6.0, 20.0)  # a start dot's size on paper
DOT_REACH_PT = 10.0   # its centre this near the route


def start_dots(drawings, route, clip=None, skip=()) -> List[XY]:
    """Centres of the small filled marks the route starts at: filled pieces (a dot drawn whole or as hatch
    strips) grouped where they touch, ``DOT_PT`` across and about as wide as high, centred within
    ``DOT_REACH_PT`` of the route."""
    skip_ids = {id(d) for d in skip}
    pieces = []
    for d in drawings:
        if d.get("fill") is None or id(d) in skip_ids:
            continue
        r = fitz.Rect(d["rect"])
        if r.width > DOT_PT[1] or r.height > DOT_PT[1] or (clip is not None and not clip.intersects(r)):
            continue
        if route.distance(shp_box(r.x0, r.y0, r.x1, r.y1)) <= DOT_REACH_PT:
            pieces.append(r)
    groups: List[fitz.Rect] = []
    for r in sorted(pieces, key=lambda q: (q.y0, q.x0)):
        hit = [g for g in groups if (g + (-1, -1, 1, 1)).intersects(r)]
        for g in hit:
            groups.remove(g)
        box = fitz.Rect(r)
        for g in hit:
            box |= g
        groups.append(box)
    out = []
    lo, hi = DOT_PT
    for g in groups:
        if lo <= g.width <= hi and lo <= g.height <= hi and max(g.width, g.height) <= 1.6 * min(g.width, g.height):
            c = ((g.x0 + g.x1) / 2, (g.y0 + g.y1) / 2)
            if route.distance(shp_point(c)) <= DOT_REACH_PT:
                out.append(c)
    return out


def _graph(lines: Sequence[LineString]):
    """The route as a graph: {node: {node: length}}, runs split where another run's end lies on them, ends
    within 1 pt joined."""
    def key(p):
        return (round(p[0], 1), round(p[1], 1))

    adj: dict = {}

    def edge(a, b, w):
        adj.setdefault(a, {})[b] = w
        adj.setdefault(b, {})[a] = w

    ends = [p for ln in lines for p in (ln.coords[0], ln.coords[-1])]
    for ln in lines:
        cuts = sorted({0.0, ln.length} | {ln.project(shp_point(p)) for p in ends if ln.distance(shp_point(p)) < 0.6})
        pts = [ln.interpolate(t).coords[0] for t in cuts]
        for p, q in zip(pts, pts[1:]):
            if math.dist(p, q) > 0.05:
                edge(key(p), key(q), math.dist(p, q))
    nodes = list(adj)
    for i, p in enumerate(nodes):
        for q in nodes[i + 1:]:
            if 0 < math.dist(p, q) < 1.0:
                edge(p, q, math.dist(p, q))
    return adj


def _walk(adj, start):
    """Shortest lengths and paths from ``start`` along the route."""
    dist, prev, q = {start: 0.0}, {start: None}, [(0.0, start)]
    while q:
        d, n = heapq.heappop(q)
        if d > dist[n]:
            continue
        for m, w in adj[n].items():
            if d + w < dist.get(m, 1e18):
                dist[m], prev[m] = d + w, n
                heapq.heappush(q, (d + w, m))
    paths = {}
    for n in dist:
        p, k = [], n
        while k is not None:
            p.append(k)
            k = prev[k]
        paths[n] = p[::-1]
    return dist, paths


def route_checks(lines: Sequence[LineString], dots: Sequence[XY], distances: Sequence[Tuple[str, XY]],
                 reach_pt: float = 28.0) -> List[Tuple[str, float, float]]:
    """(printed length, its mm, drawn length in pt) for each printed travel distance that belongs to one route
    end of a start dot: the route walked from the dot to every end; past the first junction each way is that end's
    branch, and a printed length belongs to the branch it is printed beside (within ``reach_pt``). A length as
    near another branch of another length is left out."""
    if not lines or not dots or not distances:
        return []
    adj = _graph(lines)
    if not adj:
        return []
    branches = []  # (branch line, drawn pt)
    for c in dots:
        start = min(adj, key=lambda n: math.dist(n, c))
        if math.dist(start, c) > DOT_REACH_PT:
            continue
        dist, paths = _walk(adj, start)
        for leaf in dist:
            if leaf == start or len(adj[leaf]) != 1:
                continue
            path = paths[leaf]
            j = next((i for i, n in enumerate(path[1:], 1) if len(adj[n]) >= 3), 0)
            part = path[j:] if len(path[j:]) >= 2 else path
            branches.append((LineString(part), dist[leaf]))
    out = []
    for text, xy in distances:
        mm = parse_dimension(text)
        if not mm or not branches:
            continue
        near = sorted((b.distance(shp_point(xy)), L) for b, L in branches)
        d0, L0 = near[0]
        if d0 > reach_pt:
            continue
        if any(d <= d0 + 2.0 and abs(L - L0) > 0.02 * L0 for d, L in near[1:]):
            continue  # printed between two branches of different lengths
        out.append((text, float(mm), round(L0, 2)))
    return out


def _polygons(g) -> List[Polygon]:
    if g is None or g.is_empty:
        return []
    return [p for p in (g.geoms if isinstance(g, MultiPolygon) else [g]) if isinstance(p, Polygon) and not p.is_empty]


def rated_walls(walls, lines: Sequence[LineString], mm_per_pt: float, reach_mm: float = 250.0) -> List[Polygon]:
    """The wall footprint within ``reach_mm`` of a fire separation line (dashes already joined)."""
    if not lines or walls is None or walls.is_empty:
        return []
    zone = unary_union([ln.buffer(reach_mm / mm_per_pt) for ln in lines])
    return _polygons(walls.intersection(zone))


def route_strips(lines: Sequence[LineString], mm_per_pt: float, width_mm: float = 300.0) -> List[Polygon]:
    """The exit route as a strip ``width_mm`` wide, to lay on the floor."""
    if not lines:
        return []
    return _polygons(unary_union([ln.buffer(width_mm / 2 / mm_per_pt) for ln in lines]))
