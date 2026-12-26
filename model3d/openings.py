"""Doors, windows and fixture blocks, read from a vector plan's CAD layers.

All geometry is in unrotated PDF points, like ``model3d.walls``; ``clip`` is a ``fitz.Rect`` there
(None = the whole page). Sizes that decide what counts (door radius, glazing length, block area) are
given in millimetres and converted with ``mm_per_pt``.

* Doors: a door swing is drawn as a quarter circle on a DOOR layer, with the leaf drawn open along
  one radius. The arc gives the hinge (its centre) and the door width (its radius); the radius with
  a leaf drawn along it is the open position, the other is the closed position, across the opening.
* Windows: lines on GLAZ layers at least ``min_len_mm`` long become glass panes.
* Fixtures: drawings on fixture, casework, equipment and furniture layers are grouped into blocks
  (each group's smallest enclosing rectangle) of a typical height for their kind.
"""
import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import fitz
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box as shp_box
from shapely.ops import unary_union
from shapely.strtree import STRtree

DOOR_LAYERS = r"DOOR"
WALL_DOOR_LAYERS = r"WALL"  # doors drawn on wall layers, kept only with their leaf
GLAZING_LAYERS = r"GLAZ"
CURTAIN_PANEL_LAYERS = r"CURTAIN\s*(?:WALL\s*)?PANEL"  # Revit's "Curtain Panels": floor-to-ceiling glass
WINDOW_LAYERS = r"WINDOW"  # EX-WINDOW, A-WINDOW, Revit's "Windows" (their sills are left out with NOT_GLASS_LAYERS)
NOT_PLAN_LAYERS = r"CLNG|RCP|PATT|HATCH|ANNO|TEXT|IDEN|TAG|DIM|ELEV|DETL"
NOT_GLASS_LAYERS = NOT_PLAN_LAYERS + r"|SILL|FRAM"  # a window's sills and frame lines are not glass
# a note saying a thing is gone, and words that say something takes its place
REMOVAL_WORDS = r"\b(?:DISPOSED|REMOVED|DEMOLISHED|REMOVE|DEMOLISH)\b"
KEEP_WORDS = r"\b(?:NEW|INSTALL\w*|REPLAC\w*|REINSTALL\w*)\b"
FIXTURE_CATEGORIES = (  # name, layer pattern, block height in metres
    ("plumbing", r"PFIX|FIXT|PLMB", 0.85),
    ("casework", r"CASE|MILL", 0.90),
    ("equipment", r"EQPM|EQUIP", 1.20),
    ("furniture", r"FURN", 0.75),
)

XY = Tuple[float, float]


def _xy(p) -> XY:
    return (float(p.x), float(p.y))


def _sub(a: XY, b: XY) -> XY:
    return (a[0] - b[0], a[1] - b[1])


def _len(v: XY) -> float:
    return math.hypot(v[0], v[1])


def _unit(v: XY) -> XY:
    n = _len(v)
    return (v[0] / n, v[1] / n)


def _in_clip(d, clip) -> bool:
    if clip is None:
        return True
    r = fitz.Rect(d["rect"])  # a straight horizontal or vertical line has an empty rect, which meets nothing
    return fitz.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5).intersects(clip)


def _layers(page, pattern: str, exclude: str = "", clip=None):
    inc = re.compile(pattern, re.I)
    exc = re.compile(exclude, re.I) if exclude else None
    for d in page.pdf_page.get_drawings():
        layer = d.get("layer") or ""
        if inc.search(layer) and not (exc and exc.search(layer)) and _in_clip(d, clip):
            yield d


def _straight(item) -> List[LineString]:
    kind = item[0]
    if kind == "l":
        return [LineString([_xy(item[1]), _xy(item[2])])]
    if kind == "re":
        r = item[1]
        return [LineString(list(shp_box(r.x0, r.y0, r.x1, r.y1).exterior.coords))]
    if kind == "qu":
        q = item[1]
        return [LineString([_xy(q.ul), _xy(q.ur), _xy(q.lr), _xy(q.ll), _xy(q.ul)])]
    return []


def quarter_arc(p0: XY, p1: XY, p2: XY, p3: XY) -> Optional[Tuple[XY, float]]:
    """Centre and radius of a quarter circle drawn as a Bezier p0..p3, or None if it is not one.

    The centre is where the normals at both ends meet (a circle's radius is square to its tangent).
    """
    d0, d3 = _sub(p1, p0), _sub(p3, p2)
    if _len(d0) == 0 or _len(d3) == 0:
        return None
    n0, n3 = (-d0[1], d0[0]), (-d3[1], d3[0])
    det = -n0[0] * n3[1] + n3[0] * n0[1]
    if abs(det) < 1e-9:
        return None
    bx, by = p3[0] - p0[0], p3[1] - p0[1]
    s = (-bx * n3[1] + n3[0] * by) / det
    c = (p0[0] + s * n0[0], p0[1] + s * n0[1])
    r0, r3 = _len(_sub(p0, c)), _len(_sub(p3, c))
    if r0 == 0 or abs(r0 - r3) > 0.06 * max(r0, r3):
        return None
    v0, v3 = _unit(_sub(p0, c)), _unit(_sub(p3, c))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, v0[0] * v3[0] + v0[1] * v3[1]))))
    if not 75.0 <= angle <= 105.0:
        return None
    return c, (r0 + r3) / 2


def _fit_circle(pts: Sequence[XY]) -> Optional[Tuple[XY, float, List[float]]]:
    """The least-squares circle through ``pts``: centre, radius and the signed turn (radians) from
    each point to the next as seen from the centre; None when the points lie on a line.

    Solved about the points' own mean: on raw coordinates near (950, 1930) pt (a 48 x 36 in sheet) the sums
    reach 1e10 and a short arc's circle came out 5-10 % off (HPHA-06806 Level 3: 36 doors missed)."""
    n = len(pts)
    if n < 3:
        return None
    mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    # the circle through the points, least squares: x^2 + y^2 = 2ax + 2by + c (about the mean)
    sx = sy = sxx = syy = sxy = sz = sxz = syz = 0.0
    for px, py in pts:
        x, y = px - mx, py - my
        z = x * x + y * y
        sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y; sz += z; sxz += x * z; syz += y * z
    m = [[2 * sxx, 2 * sxy, sx], [2 * sxy, 2 * syy, sy], [2 * sx, 2 * sy, n]]
    v = [sxz, syz, sz]

    def det3(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det3(m)
    if abs(d) < 1e-9:
        return None  # the points lie on a line
    sol = []
    for k in range(3):  # Cramer's rule
        mk = [row[:] for row in m]
        for i in range(3):
            mk[i][k] = v[i]
        sol.append(det3(mk) / d)
    cx, cy, c = sol
    r2 = c + cx * cx + cy * cy
    if r2 <= 0:
        return None
    r = math.sqrt(r2)
    cx, cy = cx + mx, cy + my
    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in pts]
    return (cx, cy), r, [(b - a + math.pi) % (2 * math.pi) - math.pi for a, b in zip(angles, angles[1:])]


def _on_arc(pts: Sequence[XY], tol: float):
    """(centre, radius, turn in degrees) when ``pts`` lie on one circle within ``tol`` of its radius,
    in order around it; else None."""
    fit = _fit_circle(pts)
    if not fit:
        return None
    c, r, steps = fit
    if max(abs(math.dist(p, c) - r) for p in pts) > tol * r:
        return None
    if not (all(s > 0 for s in steps) or all(s < 0 for s in steps)):
        return None
    return c, r, abs(math.degrees(sum(steps)))


def polyline_arc(pts: Sequence[XY], tol: float = 0.03) -> Optional[Tuple[XY, float]]:
    """Centre and radius of a quarter circle drawn as straight segments, or None if it is not one.
    Some CAD exports flatten arcs: HPHA-06806 Level 3 draws each door swing as 18 segments, so no
    door was found there. Needs 6 or more segments whose corners all lie on one circle (within
    ``tol`` of its radius), in order around it, over 75-105 degrees."""
    if len(pts) < 7:
        return None
    on = _on_arc(pts, tol)
    if not on or not 75.0 <= on[2] <= 105.0:
        return None
    return on[0], on[1]


def joined_runs(segs: Sequence[Tuple[XY, XY]], eps: float = 0.05) -> Tuple[List[List[XY]], List[Tuple[XY, XY]]]:
    """Segments drawn as separate paths that meet end to end (within ``eps``), joined into polylines: ``(runs,
    left)``, the chains of two or more segments as point lists and the segments that join nothing. Only simple
    chains: where three or more meet, the chain stops. HPHA-06787 (a PDF without layers) draws each dash of a
    door swing as 4-6 segments, each its own path, so no swing was seen."""
    n = len(segs)
    if not n:
        return [], []
    cell = {}
    ends = [p for s in segs for p in s]
    key = lambda p: (round(p[0] / eps), round(p[1] / eps))
    for i, p in enumerate(ends):
        cell.setdefault(key(p), []).append(i)

    def touching(i):  # end indices within eps of end i, other segments only
        kx, ky = key(ends[i])
        out = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cell.get((kx + dx, ky + dy), ()):
                    if j // 2 != i // 2 and math.dist(ends[i], ends[j]) <= eps:
                        out.append(j)
        return out
    nb = [touching(i) for i in range(2 * n)]
    used = [False] * n
    runs, left = [], []
    for s in range(n):
        if used[s]:
            continue
        # walk back to a chain's start: an end touching no other or a branching one
        start, end_i = s, 2 * s
        seen = {s}
        while len(nb[end_i]) == 1 and nb[end_i][0] // 2 not in seen and len(nb[nb[end_i][0]]) == 1:
            j = nb[end_i][0]
            start, end_i = j // 2, (j ^ 1)
            seen.add(start)
        # walk forward from that end
        chain, cur, out_end = [start], start, end_i ^ 1
        used[start] = True
        while len(nb[out_end]) == 1 and len(nb[nb[out_end][0]]) == 1 and not used[nb[out_end][0] // 2]:
            j = nb[out_end][0]
            cur = j // 2
            used[cur] = True
            chain.append(cur)
            out_end = j ^ 1
        if len(chain) == 1:
            left.append(segs[start])
            continue
        pts = [ends[end_i]]
        e = end_i ^ 1
        pts.append(ends[e])
        for c in chain[1:]:
            a, b = ends[2 * c], ends[2 * c + 1]
            pts.append(b if math.dist(a, pts[-1]) <= eps else a)
        runs.append(pts)
    return runs, left


def dashed_arcs(pieces: Sequence[Tuple[XY, float, Sequence[XY]]], tol: float = 0.03,
                agree: float = 0.10) -> List[Tuple[XY, XY, XY, float]]:
    """Quarter circles drawn dashed: ``pieces`` are (centre, radius, points) of short curved pieces.
    Pieces whose own circles agree (centres and radii within ``agree`` of the radius) are linked; a
    linked set whose points together lie on one circle (within ``tol`` of its radius) over 75-105
    degrees is one swing. HPHA-06806 Level 4 draws each swing as two 27-degree dashes with a
    36-degree gap (nearly 12 pt), so no gap limit; the circle is checked on all the points at once.
    Returns (first end, last end, centre, radius), the ends set 90 degrees apart about the middle of
    what is drawn (a dash pattern can stop short at either end). Only 3 of Level 4's doors were found
    before."""
    n = len(pieces)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        ci, ri, pi = pieces[i]
        for j in range(i + 1, n):
            cj, rj, pj = pieces[j]
            if abs(ri - rj) <= agree * max(ri, rj) and math.dist(ci, cj) <= agree * max(ri, rj):
                parent[root(j)] = root(i)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(pieces[i])
    out = []
    for g in groups.values():
        if len(g) < 2:
            continue
        pts = [q for p in g for q in p[2]]
        fit = _fit_circle(pts)
        if not fit:
            continue
        (cx, cy), r, _ = fit
        if max(abs(math.dist(q, (cx, cy)) - r) for q in pts) > tol * r:
            continue
        ang = sorted(math.atan2(q[1] - cy, q[0] - cx) for q in pts)
        gaps = [(ang[(i + 1) % len(ang)] - a) % (2 * math.pi) for i, a in enumerate(ang)]
        i = max(range(len(gaps)), key=gaps.__getitem__)  # the open side of the circle
        start, span = ang[(i + 1) % len(ang)], 2 * math.pi - gaps[i]
        if not math.radians(75) <= span <= math.radians(105):
            continue
        mid = start + span / 2
        a0, a1 = mid - math.pi / 4, mid + math.pi / 4
        out.append(((cx + r * math.cos(a0), cy + r * math.sin(a0)), (cx + r * math.cos(a1), cy + r * math.sin(a1)), (cx, cy), r))
    return out


def _strip(a: XY, b: XY, width: float) -> Polygon:
    """A rectangle of ``width`` centred on the segment a-b."""
    u = _unit(_sub(b, a))
    n = (-u[1] * width / 2, u[0] * width / 2)
    return Polygon([(a[0] + n[0], a[1] + n[1]), (b[0] + n[0], b[1] + n[1]),
                    (b[0] - n[0], b[1] - n[1]), (a[0] - n[0], a[1] - n[1])])


@dataclass
class Door:
    hinge: XY
    open_tip: XY  # end of the leaf as drawn (open)
    closed_tip: XY  # where the leaf ends when closed: the far side of the opening
    radius_pt: float
    swing_mid: XY  # a point on the swing, to tell the room side from the wall side
    layer: str
    leaf_source: str  # "leaf" (a leaf is drawn along one radius), "walls", or "guess"

    def leaf(self, thickness_pt: float) -> Polygon:
        """The door leaf where it is drawn (open)."""
        return _strip(self.hinge, self.open_tip, thickness_pt)

    def lintel(self, depth_pt: float) -> Polygon:
        """The opening's footprint: hinge to closed tip, ``depth_pt`` into the wall (away from the swing)."""
        u = _unit(_sub(self.closed_tip, self.hinge))
        n = (-u[1], u[0])
        side = _sub(self.swing_mid, self.hinge)
        if side[0] * n[0] + side[1] * n[1] > 0:
            n = (-n[0], -n[1])
        h, c = self.hinge, self.closed_tip
        return Polygon([h, c, (c[0] + n[0] * depth_pt, c[1] + n[1] * depth_pt),
                        (h[0] + n[0] * depth_pt, h[1] + n[1] * depth_pt)])

    def summary(self, mm_per_pt: Optional[float] = None) -> dict:
        out = {"hinge": [round(v, 1) for v in self.hinge], "layer": self.layer, "leaf_source": self.leaf_source}
        if mm_per_pt:
            out["width_mm"] = round(self.radius_pt * mm_per_pt)
        return out


def find_doors(page, clip, mm_per_pt: float, *, layers: str = DOOR_LAYERS, wall_layers: str = WALL_DOOR_LAYERS,
               radius_mm: Tuple[float, float] = (600.0, 1500.0), pair_mm: Tuple[float, float] = (200.0, 600.0),
               pair_gap_mm: float = 60.0, walls=None, wide_mm: float = 1800.0) -> List[Door]:
    """Door swings inside ``clip``.

    * On ``layers`` (DOOR): every quarter circle of a door's radius (``radius_mm``); a wider one, up
      to ``wide_mm``, only with its leaf drawn (HPHA-06806 Level 4 draws 13 doors of 1.51-1.69 m).
    * A swing may be drawn as a curve, as straight segments or dashed; a dash whose partner is not
      drawn (hidden by a wall) counts only with its leaf, which then gives the open side.
    * On ``wall_layers``: the same, but only with its leaf drawn along one radius (some offices
      draw temporary doors, such as a hoarding's, on the wall layer; a curved wall has no leaf).
    * A smaller swing (``pair_mm``) only as the small leaf of an unequal pair: its closed tip meets a
      door's closed tip (within ``pair_gap_mm``), as a 1,225 + 300 mm double door draws it. A lone
      small swing is a cabinet or access door and stays out.

    ``walls`` (a footprint, optional) settles which end of a swing is the closed position when no
    leaf is drawn."""
    door_re = re.compile(layers, re.I)
    wall_re = re.compile(wall_layers, re.I) if wall_layers else None
    big_lo, big_hi = radius_mm[0] / mm_per_pt, radius_mm[1] / mm_per_pt
    small_lo, small_hi = pair_mm[0] / mm_per_pt, pair_mm[1] / mm_per_pt
    wide_hi = wide_mm / mm_per_pt
    arcs, lines = [], {}  # arcs: (first end, last end, (centre, radius), layer, key, on_door)
    pieces = {}  # (layer, key, on_door) -> short curved pieces of a door's radius (a swing drawn dashed)
    # (layer, key, on_door) -> paths of one short segment, joined end to end below (joined_runs): HPHA-06787 draws
    # a swing's dash as 2-3 segments of up to 4.75 pt (160 mm at 1:96). Shorter than 0.4 of a door's radius; a
    # leaf is a whole radius long
    loose = {}
    short = 0.4 * big_lo
    for d in page.pdf_page.get_drawings():
        layer = d.get("layer") or ""
        on_door = bool(door_re.search(layer))
        if not (on_door or (wall_re and wall_re.search(layer))) or not _in_clip(d, clip):
            continue
        key = "DOOR" if on_door else layer  # door layers share their leaves; a wall layer keeps its own
        its = d["items"]
        if len(its) == 1 and its[0][0] == "l" and _len(_sub(_xy(its[0][1]), _xy(its[0][2]))) < short:
            loose.setdefault((layer, key, on_door), []).append((_xy(its[0][1]), _xy(its[0][2])))
            continue
        chain, run = [], []  # a run of Bezier curves; a run of joined straight segments
        for item in d["items"] + [("end",)]:
            if item[0] == "l" and (not run or _len(_sub(_xy(run[-1][2]), _xy(item[1]))) < 0.05):
                run.append(item)
                continue
            if run:  # a swing flattened into straight segments, or plain lines (a leaf, a frame)
                pts = [_xy(run[0][1])] + [_xy(it[2]) for it in run]
                found = polyline_arc(pts)
                on = None if found or len(pts) < 4 else _on_arc(pts, 0.01)
                if found:
                    arcs.append((pts[0], pts[-1], found, layer, key, on_door))
                elif on and on[2] < 75.0 and 0.9 * small_lo <= on[1] <= 1.1 * wide_hi:
                    pieces.setdefault((layer, key, on_door), []).append((on[0], on[1], pts))
                else:
                    for it in run:
                        lines.setdefault(key, []).extend(_straight(it))
                run = []
            if item[0] == "l":
                run = [item]
                continue
            if item[0] == "c" and (not chain or _len(_sub(_xy(chain[-1][4]), _xy(item[1]))) < 0.05):
                chain.append(item)
                continue
            if chain:
                p0, p3 = _xy(chain[0][1]), _xy(chain[-1][4])
                arcs.append((p0, p3, quarter_arc(p0, _xy(chain[0][2]), _xy(chain[-1][3]), p3), layer, key, on_door))
                chain = []
            if item[0] == "c":
                chain = [item]
            elif item[0] != "end":
                lines.setdefault(key, []).extend(_straight(item))
    for (layer, key, on_door), segs in loose.items():
        runs, left = joined_runs(segs)
        for pts in runs:
            found = polyline_arc(pts)
            # a dash of 2 segments (3 points) is a piece too: pieces count only where several agree on one
            # circle over 75-105 degrees (dashed_arcs)
            on = None if found or len(pts) < 3 else _on_arc(pts, 0.01)
            if found:
                arcs.append((pts[0], pts[-1], found, layer, key, on_door))
            elif on and on[2] < 75.0 and 0.9 * small_lo <= on[1] <= 1.1 * wide_hi:
                pieces.setdefault((layer, key, on_door), []).append((on[0], on[1], pts))
            else:
                lines.setdefault(key, []).extend(LineString([a, b]) for a, b in zip(pts, pts[1:]))
        lines.setdefault(key, []).extend(LineString(s) for s in left)
    lone = []  # a dash whose partner is not drawn: (layer, key, on_door, centre, radius, points)
    for (layer, key, on_door), group in pieces.items():
        swings = dashed_arcs(group)
        for p0, p3, c, r in swings:
            arcs.append((p0, p3, (c, r), layer, key, on_door))
        for c, r, pts in group:
            if not any(math.dist(c, sc) <= 0.1 * sr and abs(r - sr) <= 0.1 * sr for _, _, sc, sr in swings):
                lone.append((layer, key, on_door, c, r, pts))
    trees = {k: (STRtree(v), v) for k, v in lines.items() if v}
    # a lone dash with its leaf: a straight line from the dash's centre, as long as its radius, is the
    # leaf drawn open; the dash lies on the side the door closes to
    for layer, key, on_door, c, r, pts in lone:
        leaf = None
        for ln in lines.get(key, []):
            cs = list(ln.coords)
            for a, b in zip(cs, cs[1:]):
                for h, t in ((a, b), (b, a)):
                    if math.dist(h, c) <= 0.12 * r and abs(math.dist(h, t) - r) <= 0.15 * r:
                        leaf = (h, t)
                        break
                if leaf:
                    break
            if leaf:
                break
        if not leaf:
            continue
        h, t = leaf
        rr = math.dist(h, t)
        la = math.atan2(t[1] - h[1], t[0] - h[0])
        mid = pts[len(pts) // 2]
        turn = (math.atan2(mid[1] - h[1], mid[0] - h[0]) - la + math.pi) % (2 * math.pi) - math.pi
        ca = la + (math.pi / 2 if turn > 0 else -math.pi / 2)
        arcs.append((t, (h[0] + rr * math.cos(ca), h[1] + rr * math.sin(ca)), (h, rr), layer, key, on_door))

    def near_line(key, pt) -> float:
        if key not in trees:
            return math.inf
        tree, geoms = trees[key]
        i = tree.nearest(Point(pt))
        return geoms[int(i)].distance(Point(pt)) if i is not None else math.inf

    doors: List[Door] = []
    small: List[Door] = []
    for p0, p3, found, layer, key, on_door in arcs:
        if not found:
            continue
        hinge, r = found
        is_big = big_lo <= r <= big_hi
        is_wide = big_hi < r <= wide_hi
        if not (is_big or is_wide or small_lo <= r <= small_hi):
            continue
        group = doors if (is_big or is_wide) else small
        if any(_len(_sub(hinge, o.hinge)) < 2 and abs(o.radius_pt - r) < 0.05 * r for o in group):
            continue  # the same swing drawn twice
        mid_dir = _unit(((p0[0] + p3[0]) / 2 - hinge[0], (p0[1] + p3[1]) / 2 - hinge[1]))
        swing_mid = (hinge[0] + mid_dir[0] * r, hinge[1] + mid_dir[1] * r)
        ends = [p0, p3]
        source, open_i = "guess", 1
        score = [near_line(key, ((hinge[0] + e[0]) / 2, (hinge[1] + e[1]) / 2)) for e in ends]
        if min(score) <= 0.15 * r and abs(score[0] - score[1]) > 0.05 * r:
            open_i, source = score.index(min(score)), "leaf"
        if (not on_door or is_wide) and source != "leaf":
            continue  # on a wall layer, or wider than a door usually is: only with its leaf drawn
        if source == "guess" and walls is not None and not walls.is_empty:
            near = [walls.distance(Point(e)) for e in ends]
            open_i, source = near.index(max(near)), "walls"
        group.append(Door(hinge=hinge, open_tip=ends[open_i], closed_tip=ends[1 - open_i], radius_pt=r,
                          swing_mid=swing_mid, layer=layer, leaf_source=source))
    gap = pair_gap_mm / mm_per_pt
    for d in small:
        for tip_i, tip in enumerate((d.closed_tip, d.open_tip)):
            if any(_len(_sub(tip, b.closed_tip)) <= gap for b in doors):
                if tip_i == 1:  # the leaf evidence picked the wrong end: the meeting end is the closed one
                    d.open_tip, d.closed_tip = d.closed_tip, d.open_tip
                d.leaf_source = "pair"
                doors.append(d)
                break
    return doors


def find_windows(page, clip, mm_per_pt: float, *, layers: str = GLAZING_LAYERS, exclude: str = NOT_GLASS_LAYERS,
                 min_len_mm: float = 300.0, pane_mm: float = 25.0) -> List[Polygon]:
    """Glass panes: glazing lines at least ``min_len_mm`` long, ``pane_mm`` thick, merged. Sill and
    frame layers (A-Glaz-Sill, A-GLAZ-FRAM) are left out: on UHN-000026 they made each window five
    sheets of glass, two of them across the wall at the jambs."""
    box = shp_box(clip.x0, clip.y0, clip.x1, clip.y1) if clip is not None else None
    min_len = min_len_mm / mm_per_pt
    parts = []
    for d in _layers(page, layers, exclude, clip):
        for item in d["items"]:
            for line in _straight(item):
                for a, b in zip(line.coords[:-1], line.coords[1:]):
                    seg = LineString([a, b])
                    if box is not None:
                        seg = seg.intersection(box)
                    if seg.is_empty or seg.length < min_len or seg.geom_type != "LineString":
                        continue
                    parts.append(seg.buffer(pane_mm / 2 / mm_per_pt, cap_style="flat"))
    merged = unary_union(parts) if parts else Polygon()
    polys = list(merged.geoms) if isinstance(merged, MultiPolygon) else [merged]
    return [p for p in polys if isinstance(p, Polygon) and not p.is_empty and p.area > 0]


def window_panes(page, clip, mm_per_pt: float, depth_pt: float, *, layers: str = WINDOW_LAYERS,
                 exclude: str = NOT_GLASS_LAYERS + r"|GLAZ", min_len_mm: float = 300.0,
                 pane_mm: float = 25.0) -> List[Polygon]:
    """Windows on window layers (EX-WINDOW, A-WINDOW, Revit's "Windows"), one pane each. Such a layer
    draws a window's frame faces and its glass as parallel lines within the wall's depth: they are merged
    into one slab (``depth_pt``, the wall thickness) and the pane runs down its middle; one line per face
    as glass made five sheets of a window on UHN-000026. HPHA-06806 Levels 1-2 draw every window this way
    and stop the wall at it: without them each room on the facade leaked out (Level 2: 40 rooms, 15 named;
    with them 61 and 36)."""
    box = shp_box(clip.x0, clip.y0, clip.x1, clip.y1) if clip is not None else None
    min_len = min_len_mm / mm_per_pt
    lines = []
    for d in _layers(page, layers, exclude, clip):
        for item in d["items"]:
            for line in _straight(item):
                for a, b in zip(line.coords[:-1], line.coords[1:]):
                    seg = LineString([a, b])
                    if box is not None:
                        seg = seg.intersection(box)
                    if not seg.is_empty and seg.geom_type == "LineString" and seg.length >= min_len:
                        lines.append(seg)
    if not lines:
        return []
    slabs = unary_union([ln.buffer(max(depth_pt, 1.0) / 2, cap_style="flat") for ln in lines])
    panes = []
    for slab in (slabs.geoms if isinstance(slabs, MultiPolygon) else [slabs]):
        if not isinstance(slab, Polygon) or slab.is_empty:
            continue
        c = list(slab.minimum_rotated_rectangle.exterior.coords)[:4]
        if len(c) < 4:
            continue
        e0, e1 = _len(_sub(c[1], c[0])), _len(_sub(c[2], c[1]))
        # the middle line along the long side: between the middles of the two short sides
        a, b = ((c[0], c[1]), (c[2], c[3])) if e0 < e1 else ((c[1], c[2]), (c[3], c[0]))
        mid = LineString([((a[0][0] + a[1][0]) / 2, (a[0][1] + a[1][1]) / 2), ((b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2)])
        if mid.length >= min_len:
            panes.append(mid.buffer(pane_mm / 2 / mm_per_pt, cap_style="flat"))
    return panes


def glass_runs(panes: Sequence[Polygon], mm_per_pt: float, join_mm: float = 150.0) -> int:
    """How many runs of glazing: pieces closer than ``join_mm`` (double glazing lines, pieces broken
    by mullions) count as one window or window wall."""
    if not panes:
        return 0
    merged = unary_union([p.buffer(join_mm / 2 / mm_per_pt) for p in panes])
    return len(merged.geoms) if isinstance(merged, MultiPolygon) else 1


def opening_cutter(pane: Polygon, depth_pt: float, walls=None, reach_pt: Optional[float] = None) -> Polygon:
    """The opening a glass pane needs in its wall: the pane's own length, widened by ``depth_pt`` to
    both sides (enough to go through the wall whichever face the glass sits on), not past its ends.

    ``walls`` (the footprint, optional): the cut also takes in the whole depth of the wall piece the
    pane sits in, up to ``reach_pt`` (default 4 x ``depth_pt``) each side, so glass near one face of
    a wall thicker than ``depth_pt`` still gets an opening right through it. Wall pieces the pane
    does not touch (another wall across a corridor) are left alone."""
    rect = pane.minimum_rotated_rectangle
    pts = list(rect.exterior.coords)[:4]
    e1, e2 = _sub(pts[1], pts[0]), _sub(pts[2], pts[1])
    u = _unit(e1 if _len(e1) >= _len(e2) else e2)
    n = (-u[1], u[0])
    o = pts[0]
    ts = [(q[0] - o[0]) * u[0] + (q[1] - o[1]) * u[1] for q in pts]
    ss = [(q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1] for q in pts]
    t0, t1, s0, s1 = min(ts), max(ts), min(ss) - depth_pt, max(ss) + depth_pt

    def strip(a: float, b: float) -> Polygon:
        return Polygon([(o[0] + u[0] * t + n[0] * s_, o[1] + u[1] * t + n[1] * s_)
                        for t, s_ in ((t0, a), (t1, a), (t1, b), (t0, b))])

    if walls is not None and not walls.is_empty:
        reach = reach_pt if reach_pt is not None else 4 * depth_pt
        near = strip(min(ss) - reach, max(ss) + reach).intersection(walls)
        for piece in (near.geoms if hasattr(near, "geoms") else [near]):
            if isinstance(piece, Polygon) and not piece.is_empty and piece.distance(pane) < 1e-6:
                side = [(q[0] - o[0]) * n[0] + (q[1] - o[1]) * n[1] for q in piece.exterior.coords]
                s0, s1 = min(s0, min(side)), max(s1, max(side))
    return strip(s0, s1)


@dataclass
class Block:
    category: str
    polygon: Polygon  # smallest enclosing rectangle of one group of drawings, in points
    height_m: float


@dataclass
class Note:
    """A note saying something was removed, and where its leader lines end (their arrow tips)."""
    text: str
    layer: str
    bbox: Tuple[float, float, float, float]
    tips: List[XY]


def _spans(page, clip):
    """(text, layer, rect, size) of each text span, in unrotated points."""
    out = []
    for s in page.pdf_page.get_texttrace():
        r = fitz.Rect(s["bbox"])
        if clip is not None and not r.intersects(clip):
            continue
        out.append(("".join(chr(c[0]) for c in s["chars"]).strip(), s.get("layer") or "", r, s.get("size") or 1.0))
    return out


def _layer_segments(page, layer: str, clip) -> List[Tuple[XY, XY]]:
    """Straight segments (curves by their chords) of every drawing on ``layer``."""
    segs = []
    for d in page.pdf_page.get_drawings():
        if (d.get("layer") or "") != layer or not _in_clip(d, clip):
            continue
        for item in d["items"]:
            if item[0] == "c":
                segs.append((_xy(item[1]), _xy(item[4])))
            for line in _straight(item):
                c = list(line.coords)
                segs += list(zip(c[:-1], c[1:]))
    return [(a, b) for a, b in segs if _len(_sub(a, b)) > 1e-6]


def _leader_tips(segs: List[Tuple[XY, XY]], near: Polygon, reach: float, arrow: float, eps: float = 0.5,
                 max_nodes: int = 400) -> List[XY]:
    """Where the leaders joined to the note (``near``, within ``reach``) end: the points farthest
    along each line from the note, and every point within ``arrow`` of one, since an arrowhead's
    triangle closes on the leader's tip and leaves its two back corners as the farthest points."""
    import heapq
    nodes: List[XY] = []
    cells: dict = {}

    def node(p: XY) -> int:
        cx, cy = round(p[0] / eps), round(p[1] / eps)
        for i in (cx - 1, cx, cx + 1):
            for j in (cy - 1, cy, cy + 1):
                for k in cells.get((i, j), ()):
                    if _len(_sub(nodes[k], p)) <= eps:
                        return k
        nodes.append(p)
        cells.setdefault((cx, cy), []).append(len(nodes) - 1)
        return len(nodes) - 1

    edges = {(min(a, b), max(a, b)) for a, b in ((node(p), node(q)) for p, q in segs) if a != b}
    adj: dict = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    dist = {k: 0.0 for k in adj if near.distance(Point(nodes[k])) <= reach}
    heap = [(0.0, k) for k in dist]
    while heap and len(dist) < max_nodes:  # distance along the lines from the note
        d, k = heapq.heappop(heap)
        if d > dist[k]:
            continue
        for m in adj[k]:
            dm = d + _len(_sub(nodes[k], nodes[m]))
            if dm < dist.get(m, math.inf):
                dist[m] = dm
                heapq.heappush(heap, (dm, m))
    away = [k for k in dist if near.distance(Point(nodes[k])) > 2 * reach]
    ends = [k for k in away if all(dist[k] >= dist.get(m, 0.0) for m in adj[k])]
    return [nodes[k] for k in away if any(_len(_sub(nodes[k], nodes[e])) <= arrow for e in ends)]


def find_removal_notes(page, clip, *, words: str = REMOVAL_WORDS, keep: str = KEEP_WORDS) -> List[Note]:
    """Notes in the view saying something was removed ("MILLWORK WAS DISPOSED"), with the tips of
    their leaders. A note is its text spans on one layer, lines close together; its leaders are
    lines on the same layer that start at the text. A note that also names a replacement ("REMOVE
    AND REPLACE", "NEW ...") is left out."""
    spans = _spans(page, clip)
    gone, stay = re.compile(words, re.I), re.compile(keep, re.I)
    notes: List[Note] = []
    used = set()
    seg_cache: dict = {}
    for i, (text, layer, rect, size) in enumerate(spans):
        if i in used or not gone.search(text):
            continue
        group, box = {i}, fitz.Rect(rect)
        grown = True
        while grown:  # the note's other lines: same layer, within a line's height
            grown = False
            for j, (_, lay_j, r_j, _) in enumerate(spans):
                if j not in group and lay_j == layer and fitz.Rect(box.x0 - size, box.y0 - size, box.x1 + size, box.y1 + size).intersects(r_j):
                    group.add(j)
                    box |= r_j
                    grown = True
        used |= group
        full = " ".join(spans[j][0] for j in sorted(group) if spans[j][0])
        if stay.search(full):
            continue
        if layer not in seg_cache:
            seg_cache[layer] = _layer_segments(page, layer, clip)
        near = shp_box(box.x0, box.y0, box.x1, box.y1)
        tips = _leader_tips(seg_cache[layer], near, reach=max(2.0, 0.8 * size), arrow=1.5 * size)
        notes.append(Note(text=full, layer=layer, bbox=(box.x0, box.y0, box.x1, box.y1), tips=tips))
    return notes


def removed_by_notes(blocks: Sequence[Block], notes: Sequence[Note], mm_per_pt: float,
                     tol_mm: float = 150.0) -> List[Tuple[Block, str]]:
    """The blocks a removal note's leader points at (its tip on or within ``tol_mm`` of the block;
    the nearest block when several are that close), with the note's text."""
    tol = tol_mm / mm_per_pt
    hit: dict = {}
    for note in notes:
        for tip in note.tips:
            p = Point(tip)
            near = [(b.polygon.distance(p), i) for i, b in enumerate(blocks)]
            near = [x for x in near if x[0] <= tol]
            if near:
                hit.setdefault(min(near)[1], note.text)
    return [(blocks[i], text) for i, text in sorted(hit.items())]


def find_fixtures(page, clip, mm_per_pt: float, *, categories: Sequence[Tuple[str, str, float]] = FIXTURE_CATEGORIES,
                  exclude: str = NOT_PLAN_LAYERS, area_m2: Tuple[float, float] = (0.05, 8.0),
                  min_side_mm: float = 100.0, gap_mm: float = 20.0) -> List[Block]:
    """Placeholder blocks for fixtures, casework, equipment and furniture. Drawings closer than
    ``gap_mm`` join one block; blocks outside ``area_m2`` (hatches, tiny marks) are dropped."""
    g = gap_mm / 2 / mm_per_pt
    m2_per_pt2 = mm_per_pt * mm_per_pt / 1e6
    blocks: List[Block] = []
    for name, pattern, height in categories:
        boxes = []
        for d in _layers(page, pattern, exclude, clip):
            r = fitz.Rect(d["rect"])
            if clip is not None:
                r = r & clip
            boxes.append(shp_box(r.x0, r.y0, r.x1, r.y1).buffer(g))
        if not boxes:
            continue
        merged = unary_union(boxes)
        for comp in (merged.geoms if isinstance(merged, MultiPolygon) else [merged]):
            core = comp.buffer(-g)
            if core.is_empty:
                continue
            rect = core.minimum_rotated_rectangle
            if not isinstance(rect, Polygon):
                continue
            xs = list(rect.exterior.coords)
            sides = [_len(_sub(xs[i + 1], xs[i])) for i in range(2)]
            if not area_m2[0] <= rect.area * m2_per_pt2 <= area_m2[1] or min(sides) * mm_per_pt < min_side_mm:
                continue
            blocks.append(Block(category=name, polygon=rect, height_m=height))
    return blocks
