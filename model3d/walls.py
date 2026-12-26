"""Wall polygons from a vector floor plan.

Two sources, both read from wall layers (default: name matches ``WALL`` but not hatch /
pattern / tag layers):
- filled closed paths (poche): CAD exports often fill the wall body (UHN-000026
  ``A-WALL-EXTR-1``); each becomes a polygon as drawn. A fill on a wall's pattern or hatch
  layer counts too (HPHA-06806 ``A-WALL PATTERN``), its hatch lines do not.
- parallel line pairs: two parallel segments a wall thickness apart (50-600 mm once the
  scale is known) become the rectangle between them. The rectangle spans the longer line,
  clipped to the shorter one grown by the thickness, so L-corners close.
The union of both is the wall footprint. A PDF with no CAD layers at all (none of its drawings names one:
HPHA-06784..06791, VH-32644; GEN's list 42 layer names no line uses) gets its walls from its grey wall fill
instead (``unlayered_wall_fills``), and only then. Geometry stays in unrotated PDF points;
``to_mm`` converts with the calibration (y flipped so the plan is not mirrored in 3D).
"""

import collections
import math
import re
import statistics
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import fitz
from shapely import affinity
import shapely
from shapely.geometry import LineString, MultiPolygon, Polygon, box as shp_box
from shapely.ops import unary_union
from shapely.strtree import STRtree
from shapely.validation import make_valid

from page_source import Page

WALL_LAYERS = r"WALL"
NOT_WALL_LAYERS = r"PATT|HATCH|IDEN|TAG|ANNO|TEXT|DIM"
# a solid fill on a wall's pattern or hatch layer is the wall's body (poche): HPHA-06806 fills every wall on
# A-WALL PATTERN (681 fills on Level 3) and outlines it on A-WALL; its existing exterior walls are 630 mm thick,
# past what a line pair may be, so without the fills the facade had holes. The same layers' hatch *lines* stay
# out of the line pairs: 3 pt apart they look like thin walls
NOT_WALL_FILL_LAYERS = r"IDEN|TAG|ANNO|TEXT|DIM"


# The grey wall fill of a PDF without layers (2026-12-22, learning/45). Measured first on the 37 floor plans that
# had "no walls found" (none has a layer on any line): their walls are a solid neutral grey (0.6, 0.75, 0.79,
# 0.86), the heaviest lines are door swings, hatching and leaders (line weight was tried and dropped). Then
# checked on 10 views of PDFs that have layers, ignoring the layers: of the area this rule took, a median 99.4 %
# lies on the walls the layers give, and it found a median 98 % of them. What every wrong pick was, and the
# rule that now keeps it out:
#   a 0.9 grey (an area's shading on HPHA-06756 / 57 / 46 / 47)      -> lighter than UNLAYERED_GREY's 0.88
#   a band 1 m wide, a stair or a shaft's block                        -> UNLAYERED_THICK_MM: 50-1000 mm thick
#   a stair's treads (wall-thick strips, HPHA-06810)                   -> UNLAYERED_MIN_SPAN: a floor's walls span
#                                                                         a tenth of the view, a stair does not
# A wall piece's thickness is the largest circle inside it (shapely's maximum_inscribed_circle): area over
# half the outline doubled an L or a T junction's (HPHA-06787: pieces of 0.6-0.9 m that are 0.2-0.3 m walls).
UNLAYERED_GREY = (0.3, 0.88)      # a neutral grey, its channels within 0.03 of each other
UNLAYERED_THICK_MM = (50.0, 1000.0)
UNLAYERED_MIN_PIECES = 10
UNLAYERED_STRIP_SHARE = 0.8       # of a colour's pieces, wall-thick (HPHA-06787: 132 of 142; the rest are shafts)
UNLAYERED_MIN_SPAN = 0.1          # the largest group of its pieces (gaps up to 1 m joined), across the view
UNLAYERED_JOIN_MM = 500.0


def page_has_layers(page) -> bool:
    """Whether any drawing on the page names a CAD layer (optional content)."""
    return any(d.get("layer") for d in page.pdf_page.get_drawings())


def _neutral_grey(col) -> bool:
    return (col is not None and len(col) == 3 and max(col) - min(col) <= 0.03
            and UNLAYERED_GREY[0] <= sum(col) / 3 <= UNLAYERED_GREY[1])


def piece_thickness_pt(poly: Polygon) -> float:
    """A piece's thickness: the diameter of the largest circle inside it (an L or a T keeps its wall's)."""
    radius = shapely.maximum_inscribed_circle(poly, tolerance=max(poly.length / 2000.0, 0.01))
    return 2.0 * radius.length


def unlayered_wall_fills(page, clip: Optional[fitz.Rect], mm_per_pt: float):
    """``(colour, pieces, seen)``: the grey fill that draws a layer-less PDF's walls inside ``clip``, its pieces
    (PDF points, the wall-thick ones), and why each other grey was not it (``seen``: colour -> reason). The colour
    is the one whose wall-thick pieces cover the most area, among those with at least ``UNLAYERED_MIN_PIECES``
    pieces, ``UNLAYERED_STRIP_SHARE`` of them wall-thick and spanning ``UNLAYERED_MIN_SPAN`` of the view.
    ``(None, [], seen)`` when no grey qualifies."""
    area = clip if clip is not None else page.pdf_page.rect
    t_lo, t_hi = (x / mm_per_pt for x in UNLAYERED_THICK_MM)
    pieces, count = collections.defaultdict(list), collections.Counter()
    for d in page.pdf_page.get_drawings():
        col = d.get("fill")
        if not _neutral_grey(col) or not fitz.Rect(d["rect"]).intersects(area):
            continue
        poly = _path_polygon(d)
        if poly is None:
            continue
        key = tuple(round(float(x), 2) for x in col)
        for q in (poly.geoms if hasattr(poly, "geoms") else [poly]):
            if q.geom_type != "Polygon" or q.area <= 0:
                continue
            count[key] += 1
            if t_lo <= piece_thickness_pt(q) <= t_hi:
                pieces[key].append(q)
    seen, ok = {}, {}
    for key in count:
        got = pieces.get(key, [])
        if len(got) < UNLAYERED_MIN_PIECES or len(got) < UNLAYERED_STRIP_SHARE * count[key]:
            seen[key] = f"{len(got)} of {count[key]} pieces wall-thick"
            continue
        joined = unary_union([q.buffer(UNLAYERED_JOIN_MM / mm_per_pt) for q in got])
        big = max(getattr(joined, "geoms", [joined]), key=lambda g: g.area)
        x0, y0, x1, y1 = unary_union([q for q in got if q.intersects(big)]).bounds  # the pieces, not the join
        span = max((x1 - x0) / area.width, (y1 - y0) / area.height)
        if span < UNLAYERED_MIN_SPAN:
            seen[key] = f"its strips span {span:.0%} of the view (a stair or a symbol, not a floor's walls)"
            continue
        ok[key] = got
    if not ok:
        return None, [], seen
    key = max(ok, key=lambda k: sum(q.area for q in ok[k]))
    for k in ok:
        if k != key:
            seen[k] = "a grey with less wall area"
    return key, ok[key], seen


def pt_polys_to_mm(polys, view_matrix, mm_per_pt: float) -> List[Polygon]:
    """PDF-point polygons -> mm, turned to the sheet as it is read (page rotation applied), y up."""
    a, b, c, d, e, f = view_matrix
    out = []
    for p in polys:
        v = affinity.affine_transform(p, [a, c, b, d, e, f])
        v = affinity.scale(v, xfact=mm_per_pt, yfact=-mm_per_pt, origin=(0, 0))
        if v.is_valid:
            out.append(v)
            continue
        # a ring that touches itself (HPHA-06913: the scene failed whole, "side location conflict"): its polygons
        from shapely.validation import make_valid
        fixed = make_valid(v)
        parts = fixed.geoms if hasattr(fixed, "geoms") else [fixed]
        out.extend(g for g in parts if g.geom_type == "Polygon" and g.area > 0)
        out.extend(q for g in parts if g.geom_type == "MultiPolygon" for q in g.geoms)
    return out


@dataclass
class WallModel:
    footprint: object  # shapely (Multi)Polygon in unrotated PDF points
    mm_per_pt: Optional[float]
    clip: Optional[fitz.Rect]
    source_counts: dict = field(default_factory=dict)
    thickness_pt: List[float] = field(default_factory=list)
    view_matrix: Tuple[float, ...] = (1, 0, 0, 1, 0, 0)  # page.rotation_matrix as (a, b, c, d, e, f)

    @property
    def polygons(self) -> List[Polygon]:
        g = self.footprint
        if g is None or g.is_empty:
            return []
        return list(g.geoms) if isinstance(g, MultiPolygon) else [g]

    def to_mm(self) -> List[Polygon]:
        """Polygons in mm, turned to the sheet as it is read (page rotation applied), y up."""
        if not self.mm_per_pt:
            raise ValueError("no scale: calibrate first or pass mm_per_pt")
        return pt_polys_to_mm(self.polygons, self.view_matrix, self.mm_per_pt)

    def stats(self) -> dict:
        polys = self.polygons
        area_pt = sum(p.area for p in polys)
        t_pt = statistics.median(self.thickness_pt) if self.thickness_pt else None
        out = {"polygons": len(polys), "area_pt2": round(area_pt, 1),
               "median_thickness_pt": round(t_pt, 2) if t_pt else None, **self.source_counts}
        if self.mm_per_pt:
            s = self.mm_per_pt
            out["area_m2"] = round(area_pt * s * s / 1e6, 3)
            if t_pt:
                out["median_thickness_mm"] = round(t_pt * s, 1)
            if polys:
                # half the outline of thin strips is their length; area / median thickness counted a
                # thick outside wall several times over (122 m for 52 m on UHN-000026 view 2)
                out["wall_length_m_est"] = round(sum(p.length for p in polys) / 2 * s / 1000, 2)
        return out


def _core(q: Polygon) -> Polygon:
    """A long piece without its own thickness at each end (a line pair's corner padding)."""
    rect = q.minimum_rotated_rectangle
    if rect.geom_type != "Polygon":
        return q
    c = list(rect.exterior.coords)[:4]
    e = [((c[i][0] + c[(i + 1) % 4][0]) / 2, (c[i][1] + c[(i + 1) % 4][1]) / 2) for i in range(4)]
    side = [((c[(i + 1) % 4][0] - c[i][0]) ** 2 + (c[(i + 1) % 4][1] - c[i][1]) ** 2) ** 0.5 for i in range(4)]
    t, length = min(side), max(side)
    if t <= 0 or length <= 3 * t:
        return q
    # the centreline joins the midpoints of the two short sides
    a, b = (e[0], e[2]) if side[0] < side[1] else (e[1], e[3])
    dx, dy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    line = LineString([(a[0] + dx * t, a[1] + dy * t), (b[0] - dx * t, b[1] - dy * t)])
    return line.buffer(t / 2, cap_style=2).intersection(q)


def drop_pairs_across_fills(rects: Sequence[Polygon], fill, low: float = 0.05, high: float = 0.9):
    """Line-pair rectangles that only partly lie on the filled walls are left out; returns the ones
    kept and how many went.

    On a sheet that fills its walls, a real wall's two faces either bound a fill (all of it filled)
    or, for a wall drawn as lines only, nothing (none of it filled). A pair that is partly filled
    pairs a filled wall's face with some line beyond it: the floor in between became a solid block
    (UHN-000026 view 2: a washroom corner, a soiled-utility corner, a recess). The share is taken
    over the pair's core, without the padding a pair gets at each end to close corners."""
    if fill is None or fill.is_empty:
        return list(rects), 0
    kept = []
    for r in rects:
        core = _core(r)
        share = core.intersection(fill).area / core.area if core.area > 0 else 0.0
        if not low < share < high:
            kept.append(r)
    return kept, len(rects) - len(kept)


def _matcher(include: str, exclude: str):
    inc = re.compile(include, re.I) if include else None
    exc = re.compile(exclude, re.I) if exclude else None
    return lambda name: (inc is None or bool(inc.search(name or ""))) and not (exc and exc.search(name or ""))


def _path_polygon(path) -> Optional[Polygon]:
    pts: List[Tuple[float, float]] = []
    polys = []
    for item in path["items"]:
        kind = item[0]
        if kind == "re":
            r = item[1]
            polys.append(shp_box(r.x0, r.y0, r.x1, r.y1))
        elif kind == "qu":
            q = item[1]
            polys.append(Polygon([(q.ul.x, q.ul.y), (q.ur.x, q.ur.y), (q.lr.x, q.lr.y), (q.ll.x, q.ll.y)]))
        elif kind in ("l", "c"):
            a, b = item[1], item[-1]
            if not pts:
                pts.append((a.x, a.y))
            pts.append((b.x, b.y))
    if len(pts) >= 3:
        polys.append(Polygon(pts))
    good = []
    for p in polys:
        if not p.is_valid:
            p = make_valid(p)
        if p.area > 0.01:
            good.append(p)
    return unary_union(good) if good else None


def wall_segments(page: Page, clip: Optional[fitz.Rect], match) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    segs = []
    for path in page.pdf_page.get_drawings():
        if not match(path.get("layer") or ""):
            continue
        r = fitz.Rect(path["rect"])
        if clip is not None and not r.intersects(clip) and not (r.is_empty and clip.contains(r.tl)):
            continue
        for item in path["items"]:
            if item[0] == "l":
                segs.append(((item[1].x, item[1].y), (item[2].x, item[2].y)))
            elif item[0] == "re":
                q = item[1]
                c = [(q.x0, q.y0), (q.x1, q.y0), (q.x1, q.y1), (q.x0, q.y1)]
                segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
    return segs


def pair_rectangles(segs, t_min: float, t_max: float, min_len: float, angle_tol_deg: float = 2.0):
    """Rectangles between parallel segments ``t_min``..``t_max`` apart; also the gaps found."""
    lines = [LineString(s) for s in segs]
    keep = [i for i, l in enumerate(lines) if l.length >= min_len]
    lines_k = [lines[i] for i in keep]
    if not lines_k:
        return [], []
    tree = STRtree(lines_k)
    cos_tol = math.cos(math.radians(angle_tol_deg))
    rects, gaps = [], []
    for ii, li in enumerate(lines_k):
        (x1, y1), (x2, y2) = li.coords
        L = li.length
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux
        for jj in tree.query(li.buffer(t_max)):
            if jj <= ii:
                continue
            lj = lines_k[jj]
            (a1, b1), (a2, b2) = lj.coords
            Lj = lj.length
            if abs(((a2 - a1) * ux + (b2 - b1) * uy) / Lj) < cos_tol:
                continue
            d1 = (a1 - x1) * nx + (b1 - y1) * ny
            d2 = (a2 - x1) * nx + (b2 - y1) * ny
            off = (d1 + d2) / 2
            if not (t_min <= abs(off) <= t_max):
                continue
            ti = (0.0, L)
            tj = sorted(((a1 - x1) * ux + (b1 - y1) * uy, (a2 - x1) * ux + (b2 - y1) * uy))
            lo, hi = max(ti[0], tj[0]), min(ti[1], tj[1])
            if hi - lo < max(min_len, 0.3 * min(L, Lj)):
                continue
            t = abs(off)
            # span the longer line, clipped to the shorter grown by the thickness (closes L-corners)
            if L >= Lj:
                lo, hi = max(ti[0], tj[0] - t), min(ti[1], tj[1] + t)
            else:
                lo, hi = max(tj[0], ti[0] - t), min(tj[1], ti[1] + t)
            p = [(x1 + lo * ux, y1 + lo * uy), (x1 + hi * ux, y1 + hi * uy),
                 (x1 + hi * ux + off * nx, y1 + hi * uy + off * ny),
                 (x1 + lo * ux + off * nx, y1 + lo * uy + off * ny)]
            rects.append(Polygon(p))
            gaps.append(t)
    return rects, gaps


def build_walls(page: Page, clip_frac: Optional[Sequence[float]] = None, mm_per_pt: Optional[float] = None,
                layers: str = WALL_LAYERS, exclude: str = NOT_WALL_LAYERS,
                thickness_mm: Tuple[float, float] = (50.0, 600.0), use_fills: bool = True,
                use_pairs: bool = True, casework: Sequence = (), fill_exclude: Optional[str] = None) -> WallModel:
    """Wall footprint inside ``clip_frac`` (view fractions; None = whole page).

    ``casework``: counter and millwork blocks (PDF points). A wall piece whose core lies on one
    (80 % of it within 30 mm of the block) is the counter's own edge drawn on a wall layer, or
    that edge paired with the wall behind into a 0.6 m "wall": it is left out (the block is
    modelled as casework, 0.9 m high). The core is the piece without its own thickness at each
    end, the padding a line pair gets to meet its neighbours at corners. The wall a counter stands
    against lies beside the block, not on it, and stays."""
    clip = None
    if clip_frac is not None:
        v = fitz.Rect(*page.frac_to_view(clip_frac))
        clip = v * page.pdf_page.derotation_matrix
        clip.normalize()
    match = _matcher(layers, exclude)
    # fills: the same layers, but a wall pattern / hatch layer's fill counts (``NOT_WALL_FILL_LAYERS``); with an
    # ``exclude`` of the caller's own, fills follow it unless ``fill_exclude`` says otherwise
    if fill_exclude is None:
        fill_exclude = NOT_WALL_FILL_LAYERS if exclude == NOT_WALL_LAYERS else exclude
    fill_match = _matcher(layers, fill_exclude)
    if mm_per_pt:
        t_min, t_max = thickness_mm[0] / mm_per_pt, thickness_mm[1] / mm_per_pt
    else:
        t_min, t_max = 1.0, 20.0
    parts, counts = [], {"fill_polygons": 0, "line_pairs": 0}
    fills: List[Polygon] = []
    # a PDF without CAD layers: nothing matches a layer name; its walls are its grey wall fill (and only there)
    unlayered = bool(use_fills and mm_per_pt and layers == WALL_LAYERS and not page_has_layers(page))
    if unlayered:
        colour, fills, _ = unlayered_wall_fills(page, clip, mm_per_pt)
        if colour is not None:
            counts["fill_polygons"] = len(fills)
            counts["unlayered_fill"] = {"colour": list(colour), "pieces": len(fills)}
            parts += fills
    elif use_fills:
        for path in page.pdf_page.get_drawings():
            if path.get("fill") is None or not fill_match(path.get("layer") or ""):
                continue
            r = fitz.Rect(path["rect"])
            if clip is not None and not r.intersects(clip):
                continue
            poly = _path_polygon(path)
            if poly is not None:
                fills.append(poly)
                counts["fill_polygons"] += 1
        parts += fills
    thickness: List[float] = []
    if use_pairs:
        rects, gaps = pair_rectangles(wall_segments(page, clip, match), t_min, t_max, min_len=2 * t_min)
        counts["line_pairs"] = len(rects)
        if fills:
            kept, counts["pairs_across_fills"] = drop_pairs_across_fills(rects, unary_union(fills))
            keep_ids = {id(r) for r in kept}
            gaps = [g for r, g in zip(rects, gaps) if id(r) in keep_ids]
            rects = kept
        parts += rects
        thickness += gaps
    if casework and parts:
        zone = unary_union([c.buffer(30.0 / mm_per_pt if mm_per_pt else 1.5) for c in casework])

        def on_casework(q) -> bool:
            core = _core(q)
            return core.area > 0 and core.intersection(zone).area >= 0.8 * core.area

        kept = [q for q in parts if not on_casework(q)]
        counts["on_casework"] = len(parts) - len(kept)
        parts = kept
    fp = unary_union(parts) if parts else Polygon()
    if clip is not None and not fp.is_empty:
        fp = fp.intersection(shp_box(clip.x0, clip.y0, clip.x1, clip.y1))
    if not fp.is_empty:
        fp = fp.buffer(0)
        # drop slivers (hatch fragments, tick marks on wall layers)
        min_area = (t_min ** 2) * 2
        polys = [p for p in (fp.geoms if isinstance(fp, MultiPolygon) else [fp])
                 if isinstance(p, Polygon) and p.area >= min_area]
        fp = unary_union(polys) if polys else Polygon()
    m = page.pdf_page.rotation_matrix
    return WallModel(footprint=fp, mm_per_pt=mm_per_pt, clip=clip, source_counts=counts,
                     thickness_pt=thickness, view_matrix=(m.a, m.b, m.c, m.d, m.e, m.f))
