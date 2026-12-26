"""Every drawing view on a vector sheet, read from the PDF's own text and lines.

A view on these sheets is a frame of drawings with a title line under it (a bubble number and the
title) and a scale line under that ("SCALE: 1 : 50", "1:20", "NTS"). ``find_views`` finds each
scale line, takes the larger text just above it as the title, and the drawn rectangle just above
the title as the view's frame. ``classify_view`` names the kind from the title (and, for titles
that do not say, from whether the frame holds walls), so only floor plans are built in 3D.

All coordinates here are in the view space of ``page_source.Page`` (the sheet as it is read,
page rotation applied); ``region`` is in page fractions, as ``build_model --box`` takes it.
"""
import re
from dataclasses import asdict, dataclass
from typing import List, Optional

import fitz

from model3d.walls import NOT_WALL_LAYERS, WALL_LAYERS

SCALE_LINE = re.compile(r"^(?:SCALE\s*:?\s*)?(1\s*:\s*(\d{1,4})|N\.?\s*T\.?\s*S\.?|NOT TO SCALE)$", re.I)
# imperial: 1/4"=1'-0" (architectural, inches of paper to a foot) and 1"=20' (engineering, feet)
IMPERIAL = re.compile(r"""^(?:SCALE\s*:?\s*)?((?:(\d{1,2})\s+)?(\d{1,2})(?:\s*/\s*(\d{1,3}))?\s*"\s*=\s*"""
                      r"""(\d{1,3})\s*'\s*(?:-?\s*0\s*"?)?)$""", re.I)
QUOTES = str.maketrans({"\u2032": "'", "\u2019": "'", "\u2018": "'", "\u00b4": "'",
                        "\u2033": '"', "\u201d": '"', "\u201c": '"'})


def parse_scale(text: str):
    """(scale text, ratio) for a view's scale line, ratio None when not to scale; None when the
    line is not a scale. 1:50 -> 50; 1/4"=1'-0" -> 48; 1 1/2"=1'-0" -> 8; 1"=20' -> 240."""
    t = text.strip().translate(QUOTES)
    m = SCALE_LINE.match(t)
    if m:
        if m.group(2):
            return re.sub(r"\s+", "", m.group(1)), int(m.group(2))
        return m.group(1).upper().rstrip("."), None
    m = IMPERIAL.match(t)
    if not m:
        return None
    whole, num, den, feet = m.group(2), int(m.group(3)), m.group(4), int(m.group(5))
    inches = (int(whole) if whole else 0) + (num / int(den) if den else num)
    if not inches or not den and whole:
        return None
    ratio = round(12 * feet / inches)
    if not 1 <= ratio <= 2000:
        return None
    paper = (f"{whole} " if whole else "") + (f"{num}/{den}" if den else f"{num}")
    tail = re.sub(r"\s+", "", t[m.start(5):])
    return f'{paper}"={tail}', ratio
NUMBER = re.compile(r"^\d{1,3}[A-Z]?$")

_KINDS = (  # checked in order; the first match names the kind
    ("notes", re.compile(r"\b(NOTES?|LEGEND|SCHEDULE|LIST|ABBREVIATIONS?)\b")),
    ("ceiling_plan", re.compile(r"\bRCP\b|REFLECTED|CEILING PLAN")),
    ("elevation", re.compile(r"ELEVATION|SECTION|DETAIL|HEIGHTS|PARAPET|CLADDING|CONNECTION|FLASHING"
                             r"|\b(?:WINDOW|DOOR) (?:HEAD|SILL|JAMB)\b|\b(?:HEAD|SILL|JAMB) AT\b")),
    ("key_plan", re.compile(r"KEY ?PLAN|LOCATION PLAN|SITE PLAN|LOCATION MAP")),
    ("other", re.compile(r"DIAGRAM|RISER|WIRING|SCHEMATIC")),
)


@dataclass
class View:
    number: Optional[str]
    title: str
    kind: str
    scale_text: Optional[str]
    ratio: Optional[int]  # 50 for 1:50; None when not to scale
    region: Optional[List[float]]  # page fractions x0 y0 x1 y1 of the view; None if not found
    region_source: str = "frame"  # "frame", or "drawing above the title" for a view with no frame

    def summary(self) -> dict:
        return asdict(self)


DETAIL_RATIO = 12  # 1:12 (1" = 1'-0") or larger: a scale for details, not for a floor plan


def classify_view(title: str, has_walls: bool, ratio: Optional[int] = None) -> str:
    """floor_plan | ceiling_plan | elevation | key_plan | notes | other. A view whose title names no kind is a
    floor plan when it holds walls, but drawn at ``DETAIL_RATIO`` or larger without saying PLAN it is a detail
    (HPHA-06824's WINDOW VALANCE at 1 1/2" = 1'-0", built once wall-pattern fills gave its section walls)."""
    t = title.upper()
    if len(re.sub(r"[^A-Z]", "", t)) < 3:  # "N" of a north arrow, a grid letter: not a title
        return "other"
    for kind, pat in _KINDS:
        if pat.search(t):
            return kind
    if re.search(r"\bPLAN\b", t):
        return "floor_plan"
    if has_walls:
        return "elevation" if ratio and ratio <= DETAIL_RATIO else "floor_plan"
    return "other"


def _text_lines(page):
    out = []
    for block in page.pdf_page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip()
            if text:
                size = max(s["size"] for s in line["spans"])
                out.append((page.to_view(fitz.Rect(line["bbox"])), re.sub(r"\s+", " ", text), size))
    return out


def _frameless_region(page, trect, label, labels, boxes, lines, frames=()) -> Optional[fitz.Rect]:
    """The region of a view drawn with no frame: the drawing just above its title.

    The search band runs up from the title to the nearest long separator line or another view's
    title above it, and sideways to the nearest long separator lines (a title block's edge) or the
    next view's title or scale line on the same row, or another view's frame (``frames``: what is
    inside a frame belongs to that view). In it,
    drawing and text boxes closer than ``g`` (0.5 % of the sheet) to each other form clusters; the
    view is the clusters that touch the strip just above the title. None when nothing sits there or
    the result would take in another view's title."""
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union

    W, H = page.width, page.height
    g = 0.005 * max(W, H)
    hseps = [b for b in boxes if b.width >= 0.2 * W and b.height <= 3]
    vseps = [b for b in boxes if b.height >= 0.2 * H and b.width <= 3]
    cx = (trect.x0 + trect.x1) / 2
    # a divider a few points above the title underlines the title; the view is above it
    top = max([0.0] + [s.y1 for s in hseps if s.y1 <= trect.y0 - 3 * g and s.x0 <= cx <= s.x1]
              + [o.y1 + 2 for o in labels if o is not label and o.y1 <= trect.y0 - 5
                 and o.x0 < trect.x1 + 50 and o.x1 > trect.x0 - 50])
    left = max([0.0] + [s.x1 for s in vseps if s.x1 <= trect.x0 + 2 and s.y0 <= trect.y0 <= s.y1])
    right = min([W] + [s.x0 for s in vseps if s.x0 >= trect.x1 - 2 and s.y0 <= trect.y0 <= s.y1])
    # the views beside it on its row: its drawing ends before theirs begins (their title or scale line)
    row = [o for o in labels if o is not label and o.y0 < label.y1 + 20 and o.y1 > label.y0 - 20]
    # and a view titled beside it higher up (its label inside the band) holds its own drawing
    row += [o for o in labels if o is not label and o.y0 >= top and o.y1 <= trect.y0]
    # another view's frame beside it, reaching into the band's height
    row += [f for f in frames if f.y1 > top and f.y0 < trect.y0 and not f.contains(trect)]
    left = max([left] + [o.x1 + 2 for o in row if o.x1 <= label.x0 + 5])
    right = min([right] + [o.x0 - 2 for o in row if o.x0 >= label.x1 - 5])
    band = fitz.Rect(left, top, right, trect.y0)
    if band.width < 50 or band.height < 50:
        return None
    page_area = W * H
    content = [b for b in boxes if b.width * b.height < 0.3 * page_area
               and not (b.width >= 0.2 * W and b.height <= 3) and not (b.height >= 0.2 * H and b.width <= 3)]
    content += [r for r, _, _ in lines if not any(r.intersects(o) for o in labels)]
    content = [b for b in content if not any(f.contains(b) for f in frames)]
    # a straight line's box has no height (or width), and an empty Rect intersects nothing: pad it
    padded = [fitz.Rect(b.x0 - 0.5, b.y0 - 0.5, b.x1 + 0.5, b.y1 + 0.5) for b in content]
    inside = [b & band for b in padded if b.intersects(band)]
    if not inside:
        return None
    blobs = unary_union([sbox(b.x0 - g, b.y0 - g, b.x1 + g, b.y1 + g) for b in inside])
    seed = sbox(trect.x0 - g, trect.y0 - max(3 * g, 0.1 * band.height), trect.x1 + g, trect.y0)
    picked = [p for p in getattr(blobs, "geoms", [blobs]) if p.intersects(seed)]
    if not picked:
        return None
    x0, y0, x1, y1 = unary_union(picked).bounds
    region = fitz.Rect(max(band.x0, x0 + g / 2), max(band.y0, y0 + g / 2), min(band.x1, x1 - g / 2), min(band.y1, y1 - g / 2))
    if region.width < 50 or region.height < 50:
        return None
    if any(o is not label and region.intersects(o) for o in labels):
        return None
    return region


def find_views(page, *, wall_layers: str = WALL_LAYERS, not_wall_layers: str = NOT_WALL_LAYERS,
               min_frame_pt: float = 50.0) -> List[View]:
    """Every titled view on ``page`` (a vector ``page_source.Page``), in reading order."""
    lines = _text_lines(page)
    drawings = page.pdf_page.get_drawings()
    page_area = page.width * page.height
    frames, wall_rects, boxes = [], [], []
    inc, exc = re.compile(wall_layers, re.I), re.compile(not_wall_layers, re.I)
    for d in drawings:
        r = page.to_view(fitz.Rect(d["rect"]))
        layer = d.get("layer") or ""
        if inc.search(layer) and not exc.search(layer):
            wall_rects.append(r)
        if r.width >= min_frame_pt and r.height >= min_frame_pt and r.width * r.height < 0.6 * page_area:
            frames.append(r)
        boxes.append(r)

    found, seen = [], set()
    for lrect, ltext, lsize in lines:
        parsed = parse_scale(ltext)
        if not parsed:
            continue
        above = [(r, t, s) for r, t, s in lines
                 if lrect.y0 - 30 <= r.y1 <= lrect.y0 + 3 and lrect.x0 - 120 <= r.x0 <= lrect.x0 + 60
                 and s >= lsize + 2]
        titles = [a for a in above if not NUMBER.match(a[1]) and not parse_scale(a[1])]
        if not titles:
            continue
        trect, title, _ = max(titles, key=lambda a: (a[2], -abs(a[0].x0 - lrect.x0)))
        nums = [a for a in above if NUMBER.match(a[1])]
        number = min(nums, key=lambda a: abs(a[0].x0 - trect.x0))[1] if nums else None
        lead = re.match(r"^(\d{1,3}[A-Z]?)\s+(.+)$", title)
        if number is None and lead:  # bubble number read into the title line
            number, title = lead.group(1), lead.group(2)
        left = min([trect.x0] + [a[0].x0 for a in nums])
        # the frame ends just above the title and spans it; boxes and fills inside the view can end
        # there too, but only the frame is that large
        cands = [f for f in frames if trect.y0 - 60 <= f.y1 <= trect.y0 + 4
                 and f.x0 - 60 <= left and f.x1 >= trect.x1 - 5]
        frame = max(cands, key=lambda f: f.width * f.height) if cands else None
        if frame is not None:
            frame = _within_border(frame, fitz.Rect(trect) | lrect, frames, wall_rects)
        key = (number, title)
        if key in seen:
            continue
        seen.add(key)
        label = fitz.Rect(trect) | lrect
        for a in nums:
            label |= a[0]
        found.append((number, title, parsed, frame, trect, label))

    views = []
    labels = [f[5] for f in found]
    # every scale line marks a view, also one whose title was not read as one
    markers = labels + [r for r, t, _ in lines if parse_scale(t) and not any(r.intersects(l) for l in labels)]
    other_frames = [f[3] for f in found if f[3] is not None]
    for number, title, parsed, frame, trect, label in found:
        source = "frame"
        if frame is None:
            frame = _frameless_region(page, trect, label, markers, boxes, lines, other_frames)
            source = "drawing above the title"
        region = None
        if frame is not None:
            region = [max(0.0, min(1.0, v)) for v in page.view_to_frac((frame.x0, frame.y0, frame.x1, frame.y1))]
        has_walls = frame is not None and any(_touches(w, frame) for w in wall_rects)
        scale_text, ratio = parsed
        views.append(View(number=number, title=title, kind=classify_view(title, has_walls, parsed[1]),
                          scale_text=scale_text, ratio=ratio, region=region, region_source=source))
    if not views:
        one = _title_block_view(page, lines, wall_rects)
        if one is not None:
            views.append(one)
    views.sort(key=lambda v: (v.region[1] if v.region else 2.0, v.region[0] if v.region else 2.0))
    return views


def _bbox(rects) -> fitz.Rect:
    """The box round ``rects``, a straight line's included. PyMuPDF takes a rectangle with no width or no height for
    empty, and ``a | line`` leaves ``a`` as it was: HPHA-06816's Level 7 lost its west room, drawn in plain lines
    on A-WALL, from its frame and its model (2026-12-23, learning/49)."""
    return fitz.Rect(min(r.x0 for r in rects), min(r.y0 for r in rects), max(r.x1 for r in rects), max(r.y1 for r in rects))


def _touches(a: fitz.Rect, b: fitz.Rect) -> bool:
    """Whether ``a`` and ``b`` meet, a straight line's rectangle included (``intersects`` says no for those)."""
    return a.x0 <= b.x1 and b.x0 <= a.x1 and a.y0 <= b.y1 and b.y0 <= a.y1


def _within_border(frame: fitz.Rect, label: fitz.Rect, rects, walls=(), keep: float = 0.7) -> fitz.Rect:
    """``frame`` cut to the border drawn round the view and its title, where there is one that keeps most of it.
    HPHA-06806: Level 3's viewport reaches 41 pt above that border, into the band where Level 1's plan ends, and a
    corner of Level 1's walls was built in Level 3's model. The border is no hard edge for the view's own plan:
    Level 4's west facade stands 5 pt outside it, so the cut also keeps every wall drawing that reaches inside the
    border (a neighbour's never does). A border holding the title but cutting away more than ``1 - keep`` of the
    frame is something else (a cell of several views)."""
    area = frame.width * frame.height
    for b in sorted(rects, key=lambda r: r.width * r.height):
        if b == frame or not b.contains(label):
            continue
        inner = fitz.Rect(b.x0 + 2, b.y0 + 2, b.x1 - 2, b.y1 - 2)
        reach = fitz.Rect(b)
        for w in walls:
            if _touches(w, inner) and _touches(w, frame):   # a wall line too (``_bbox``)
                reach = _bbox([reach, fitz.Rect(max(w.x0, frame.x0), max(w.y0, frame.y0),
                                                min(w.x1, frame.x1), min(w.y1, frame.y1))])
        cut = frame & reach
        if not cut.is_empty and cut != frame and cut.width * cut.height >= keep * area:
            frame = cut
            area = frame.width * frame.height
    return frame


SCALE_LABEL = re.compile(r"^SCALE\s*:?\s*$", re.I)


def _title_block_view(page, lines, wall_rects) -> Optional[View]:
    """The one plan of a sheet that titles it only in its title block (HPHA-06812/15/16, the Level 3, 6 and 7
    floor plans: "LEVEL 3 FLOOR PLAN" with "SCALE:" over 1/8" = 1'-0"). Needs exactly one scale printed by a
    "SCALE" label and, near it, a title that names a kind of view on its own words (PLAN, ELEVATION...; not
    the project's or the firm's name). The region is the largest cluster of wall drawings (a key plan in the
    title block is a cluster of its own), wherever the title block is."""
    found = []
    for r, t, _ in lines:
        if not SCALE_LABEL.match(t):
            continue
        for r2, t2, _ in lines:  # the value beside the label or under it
            if (abs(r2.y0 - r.y0) < 3 and 0 <= r2.x0 - r.x1 < 80) or (0 <= r2.y0 - r.y1 < 12 and abs(r2.x0 - r.x0) < 60):
                parsed = parse_scale(t2)
                if parsed:
                    found.append((r | r2, parsed))
    if len({p for _, p in found}) != 1:
        return None
    srect, (scale_text, ratio) = found[0]
    near = [(r, t, size) for r, t, size in lines
            if classify_view(t, has_walls=False) != "other" and not parse_scale(t) and not SCALE_LABEL.match(t)
            and abs((r.x0 + r.x1) / 2 - (srect.x0 + srect.x1) / 2) < 300 and -250 < srect.y0 - r.y1 < 250]
    if not near:
        return None
    trect, title, tsize = max(near, key=lambda a: a[2])
    # a title on two or more lines ("LEVEL 3 REFLECTED" over "CEILING PLAN"): the lines of its size stacked with it
    stack = [(trect, title)]
    for step in (-1, 1):
        edge = trect
        while True:
            nxt = [(r, t) for r, t, size in lines if abs(size - tsize) < 0.5 and abs(r.x0 - edge.x0) < 6
                   and r != edge and ((step < 0 and -0.3 * tsize <= edge.y0 - r.y1 < 0.6 * tsize and r.y0 < edge.y0)
                                      or (step > 0 and -0.3 * tsize <= r.y0 - edge.y1 < 0.6 * tsize and r.y0 > edge.y0))]
            if not nxt:
                break
            edge = nxt[0][0]
            stack.append(nxt[0])
    stack.sort(key=lambda a: a[0].y0)
    title = " ".join(t for _, t in stack)
    trect = stack[0][0]
    for r, _ in stack[1:]:
        trect = trect | r
    cluster = _largest_cluster(wall_rects, gap=0.015 * max(page.width, page.height))
    if cluster is None or _touches(cluster, fitz.Rect(trect) | srect):
        return None
    pad = 0.01 * max(page.width, page.height)
    u = fitz.Rect(cluster.x0 - pad, cluster.y0 - pad, cluster.x1 + pad, cluster.y1 + pad)
    region = [max(0.0, min(1.0, v)) for v in page.view_to_frac((u.x0, u.y0, u.x1, u.y1))]
    return View(number=None, title=title, kind=classify_view(title, True, ratio), scale_text=scale_text, ratio=ratio,
                region=region, region_source="sheet title block")


def _largest_cluster(rects, gap: float) -> Optional[fitz.Rect]:
    """The bounding box of the group of ``rects`` with the most drawing (by extent: most wall drawings are single
    lines, whose rectangles have no area), rects within ``gap`` of each other being one group."""
    if not rects:
        return None
    from shapely.geometry import box as sbox
    from shapely.strtree import STRtree
    boxes = [sbox(r.x0, r.y0, r.x1, r.y1) for r in rects]
    tree = STRtree(boxes)
    parent = list(range(len(boxes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, b in enumerate(boxes):
        for j in tree.query(b.buffer(gap)):
            parent[root(int(j))] = root(i)
    groups = {}
    for i, r in enumerate(rects):
        groups.setdefault(root(i), []).append(r)
    best = max(groups.values(), key=lambda g: sum(r.width + r.height for r in g))
    return _bbox(best)
