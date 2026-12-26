"""Rooms of a floor plan: the spaces the walls enclose, each with its tag (name, number) and area.

The walls, the doors' closed leaves (hinge to closed tip) and the glass close every opening; small
gaps left where wall pieces do not quite meet (line-pair walls at corners) are closed by a
morphological closing (``close_mm``: square and round together, ``close_gaps``; the corners the round one
curves are given back, so rooms stay square). Every enclosed piece of the
view that does not reach the view's edge and has at least ``min_m2`` is a room; the space outside the
building reaches the edge and is not one.

Names come from the room tags: text on a room-tag layer (``A-AREA-IDEN``, ``A-Anno-Rnam``,
``_Anno-Rm-Tag``, HPHA's ``A-NAMES-EXISTING``) inside the room, in reading order; the number is a tag that looks like one
(``2NU293``, ``14-224``, ``101``), also off the tag layers when it starts with a digit, holds a
letter or a dash and at least 3 digits (``2NU293`` often has no layer; ``2A1`` is equipment). Dimensions, door tags and notes are not names.
Areas are net floor areas, inside the walls, in m2.
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import fitz
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union
from shapely.strtree import STRtree

TAG_LAYERS = re.compile(r"AREA-?IDEN|R(?:OO)?M-?NA?ME?|RNAM|RM-?TAG|ROOM|RM-?NO|RM-?NUM|SPACE-?(?:IDEN|NAME|TAG)|"
                        r"(?:^|-)NAMES?(?:-|$)", re.I)  # HPHA: A-NAMES-EXISTING
NOT_NAMES = re.compile(r"DIM|TTLB|TB-|TITLE|BORDER|NOTE|SYMB|GRID|REV", re.I)
ROOM_NO = re.compile(r"^(?=.*\d{2})\d{0,3}[A-Z]{0,3}-?[A-Z]?\d{1,4}[A-Z]?$")
LETTER_NO = re.compile(r"^(?=(?:\D*\d){2})[A-Z]{1,3}[.\-]?\d{1,4}[A-Z]?(?:[.\- ][A-Z0-9]{1,4})+$")  # W3-405, W-100-S1, W2 305
OFF_TAG_NO = re.compile(r"^(?=(?:\D*\d){3})\d{1,3}(?:[A-Z]{1,3}-?|-[A-Z]?)\d{1,4}[A-Z]?$")  # 3+ digits: not 2A1


@dataclass
class Room:
    polygon: Polygon            # PDF points, as the walls
    area_m2: float
    perimeter_m: float
    name: str = ""
    number: str = ""
    tags: List[str] = field(default_factory=list)
    pressure: str = ""          # as printed on a sheet whose legend names pressurized rooms ("+10")

    @property
    def label(self) -> str:
        return " ".join(p for p in (self.name or "Room", self.number) if p)

    def summary(self) -> dict:
        return {"number": self.number, "name": self.name, "area_m2": round(self.area_m2, 2),
                "perimeter_m": round(self.perimeter_m, 2), "pressure": self.pressure}


def room_number_like(text: str, on_tag: bool) -> bool:
    """A room number: 2NU293, 14-224, W3-405 (W-100-S1); plain 101 only on a room-tag layer."""
    if on_tag:
        return bool(ROOM_NO.match(text) or LETTER_NO.match(text))
    return bool(OFF_TAG_NO.match(text))


def text_spans(page, clip: fitz.Rect):
    """(text, centre point in PDF points, layer) for every text span in the clip."""
    out = []
    for span in page.pdf_page.get_texttrace():
        text = "".join(chr(c[0]) for c in span["chars"]).strip()
        if not text:
            continue
        x0, y0, x1, y1 = span["bbox"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if clip.contains(fitz.Point(cx, cy)):
            out.append((text, (cx, cy), span.get("layer") or ""))
    return out


def _polys(geom) -> List[Polygon]:
    if geom.is_empty:
        return []
    return [g for g in getattr(geom, "geoms", [geom]) if isinstance(g, Polygon)]


TAG_REACH_PT = (40.0, 12.0)  # how far beside its number a room's name is printed, on paper (across, up or down)


def _shape(text: str) -> str:
    """A code's format: letters as A, digits as 9 ("W3-427A" -> "A9-999A")."""
    return re.sub(r"[A-Z]", "A", re.sub(r"[0-9]", "9", str(text).strip().upper()))


def _name_like(text: str) -> bool:
    """Words a room is called (ORDER ENTRY, ROOM w/ HOODS), not a code, a dimension or a note's number."""
    t = str(text).strip()
    return (len(re.findall(r"[A-Za-z]", t)) >= 3 and not re.search(r"\d", t) and len(t) <= 40
            and not room_number_like(t, False))


def close_gaps(solid, r: float):
    """``solid`` with every gap narrower than ``2 r`` closed: a square (mitred) closing and a round one together.
    The square one alone never seals a gap between two corners offset diagonally (a square slips past both): on
    HPHA-06806 Level 3 a closed door's line stopping 1 pt short of the wall's corner joined room and corridor."""
    if solid is None or solid.is_empty:
        return solid
    square = solid.buffer(r, join_style=2, mitre_limit=10).buffer(-r, join_style=2, mitre_limit=10)
    return unary_union([solid, square, solid.buffer(r).buffer(-r)])


def find_rooms(page, clip: fitz.Rect, mm_per_pt: float, walls, doors: Sequence = (), panes: Sequence = (),
               close_mm: float = 600.0, min_m2: float = 1.0, spans: Optional[list] = None) -> List[Room]:
    pt = 1.0 / mm_per_pt
    barriers = [walls] if walls is not None and not walls.is_empty else []
    barriers += [LineString([d.hinge, d.closed_tip]).buffer(25 * pt, cap_style=2) for d in doors]
    barriers += [p.buffer(15 * pt) for p in panes]
    if not barriers:
        return []
    solid = unary_union(barriers)
    r = close_mm / 2 * pt
    closed = close_gaps(solid, r)
    frame = box(clip.x0, clip.y0, clip.x1, clip.y1)
    edge = frame.exterior.buffer(1.0)
    area_scale = mm_per_pt ** 2 / 1e6
    spaces = _polys(frame.difference(closed))
    # the round closing also curves every room's corners; each such sliver touching one space is that space's
    # (a sliver touching two is the plug in a gap between them, and stays shut)
    square = solid.buffer(r, join_style=2, mitre_limit=10).buffer(-r, join_style=2, mitre_limit=10).union(solid)
    slivers = [s for s in _polys(closed.difference(square).intersection(frame)) if s.area > 0]
    if spaces and slivers:
        tree, eps = STRtree(spaces), 1.0 * pt  # 1 mm
        extra = {}
        for s in slivers:
            near = [int(i) for i in tree.query(s.buffer(eps)) if spaces[int(i)].distance(s) <= eps]
            if len(near) == 1:
                extra.setdefault(near[0], []).append(s)
        for i, parts in extra.items():
            merged = unary_union([spaces[i]] + parts).buffer(0)
            spaces[i] = max(_polys(merged), key=lambda g: g.area) if not isinstance(merged, Polygon) else merged
    pieces = [p for p in spaces if not p.intersects(edge) and p.area * area_scale >= min_m2]
    rooms = [Room(p, p.area * area_scale, p.exterior.length * mm_per_pt / 1000) for p in pieces]
    if not rooms:
        return rooms
    spans = text_spans(page, clip) if spans is None else spans
    tree = STRtree([rm.polygon for rm in rooms])
    found = {i: [] for i in range(len(rooms))}
    # the sheet's own room-tag codes give its number format: an off-layer code of that exact shape is a room number
    # too, and the name printed beside it its name (HPHA-06812: 61 of 69 numbers, "W3-342" beside "ORDER ENTRY", on
    # no layer). Two codes of one shape on the tag layers are needed; door tags ("W3-411C.1") have another shape
    shapes = {}
    for text, _, layer in spans:
        if TAG_LAYERS.search(layer) and not NOT_NAMES.search(layer) and room_number_like(text, True):
            shapes[_shape(text)] = shapes.get(_shape(text), 0) + 1
    learned = {k for k, n in shapes.items() if n >= 2}
    shaped, others = [], []

    def tag(text, cx, cy, number_like):
        for i in tree.query(Point(cx, cy), predicate="intersects"):
            found[int(i)].append((page.to_view(fitz.Point(cx, cy)), text, number_like))
    for text, (cx, cy), layer in spans:
        if NOT_NAMES.search(layer):
            continue
        on_tag = bool(TAG_LAYERS.search(layer))
        number_like = room_number_like(text, on_tag)
        if not (on_tag or number_like) and learned and _shape(text) in learned:
            number_like = True
            shaped.append((cx, cy))
        if not (on_tag or number_like):
            others.append((text, cx, cy))
            continue
        tag(text, cx, cy, number_like)
    for text, cx, cy in others:  # a name beside such a number: a tag is a fixed size on paper (HPHA: 19 pt off)
        if _name_like(text) and any(abs(cx - nx) <= TAG_REACH_PT[0] and abs(cy - ny) <= TAG_REACH_PT[1]
                                    for nx, ny in shaped):
            tag(text, cx, cy, False)
    for i, rm in enumerate(rooms):
        tags = sorted(found[i], key=lambda t: (round(t[0].y, 0), t[0].x))
        names, numbers = [], []
        for _, text, number_like in tags:
            (numbers if number_like else names).append(text)
        rm.name = " ".join(dict.fromkeys(names))
        rm.number = " / ".join(dict.fromkeys(numbers))
        rm.tags = [t for _, t, _ in tags]
    rooms.sort(key=lambda rm: (rm.number or "~", rm.name or "~", -rm.area_m2))
    return rooms


CORRIDOR = re.compile(r"^(?:CORR(?:IDOR)?\.?|HALL(?:WAY)?)(?:\s+\S+)?$", re.I)
LEGEND_WORDS = re.compile(r"^(?:ROOM|NAME|NUMBER|NO\.?|ROOM\s+(?:NAME|NUMBER|NO\.?)|NAME\s+NUMBER)$", re.I)
NAME_MAX_WORDS = 5
# a schedule's or a legend's rows are no tags: HPHA-06753's room schedule (G-ANNO-SCHD) lists a name beside each
# number 5 pt apart, and two rows read as one name ("Lobby Pharmacy EVS")
TABLE_LAYERS = re.compile(r"SCHD|SCHED|TABLE|LEGEND|LGND|KEY", re.I)


def printed_room_names(pdf_page) -> List[str]:
    """The room names a sheet's tags print, each once, in reading order (2026-12-22, learning/45). A room tag is a
    name with its number beside it (within ``TAG_REACH_PT``): a name on a room-tag layer, or beside an off-layer
    number of the sheet's own tag format (as ``find_rooms`` learns it), with a room number next to it. A name on
    two lines of one text size is one (HOSPITAL / MANAGERS OFFICE); five words at most. Left out: corridors, a
    legend's words (ROOM NUMBER), text in brackets. Needs CAD layers: a scan or a PDF without them names none.
    Checked on 286 layered sheets of 3 jobs before it was kept: names with no number beside them were legends,
    lists and fragments ("Number and Room", "Eleva")."""
    spans = []
    for s in pdf_page.get_texttrace():
        text = "".join(chr(c[0]) for c in s["chars"]).strip()
        if text:
            x0, y0, x1, y1 = s["bbox"]
            spans.append((text, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, max(y1 - y0, 1.0), s.get("layer") or ""))
    shapes = {}
    for text, _, _, _, _, layer in spans:
        if TAG_LAYERS.search(layer) and not NOT_NAMES.search(layer) and room_number_like(text, True):
            shapes[_shape(text)] = shapes.get(_shape(text), 0) + 1
    learned = {k for k, n in shapes.items() if n >= 2}
    numbers = []  # every room number printed: on a tag layer, off it in a room number's form or the sheet's own
    for text, cx, cy, _, _, layer in spans:
        if TABLE_LAYERS.search(layer):
            continue
        on_tag = bool(TAG_LAYERS.search(layer)) and not NOT_NAMES.search(layer)
        if room_number_like(text, on_tag) or (learned and _shape(text) in learned):
            numbers.append((cx, cy))
    off_numbers = [(cx, cy) for text, cx, cy, _, _, layer in spans
                   if learned and not TAG_LAYERS.search(layer) and _shape(text) in learned]

    def near(cx, cy, pts):
        return any(abs(cx - nx) <= TAG_REACH_PT[0] and abs(cy - ny) <= TAG_REACH_PT[1] for nx, ny in pts)
    lines = []
    for text, cx, cy, w, h, layer in spans:
        if (NOT_NAMES.search(layer) or TABLE_LAYERS.search(layer) or not _name_like(text)
                or "(" in text or ")" in text):
            continue
        if TAG_LAYERS.search(layer) or near(cx, cy, off_numbers):
            lines.append((text, cx, cy, w, h))
    lines.sort(key=lambda n: (n[2], n[1]))
    groups = []  # a name's second line: straight below its first, the same size, within 1.6 line heights
    for ln in lines:
        text, cx, cy, w, h = ln
        for g in groups:
            if len(g) == 1:
                _, gx, gy, gw, gh = g[0]
                if 0 < cy - gy <= 1.6 * max(h, gh) and abs(cx - gx) <= 0.6 * max(w, gw) and abs(h - gh) <= 0.15 * gh:
                    g.append(ln)
                    break
        else:
            groups.append([ln])
    groups.sort(key=lambda g: (round(g[0][2]), g[0][1]))
    out = []
    for g in groups:
        name = " ".join(t for t, *_ in g).strip()
        # a one-word name of under 5 letters is mostly half a tag whose lines differ in size (DARK / ROOM, PREP)
        if (not name or len(name.split()) > NAME_MAX_WORDS or CORRIDOR.match(name) or LEGEND_WORDS.match(name)
                or (" " not in name and len(re.sub(r"[^A-Za-z]", "", name)) < 5)
                or not any(near(cx, cy, numbers) for _, cx, cy, _, _ in g)):
            continue
        if name.upper() not in (o.upper() for o in out):
            out.append(name)
    return out


ROOM_COLORS = ["#f2d7a8", "#cfe3c4", "#c9dcef", "#ead0e2", "#f6e7a6", "#d6d0ef", "#f4c9b8", "#c6e6e0",
               "#e7dcc9", "#dde7b4"]


def room_rgba(i: int, alpha: int = 150):
    h = ROOM_COLORS[i % len(ROOM_COLORS)].lstrip("#")
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha]
