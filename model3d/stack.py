"""Floors of one building stacked into one model, only where their placement is sure (2026-12-22, learning/46).

    vedde-agentic\\Scripts\\python.exe model3d\\stack.py ROOT [--levels LEVELS.json] [--out-name stacked_3d]

ROOT holds per-floor model folders as ``build_sheet`` writes them (``<SHEET>_view<N>_1-<scale>/3d/``, also in
sub-folders, as a run's 3D output does). Nothing in them is changed: the stacked models go in
``ROOT/stacked_3d/<BUILDING>/`` (model.glb, viewer.html, model.ifc, report.json) and ``ROOT/stacked_3d/
stack_report.json`` says for every floor why it was or was not placed. The user's rule (2026-12-22): its own
folder, without disturbing the current work.

A floor is placed only when both are sure:

* **its height**: the storey's elevation printed on the job's section sheets (``model3d/levels.py``, carried in
  the floor's ``report.json`` by ``build_sheet --levels``), Level 1 at 0;
* **its place**: its grid lines (lines on a GRID layer, each named by the label in its bubble) matched to the
  reference floor's by name, at least ``MIN_PER_AXIS`` each way, every one within ``MAX_MISFIT_M`` of the
  shift they agree on, all of them parallel. Two floors of one building are drawn at different places on
  their sheets (HPHA's Level 7 sits 780 x 450 pt from Level 3's), and often at different scales, so the
  grid is what ties them together.
* or, when the floor has no grid or too little of one, **its columns** (2026-12-23): structural columns stand
  at the same place on every floor. The column symbols on a COLUMN layer, carried into the floor's model plan,
  must land on the columns of the reference floor (or of a floor its grid placed): at least ``MIN_COLUMNS``
  of them within ``MAX_MISFIT_M``, at least ``COLUMN_SHARE`` of the floor's own, and ``COLUMN_MARGIN`` times
  as many as any other shift lands (a regular bay grid lands many one bay over: then the place is not sure).
  HPHA's Level 4 lands 45 of its 64 columns on Level 3's, the next-best shift 13 (learning/46). A grid that
  disagrees is a conflict: the columns do not overrule it.

* or, failing both, **its named stairs and elevators** (2026-12-23, learning/49): the walls around each shaft
  named alike on two floors ("STAIR E") registered alone; ``MIN_SHAFTS`` that agree within ``MAX_MISFIT_M`` place
  it. A room's centroid alone is not enough (0.4-1 m off on HPHA).

A floor placed by none of them, or whose grid does not agree, is listed, not guessed (plan (a), the user's
choice). Each placed floor's report row says the scale it fits the reference at (``fitted_scale``): 1.000 when
both are drawn to one scale; a floor off by more than ``SCALE_TOL`` is listed in ``scale_suspects`` (HPHA's
Level 7: its grid fits Level 3's only stretched by 2.9 %).

One plan per storey: floor plans whose title names a storey, not trade or demolition layouts; a whole-floor
plan before a partial one, then the one with the most grid lines, then one with columns, then the most wall. The reference floor is
the one with the most grid lines. Floors are grouped into buildings by their sheet's prefix (HPHA-06812 ->
HPHA); a building needs two placed floors. Each floor's walls rise to its own wall height (its storey height
when the level marks give it), so floors meet where the job prints both levels.
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OUT_NAME = "stacked_3d"
GRID_LAYERS = re.compile(r"GRID", re.I)
GRID_LABEL = re.compile(r"^(?:[A-Z]{1,2}(?:\.\d)?|\d{1,2}(?:\.\d)?)$")
MIN_LINE_PT = 150.0      # a grid line's drawn length (its dashes summed): longer than any bubble or tick
NEAR_PT = 12.0           # a grid line passes this close to the middle of its label
# a grid label is a view's when within this share of the view's size of its frame (and nearer it than any other
# view built from the page): HPHA's plans' own labels lie within 0-0.47 of it; a detail or a small plan on a sheet
# whose larger plan has the grid finds that grid 0.99-3.9 away (HPHA-06813's details, the IT closets, HPHA-06865),
# and took it at its own scale (x6, x4, x2: learning/49)
VIEW_REACH = 0.6

MIN_PER_AXIS = 2         # grid lines matched each way (a second one checks the first)
MAX_MISFIT_M = 0.15      # every matched line within this of the shift they agree on
PARALLEL = math.cos(math.radians(1.0))
COLUMN_LAYERS = re.compile(r"COLUMN|\b[AS]-COLS?\b", re.I)
COLUMN_SIDE_M = (0.15, 1.5)   # a column symbol's larger side at the floor's scale (HPHA's: 0.3-0.6 m)
COLUMN_NEAR_M = 2.0           # a column stands within this of the floor's walls (a sheet can hold several views)
COLUMN_SAME_M = 0.3           # paths whose centres are closer than this draw one column (outline, hatch, cross)
COLUMN_BIN_M = 0.1            # the shifts every pair of columns votes for, in bins this wide
MIN_COLUMNS = 8               # columns that must land on the placed floor's, each within MAX_MISFIT_M
COLUMN_SHARE = 0.5            # ... and at least this share of the floor's own columns
COLUMN_MARGIN = 2.0           # ... and this many times as many as any other shift (more than 2 x MAX_MISFIT_M away)
# a floor whose grid lines or columns fit the reference floor's only stretched or shrunk more than this: its scale is
# off (HPHA's Level 7: its grid fits Level 3's only stretched by 2.9 %; the sheets of Levels 3, 4 and 6 within 0.3 %)
SCALE_TOL = 0.01
# ... and only on an exact fit of uneven bays: every line within SCALE_RESIDUAL_M, the widest bay at least SCALE_UNEVEN
# times the narrowest. HPHA's MEP layouts fitted at 0.979 with one line (F) 0.28 m off and the rest exact: not a
# scale, and their doors are standard leaves as built. Evenly spaced lines fit at any scale (learning/49)
SCALE_RESIDUAL_M = 0.02
SCALE_UNEVEN = 1.1
# named stairs and elevators: the walls within SHAFT_REACH_M of the same-named shaft on two floors registered alone
# (``register.land``, SHAFT_PX pixels), at least SHAFT_LAND of them landing; MIN_SHAFTS that agree within
# MAX_MISFIT_M place a floor. HPHA's Level 4 (HPHA-06807): its four stairs agree within 0.1 m; Level 2's two do not
# (1.0 m apart), Level 1 names one (learning/49). A room's centroid alone was 0.4-1 m off (arXiv 2507.00552: 0.39 m)
SHAFT_NAME = re.compile(r"\b(STAIRS?|ELEV(?:ATOR)?|LIFT)\b\.?\s*#?\s*([A-Z]|[A-Z]?\d{1,2}[A-Z]?)\b", re.I)
SHAFT_REACH_M = 3.0
SHAFT_PX = 0.05
SHAFT_LAND = 0.5
MIN_SHAFTS = 2
TRADE = re.compile(r"DEMO|LIGHTING|POWER|HVAC|MECH|PLUMB|SPRINK|FIRE PROTECTION|RTLS|CEILING|\bRCP\b|FINISH|FURN|"
                   r"SIGNAGE|KEY PLAN|SLAB|ROOF|DUCT|ELECTRICAL|COMMUNICATION|SECURITY|EQUIPMENT|LAYOUT|RISER", re.I)
PARTIAL = re.compile(r"PARTIAL|\bPART\b|ENLARGED|WING|\bAREA\b|ZONE|PHASE", re.I)
GRADE_ORDER = {"High": 2, "Medium": 1, "Low": 0}


@dataclass
class Floor:
    folder: str                      # the model folder (holding 3d/)
    sheet: str
    view: str
    storey: str
    elevation_m: Optional[float]
    elevation_source: str
    grade: str
    report: dict
    walls: int = 0
    lines: Dict[str, Tuple[Tuple[float, float], float]] = field(default_factory=dict)  # label -> (normal, offset)
    columns: List[Tuple[float, float]] = field(default_factory=list)                   # column centres, model plan
    shafts: Dict[str, object] = field(default_factory=dict)        # "STAIR E" -> its room, model plan (metres)
    walls_m: object = None                                          # its walls in the model plan, when needed

    @property
    def d3(self) -> str:
        return os.path.join(self.folder, "3d")


def _prefix(sheet: str) -> str:
    m = re.match(r"^([A-Za-z]+)", sheet or "")
    return m.group(1).upper() if m else (sheet or "?")


def find_floors(root: str, out_name: str = OUT_NAME) -> List[Floor]:
    """Every built floor plan under ``root`` (a folder with ``3d/report.json``, ``model.glb`` and
    ``model_parts.json``), wherever it sits; the stacked folder itself is skipped."""
    floors = []
    for rep_path in glob.glob(os.path.join(root, "**", "3d", "report.json"), recursive=True):
        if f"{os.sep}{out_name}{os.sep}" in rep_path or "/" + out_name + "/" in rep_path.replace("\\", "/"):
            continue
        d3 = os.path.dirname(rep_path)
        if not (os.path.isfile(os.path.join(d3, "model.glb")) and os.path.isfile(os.path.join(d3, "model_parts.json"))):
            continue
        try:
            with open(rep_path, encoding="utf-8") as fh:
                rep = json.load(fh)
        except (OSError, ValueError):
            continue
        st = rep.get("storey") or {}
        view = (rep.get("view") or {}).get("title") or ""
        sheet = os.path.splitext(os.path.basename(rep.get("pdf") or ""))[0]
        floors.append(Floor(folder=os.path.dirname(d3), sheet=sheet, view=view, storey=st.get("name") or "",
                            elevation_m=st.get("elevation_m"), elevation_source=st.get("elevation_source") or "",
                            grade=(rep.get("quality") or {}).get("grade") or "", report=rep,
                            walls=int((rep.get("ifc") or {}).get("walls") or 0)))
    return sorted(floors, key=lambda f: f.folder)


def _to_model(frame: dict, x: float, y: float) -> Tuple[float, float]:
    """A page point -> the floor's model plan (metres, y up, the glb's origin taken off)."""
    a, b, c, d, e, f = frame["view_matrix"]
    s = frame["mm_per_pt"] / 1000.0
    ox, oy = frame["origin_m"]
    return (a * x + c * y + e) * s - ox, -(b * x + d * y + f) * s - oy


def _region_rect(page, region):
    """A view's region (fractions of the page as shown) as a rectangle in the page's own points."""
    import fitz
    x0, y0, x1, y1 = region
    W, H = page.rect.width, page.rect.height
    r = fitz.Rect(x0 * W, y0 * H, x1 * W, y1 * H) * page.derotation_matrix
    r.normalize()
    return r


def _distance(rect, x: float, y: float) -> float:
    return math.hypot(max(rect.x0 - x, 0.0, x - rect.x1), max(rect.y0 - y, 0.0, y - rect.y1))


def grid_lines(floor: Floor, other_regions: Sequence = ()) -> Dict[str, Tuple[Tuple[float, float], float]]:
    """{label: (unit normal, offset)}: each grid line of the floor's view in its model plan, named by the label
    in its bubble. A line is the GRID-layer segments (dashes summed) that run straight through the label, up or
    across the page, at least ``MIN_LINE_PT`` long; a label with none, or with lines both ways, is skipped.
    A label counts for the view only within ``VIEW_REACH`` of its frame and, among ``other_regions`` (the other
    views built from the same page), nearest it: HPHA-06844's basement and Level 1 layouts took its Level 3 layout's
    grid at half their scale, and HPHA-06813's details its plan's at a sixth (learning/49)."""
    import fitz
    rep = floor.report
    frame = rep.get("frame")
    pdf, page_no = rep.get("pdf"), int(rep.get("page") or 0)
    if not frame or not pdf or not os.path.isfile(pdf):
        return {}
    with fitz.open(pdf) as doc:
        page = doc[page_no]
        views = ([_region_rect(page, rep["region"])] + [_region_rect(page, r) for r in other_regions]
                 if rep.get("region") else None)
        reach = VIEW_REACH * max(views[0].width, views[0].height) if views else None
        labels = collections.defaultdict(list)
        for t in page.get_texttrace():
            if not GRID_LAYERS.search(t.get("layer") or ""):
                continue
            s = "".join(chr(c[0]) for c in t["chars"]).strip()
            if GRID_LABEL.match(s):
                x0, y0, x1, y1 = t["bbox"]
                if views:
                    d = [_distance(v, (x0 + x1) / 2, (y0 + y1) / 2) for v in views]
                    if d[0] > reach or min(d) < d[0]:   # far from this view, or nearer another one: not its label
                        continue
                labels[s].append(((x0 + x1) / 2, (y0 + y1) / 2))
        vert, horiz = [], []
        for path in page.get_drawings():
            if not GRID_LAYERS.search(path.get("layer") or ""):
                continue
            for item in path["items"]:
                if item[0] != "l":
                    continue
                p, q = item[1], item[2]
                if abs(p.x - q.x) < 0.5 and abs(p.y - q.y) > 0.5:
                    vert.append(((p.x + q.x) / 2, min(p.y, q.y), max(p.y, q.y)))
                elif abs(p.y - q.y) < 0.5 and abs(p.x - q.x) > 0.5:
                    horiz.append(((p.y + q.y) / 2, min(p.x, q.x), max(p.x, q.x)))
    out = {}
    for name, spots in labels.items():
        found = []
        for cx, cy in spots:
            v = [s for s in vert if abs(s[0] - cx) <= NEAR_PT]
            h = [s for s in horiz if abs(s[0] - cy) <= NEAR_PT]
            lv, lh = sum(s[2] - s[1] for s in v), sum(s[2] - s[1] for s in h)
            if lv >= MIN_LINE_PT and lh < MIN_LINE_PT:
                x = float(np.median([s[0] for s in v]))
                found.append((_to_model(frame, x, min(s[1] for s in v)), _to_model(frame, x, max(s[2] for s in v))))
            elif lh >= MIN_LINE_PT and lv < MIN_LINE_PT:
                y = float(np.median([s[0] for s in h]))
                found.append((_to_model(frame, min(s[1] for s in h), y), _to_model(frame, max(s[2] for s in h), y)))
        lines = []
        for p1, p2 in found:
            ux, uy = p2[0] - p1[0], p2[1] - p1[1]
            n = math.hypot(ux, uy)
            if n == 0:
                continue
            nx, ny = -uy / n, ux / n
            if abs(nx) >= abs(ny) and nx < 0 or abs(ny) > abs(nx) and ny < 0:
                nx, ny = -nx, -ny
            lines.append(((nx, ny), nx * p1[0] + ny * p1[1]))
        # one label, one line: bubbles at both ends agree; a label on two different lines is no name
        if lines and all(l[0][0] * lines[0][0][0] + l[0][1] * lines[0][0][1] > PARALLEL and
                         abs(l[1] - lines[0][1]) < 0.05 for l in lines):
            out[name] = lines[0]
    return out


def align(ref: Dict[str, tuple], other: Dict[str, tuple]) -> Tuple[Optional[Tuple[float, float]], dict]:
    """The shift (dx, dy) in metres that puts ``other``'s grid on ``ref``'s, with what it rests on; None and the
    reason when the grids do not agree for sure."""
    common = sorted(set(ref) & set(other))
    rows, rhs, axes = [], [], collections.Counter()
    for k in common:
        (n1, c1), (n2, c2) = ref[k], other[k]
        if n1[0] * n2[0] + n1[1] * n2[1] < PARALLEL:
            return None, {"why": f"grid line {k} turns between the floors", "labels": common, "conflict": True}
        rows.append(n1)
        rhs.append(c1 - c2)
        axes["x" if abs(n1[0]) >= abs(n1[1]) else "y"] += 1
    info = {"labels": common, "each_way": dict(axes)}
    if axes["x"] < MIN_PER_AXIS or axes["y"] < MIN_PER_AXIS:
        why = (f"{len(common)} grid line(s) in common ({axes['x']} up, {axes['y']} across); "
               f"{MIN_PER_AXIS} each way are needed") if common else "no grid line in common"
        return None, dict(info, why=why)
    A, b = np.array(rows), np.array(rhs)
    t, *_ = np.linalg.lstsq(A, b, rcond=None)
    misfit = float(np.max(np.abs(A @ t - b)))
    info["misfit_m"] = round(misfit, 3)
    if misfit > MAX_MISFIT_M:
        worst = common[int(np.argmax(np.abs(A @ t - b)))]
        return None, dict(info, conflict=True,
                          why=f"the grids do not agree: line {worst} is {misfit:.2f} m off the others' shift")
    return (float(t[0]), float(t[1])), info


def grid_scale(ref: Dict[str, tuple], other: Dict[str, tuple]) -> Dict[str, dict]:
    """``{"up" | "across": {scale, lines, residual_m, uneven}}``: the scale that fits ``other``'s grid lines onto
    ``ref``'s, each way with at least three lines in common: 1.000 when the two floors are drawn to one scale (grid
    bays are the same on every floor). ``uneven``: the reference's bays differ (``SCALE_UNEVEN``), so the fit shows
    which line is which; evenly spaced lines fit at any scale."""
    common = set(ref) & set(other)
    out = {}
    for axis in ("up", "across"):
        ks = sorted(k for k in common if (abs(ref[k][0][0]) >= abs(ref[k][0][1])) == (axis == "up"))
        a = np.array([other[k][1] for k in ks])
        b = np.array([ref[k][1] for k in ks])
        if len(ks) < 3 or np.ptp(a) < 1.0:
            continue
        s, t = np.polyfit(a, b, 1)
        gaps = np.diff(np.sort(b))
        out[axis] = {"scale": round(float(s), 4), "lines": len(ks),
                     "residual_m": round(float(np.max(np.abs(s * a + t - b))), 3),
                     "uneven": bool(gaps.min() > 0 and gaps.max() / gaps.min() >= SCALE_UNEVEN)}
    return out


def off_scale(v: dict) -> bool:
    """A grid fit (``grid_scale``) that says the floor is drawn at another scale: exact, uneven bays, more than
    ``SCALE_TOL`` from 1."""
    return (v["residual_m"] <= SCALE_RESIDUAL_M and v["uneven"] and v["scale"] > 0
            and abs(v["scale"] - 1.0) > SCALE_TOL)


def _off_scale(g: Dict[str, dict], ref: "Floor") -> str:
    """"; its 6 grid lines up fit Level 3's only when stretched by 2.9%: its scale is off" for an axis off by more
    than ``SCALE_TOL``, else ""."""
    for axis, v in g.items():
        if off_scale(v):
            how = "stretched" if v["scale"] > 1 else "shrunk"
            return (f"; its {v['lines']} grid lines {axis} fit {ref.storey}'s only when {how} by "
                    f"{abs(v['scale'] - 1) * 100:.1f}%: its scale is off")
    return ""


def column_points(floor: Floor) -> List[Tuple[float, float]]:
    """The centres of the structural columns of the floor's view, in its model plan (metres): paths on a COLUMN
    layer whose larger side is ``COLUMN_SIDE_M`` at the floor's scale, within ``COLUMN_NEAR_M`` of its walls;
    paths closer than ``COLUMN_SAME_M`` are one column."""
    import fitz
    from shapely import wkt
    from shapely.geometry import Point, box
    rep = floor.report
    frame = rep.get("frame")
    pdf, page_no = rep.get("pdf"), int(rep.get("page") or 0)
    parts = os.path.join(floor.d3, "model_parts.json")
    if not frame or not pdf or not os.path.isfile(pdf) or not os.path.isfile(parts):
        return []
    with open(parts, encoding="utf-8") as fh:
        walls = [wkt.loads(w) for w in json.load(fh).get("walls") or []]
    if not walls:
        return []
    b = np.array([w.bounds for w in walls if not w.is_empty])
    ox, oy = frame["origin_m"]   # the walls are in mm, before the model's origin is taken off
    near = box(b[:, 0].min() / 1000 - ox, b[:, 1].min() / 1000 - oy,
               b[:, 2].max() / 1000 - ox, b[:, 3].max() / 1000 - oy).buffer(COLUMN_NEAR_M)
    m_per_pt = frame["mm_per_pt"] / 1000.0
    pts: List[Tuple[float, float]] = []
    with fitz.open(pdf) as doc:
        for path in doc[page_no].get_drawings():
            if not COLUMN_LAYERS.search(path.get("layer") or ""):
                continue
            r = path["rect"]
            if not COLUMN_SIDE_M[0] <= max(r.width, r.height) * m_per_pt <= COLUMN_SIDE_M[1]:
                continue
            c = _to_model(frame, (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
            if near.contains(Point(c)) and all(math.hypot(c[0] - q[0], c[1] - q[1]) > COLUMN_SAME_M for q in pts):
                pts.append(c)
    return pts


def align_columns(ref: Sequence[Tuple[float, float]], other: Sequence[Tuple[float, float]]
                  ) -> Tuple[Optional[Tuple[float, float]], dict]:
    """The shift (dx, dy) in metres that lands ``other``'s columns on ``ref``'s, with what it rests on; None and
    the reason when it is not sure. Every pair of columns votes for the shift between them; the best-voted
    shifts are refined on the columns they land within ``MAX_MISFIT_M``."""
    info = {"of": len(other), "matched": 0}
    if len(other) < MIN_COLUMNS:
        return None, dict(info, why=f"{len(other)} columns drawn; {MIN_COLUMNS} are needed")
    if len(ref) < MIN_COLUMNS:
        return None, dict(info, why=f"the placed floor draws {len(ref)} columns; {MIN_COLUMNS} are needed")
    R, O = np.asarray(ref, dtype=float), np.asarray(other, dtype=float)
    votes = np.round((R[None, :, :] - O[:, None, :]).reshape(-1, 2) / COLUMN_BIN_M).astype(np.int64)
    keys, counts = np.unique(votes, axis=0, return_counts=True)
    found = []
    for k in keys[np.argsort(-counts, kind="stable")[:30]]:
        t = k * COLUMN_BIN_M
        for _ in range(5):
            dist = np.linalg.norm((O + t)[:, None, :] - R[None, :, :], axis=2)
            hit = dist.min(axis=1) <= MAX_MISFIT_M
            if not hit.any():
                break
            t_new = (R[dist.argmin(axis=1)[hit]] - O[hit]).mean(axis=0)
            if np.allclose(t_new, t, atol=1e-6):
                break
            t = t_new
        dist = np.linalg.norm((O + t)[:, None, :] - R[None, :, :], axis=2).min(axis=1)
        hit = dist <= MAX_MISFIT_M
        found.append((int(hit.sum()), -float(dist[hit].max()) if hit.any() else -math.inf, tuple(t)))
    found.sort(reverse=True)
    best, neg_misfit, t = found[0]
    nxt = max((n for n, _, u in found if math.hypot(u[0] - t[0], u[1] - t[1]) > 2 * MAX_MISFIT_M), default=0)
    info.update(matched=best, next=nxt, misfit_m=round(-neg_misfit, 3) if best else None)
    if best < MIN_COLUMNS:
        return None, dict(info, why=f"at most {best} of {len(other)} columns land on the placed floor's; "
                                    f"{MIN_COLUMNS} are needed")
    if best < COLUMN_SHARE * len(other):
        return None, dict(info, why=f"only {best} of {len(other)} columns land on the placed floor's; "
                                    f"{COLUMN_SHARE:.0%} are needed")
    if best < COLUMN_MARGIN * nxt:
        return None, dict(info, why=f"{best} of {len(other)} columns land at one shift, but another shift lands "
                                    f"{nxt}: the place is not sure")
    return (float(t[0]), float(t[1])), info


def _walls_model(floor: Floor):
    """The floor's walls in its model plan (metres, the glb's origin taken off), read once."""
    if floor.walls_m is None:
        from shapely import affinity, wkt
        from shapely.ops import unary_union
        with open(os.path.join(floor.d3, "model_parts.json"), encoding="utf-8") as fh:
            p = json.load(fh)
        ox, oy = p.get("origin_m") or (0.0, 0.0)
        g = unary_union([wkt.loads(w) for w in p.get("walls") or []])
        floor.walls_m = affinity.translate(affinity.scale(g, 0.001, 0.001, origin=(0, 0)), -ox, -oy)
    return floor.walls_m


def shaft_rooms(floor: Floor) -> Dict[str, object]:
    """``{"STAIR E": room, "ELEVATOR 3": room}``: the floor's rooms named as a stair or elevator with its letter or
    number (``SHAFT_NAME``, from the room's name), in its model plan; a name two rooms share is left out."""
    from shapely import affinity, wkt
    with open(os.path.join(floor.d3, "model_parts.json"), encoding="utf-8") as fh:
        p = json.load(fh)
    ox, oy = p.get("origin_m") or (0.0, 0.0)
    found = collections.defaultdict(list)
    for r in p.get("rooms") or []:
        m = SHAFT_NAME.search(str(r[2] or "")) if len(r) > 2 else None
        if m:
            kind = "STAIR" if m.group(1).upper().startswith("STAIR") else "ELEVATOR"
            room = affinity.translate(affinity.scale(wkt.loads(r[0]), 0.001, 0.001, origin=(0, 0)), -ox, -oy)
            found[f"{kind} {m.group(2).upper()}"].append(room)
    return {k: v[0] for k, v in found.items() if len(v) == 1}


def align_shafts(ref: Floor, other: Floor) -> Tuple[Optional[Tuple[float, float]], dict]:
    """The shift that puts ``other``'s named stairs and elevators on ``ref``'s, each registered by the walls around
    it alone; None and why when fewer than ``MIN_SHAFTS`` land or they do not agree within ``MAX_MISFIT_M``."""
    from shapely.geometry import box
    from model3d.register import land
    common = sorted(set(ref.shafts) & set(other.shafts))
    if len(common) < MIN_SHAFTS:
        what = f"{len(common)} named stair or elevator in common ({', '.join(common)})" if common else \
            "no named stair or elevator in common"
        return None, {"why": f"{what}; {MIN_SHAFTS} are needed", "names": common}
    wr, wo = _walls_model(ref), _walls_model(other)
    shifts = {}
    for name in common:
        near_r = wr.intersection(box(*ref.shafts[name].buffer(SHAFT_REACH_M).bounds))
        near_o = wo.intersection(box(*other.shafts[name].buffer(SHAFT_REACH_M).bounds))
        share, shift = land(near_o, near_r, px=SHAFT_PX)
        if shift is not None and share >= SHAFT_LAND:
            shifts[name] = np.array(shift)
    if len(shifts) < MIN_SHAFTS:
        return None, {"why": f"{len(shifts)} of the {len(common)} named stairs and elevators in common land on "
                             f"each other's walls; {MIN_SHAFTS} are needed", "names": common}
    mean = np.mean(list(shifts.values()), axis=0)
    misfit = max(float(np.linalg.norm(s - mean)) for s in shifts.values())
    if misfit > MAX_MISFIT_M:
        names = list(shifts)
        a, b = max(((x, y) for i, x in enumerate(names) for y in names[i + 1:]),
                   key=lambda p: float(np.linalg.norm(shifts[p[0]] - shifts[p[1]])))
        gap = float(np.linalg.norm(shifts[a] - shifts[b]))
        return None, {"why": f"the named stairs and elevators disagree: {a} and {b} are {gap:.2f} m apart",
                      "names": names}
    return (float(mean[0]), float(mean[1])), {"names": sorted(shifts), "misfit_m": round(misfit, 3)}


def fitted_scale(ref: Floor, f: Floor, shift: Tuple[float, float]) -> Optional[dict]:
    """``{scale, from}``: the scale ``f`` fits ``ref`` at, from their grid lines (three or more one way) or else
    their columns matched at ``shift``; None when neither can say."""
    g = grid_scale(ref.lines, f.lines)
    if g:
        n = sum(v["lines"] for v in g.values())
        return {"scale": round(float(np.mean([v["scale"] for v in g.values()])), 4), "from": f"{n} grid lines"}
    return column_scale(ref.columns, f.columns, shift)


def column_scale(ref_cols, cols, shift: Tuple[float, float]) -> Optional[dict]:
    """``{scale, from}``: the scale ``cols`` (moved by ``shift``) fit ``ref_cols`` at, on the columns that land
    within ``MAX_MISFIT_M``; None with fewer than ``MIN_COLUMNS`` landing."""
    if len(ref_cols) < MIN_COLUMNS or len(cols) < MIN_COLUMNS:
        return None
    R, O = np.asarray(ref_cols, dtype=float), np.asarray(cols, dtype=float) + np.asarray(shift)
    d = np.linalg.norm(O[:, None, :] - R[None, :, :], axis=2)
    hit = d.min(axis=1) <= MAX_MISFIT_M
    if hit.sum() < MIN_COLUMNS:
        return None
    A, B = O[hit] - O[hit].mean(axis=0), R[d.argmin(axis=1)[hit]]
    B = B - B.mean(axis=0)
    return {"scale": round(float((A * B).sum() / (A * A).sum()), 4), "from": f"{int(hit.sum())} columns"}


def place(f: Floor, anchors: Sequence[Tuple[Floor, Tuple[float, float]]], use_columns: bool = True
          ) -> Tuple[Optional[Tuple[float, float]], str]:
    """Where floor ``f`` goes, as (shift, how it was found), or (None, why not). ``anchors`` are the floors
    already placed with their shifts, the reference floor first: the grid is matched to the reference, the
    columns to the first anchor whose columns place it (its shift added)."""
    ref = anchors[0][0]
    why = "no grid line with its label on a GRID layer"
    if f.lines:
        shift, info = align(ref.lines, f.lines)
        if shift is not None:
            labels = info["labels"]
            return shift, (f"{len(labels)} grid lines matched ({', '.join(labels[:12])}"
                           f"{'...' if len(labels) > 12 else ''}), largest misfit {info['misfit_m'] * 1000:.0f} mm")
        why = f"{info['why']} (against {ref.storey}, {ref.sheet})" + _off_scale(grid_scale(ref.lines, f.lines), ref)
        if info.get("conflict"):
            return None, why
    if not use_columns:
        return None, why
    if len(f.columns) < MIN_COLUMNS:
        col_why = f"{len(f.columns)} columns drawn; {MIN_COLUMNS} are needed"
    else:
        col_why = None
        for a, (ax, ay) in anchors:
            if len(a.columns) < MIN_COLUMNS:
                continue
            shift, info = align_columns(a.columns, f.columns)
            if shift is not None:
                return (ax + shift[0], ay + shift[1]), (
                    f"{info['matched']} of {info['of']} columns land on {a.storey}'s ({a.sheet}) within "
                    f"{info['misfit_m'] * 1000:.0f} mm; another shift lands at most {info['next']}")
            col_why = col_why or f"{info['why']} (against {a.storey}, {a.sheet})"
        col_why = f"columns: {col_why or f'no placed floor draws {MIN_COLUMNS} columns'}"
    # the named stairs and elevators, each registered by the walls around it (learning/49)
    shaft_why = None
    if f.shafts:
        for a, (ax, ay) in anchors:
            if not a.shafts:
                continue
            shift, info = align_shafts(a, f)
            if shift is not None:
                return (ax + shift[0], ay + shift[1]), (
                    f"{len(info['names'])} named stairs and elevators agree ({', '.join(info['names'])}) on "
                    f"{a.storey}'s ({a.sheet}) within {info['misfit_m'] * 1000:.0f} mm")
            shaft_why = shaft_why or f"{info['why']} (against {a.storey}, {a.sheet})"
        shaft_why = f"named stairs and elevators: {shaft_why or 'no placed floor names its stairs or elevators'}"
    return None, "; ".join(x for x in (why, col_why, shaft_why) if x)


def _rank(f: Floor):
    return (0 if PARTIAL.search(f.view) else 1, len(f.lines), len(f.columns) >= MIN_COLUMNS, f.walls)


def choose(floors: Sequence[Floor]) -> Tuple[Dict[str, Floor], List[dict]]:
    """One floor per storey, and the others with why they were left."""
    left, by_storey = [], collections.defaultdict(list)
    for f in floors:
        if not f.storey:
            left.append({"sheet": f.sheet, "view": f.view, "why": "the view's title names no storey"})
        elif TRADE.search(f.view):
            left.append({"sheet": f.sheet, "view": f.view, "storey": f.storey, "why": "a trade or demolition layout"})
        else:
            by_storey[f.storey].append(f)
    chosen = {}
    for s, fs in by_storey.items():
        fs = sorted(fs, key=_rank, reverse=True)
        chosen[s] = fs[0]
        for f in fs[1:]:
            left.append({"sheet": f.sheet, "view": f.view, "storey": s,
                         "why": f"another plan of {s} was used ({fs[0].sheet}: {fs[0].view})"})
    return chosen, left


def _glb(placed: Sequence[Tuple[Floor, Tuple[float, float]]], path: str) -> List[str]:
    """The floors' glb parts in one scene, each floor a group node; returns the parts present."""
    import trimesh
    from model3d.export import Y_UP
    scene = trimesh.Scene()
    parts = []
    for i, (fl, (dx, dy)) in enumerate(placed):
        src = trimesh.load(os.path.join(fl.d3, "model.glb"), force="scene")
        move = np.eye(4)
        move[:3, 3] = Y_UP[:3, :3] @ np.array([dx, dy, fl.elevation_m])
        group = f"storey_{i}"
        scene.graph.update(frame_from=scene.graph.base_frame, frame_to=group, matrix=np.eye(4))
        for node in src.graph.nodes_geometry:
            T, gname = src.graph[node]
            g = src.geometry[gname].copy()
            g.apply_transform(move @ T)
            name = f"{node} - {fl.storey}"
            scene.add_geometry(g, node_name=name, geom_name=name, parent_node_name=group)
            if node not in parts:
                parts.append(node)
    data = scene.export(file_type="glb")
    with open(path, "wb") as fh:
        fh.write(data)
    return parts


def _parts(fl: Floor) -> dict:
    from shapely import wkt
    with open(os.path.join(fl.d3, "model_parts.json"), encoding="utf-8") as fh:
        p = json.load(fh)
    return {"walls_mm": [wkt.loads(w) for w in p["walls"]],
            "rooms": [(wkt.loads(r[0]), r[1], r[2], r[3]) for r in p["rooms"]],
            "doors": [dict(d, leaf=wkt.loads(d["leaf"])) for d in p["doors"]],
            "wall_height_m": p["wall_height_m"], "door_height_m": p["door_height_m"],
            "origin_m": tuple(p["origin_m"]), "source": p.get("source") or {}}


def read_floors(floors: Sequence[Floor]) -> None:
    """Each floor's grid lines, columns and named shafts, read from its sheet and model (in place)."""
    # the views built from one page (each model folder keeps its own copy of the PDF: by sheet and page)
    on_page = collections.defaultdict(list)
    for f in floors:
        on_page[(f.sheet, int(f.report.get("page") or 0))].append(f)
    for f in floors:
        others = [o.report.get("region") for o in on_page[(f.sheet, int(f.report.get("page") or 0))]
                  if o is not f and o.report.get("region")]
        try:
            f.lines = grid_lines(f, others)
        except Exception:  # noqa: BLE001 - a floor whose sheet cannot be read has no grid
            f.lines = {}
        try:
            f.columns = column_points(f)
        except Exception:  # noqa: BLE001 - nor columns
            f.columns = []
        try:
            f.shafts = shaft_rooms(f)
        except Exception:  # noqa: BLE001 - nor named stairs
            f.shafts = {}


def can_place(f: Floor) -> bool:
    """The floor has its height and something to place it by (grid lines, columns, named shafts)."""
    return f.elevation_m is not None and bool(f.lines or len(f.columns) >= MIN_COLUMNS or len(f.shafts) >= MIN_SHAFTS)


def reference(ready: Sequence[Floor]) -> Optional[Floor]:
    """The floor the others are placed on: the most grid lines, then columns, then wall."""
    return max(ready, key=lambda f: (len(f.lines), len(f.columns), f.walls)) if ready else None


def stack_building(name: str, floors: Sequence[Floor], out_dir: str) -> dict:
    """Place what can be placed of one building's floors; write the stacked model when two or more are."""
    read_floors(floors)
    chosen, left = choose(floors)
    report = {"building": name, "placed": [], "not_placed": left, "folder": None}
    ready = []
    for s, f in sorted(chosen.items(), key=lambda kv: (kv[1].elevation_m is None, kv[1].elevation_m or 0)):
        if f.elevation_m is None:
            report["not_placed"].append({"sheet": f.sheet, "view": f.view, "storey": s,
                                         "why": f"no printed elevation for {s} (the job's level marks)"})
        elif not f.lines and len(f.columns) < MIN_COLUMNS and len(f.shafts) < MIN_SHAFTS:
            named = (f"; {len(f.shafts)} named stair or elevator ({', '.join(sorted(f.shafts))}); {MIN_SHAFTS} are "
                     f"needed" if f.shafts else "")
            report["not_placed"].append({"sheet": f.sheet, "view": f.view, "storey": s,
                                         "why": f"no grid line with its label on a GRID layer; {len(f.columns)} "
                                                f"columns drawn; {MIN_COLUMNS} are needed{named}"})
        else:
            ready.append(f)
    if not ready:
        return report
    ref = reference(ready)
    # the grid first; then the columns, against the reference and the floors its grid placed
    anchors = [(ref, (0.0, 0.0))]
    placed = [(ref, (0.0, 0.0), "reference floor", "reference")]
    rest = []
    for f in ready:
        if f is ref:
            continue
        shift, how = place(f, anchors[:1], use_columns=False)
        if shift is None:
            rest.append(f)
        else:
            placed.append((f, shift, how, "grid"))
            anchors.append((f, shift))
    for f in rest:
        shift, how = place(f, anchors)
        if shift is None:
            report["not_placed"].append({"sheet": f.sheet, "view": f.view, "storey": f.storey, "why": how})
        else:
            placed.append((f, shift, how, "shafts" if "named stairs" in how else "columns"))
    placed.sort(key=lambda p: p[0].elevation_m)
    # the scale each floor fits the reference's at: 1.000 when drawn to one scale (learning/49)
    report["scale_suspects"] = []
    for f in [f for f in floors if f.storey and f.lines and f is not ref]:
        for axis, v in grid_scale(ref.lines, f.lines).items():
            # an exact fit of uneven bays (``off_scale``); labels that mean other lines do not fit at all (HPHA-06874:
            # 4.1 m), and one line off is not a scale (the MEP layouts' F)
            if off_scale(v):
                report["scale_suspects"].append({"storey": f.storey, "sheet": f.sheet, "view": f.view,
                                                 "scale": v["scale"], "from": f"{v['lines']} grid lines {axis}"})
    for f, (dx, dy), how, by in placed:
        fit = fitted_scale(ref, f, (dx, dy))
        if fit and abs(fit["scale"] - 1.0) > SCALE_TOL and not any(x["sheet"] == f.sheet and x["view"] == f.view
                                                                    for x in report["scale_suspects"]):
            report["scale_suspects"].append({"storey": f.storey, "sheet": f.sheet, "view": f.view, **fit})
        report["placed"].append({
            "storey": f.storey, "sheet": f.sheet, "view": f.view, "grade": f.grade,
            "folder": os.path.relpath(f.folder, os.path.dirname(out_dir)),
            "elevation_m": f.elevation_m, "elevation_source": f.elevation_source,
            "wall_height_m": f.report.get("height_m"), "wall_height_source": (f.report.get("heights") or {}).get("wall_source"),
            "offset_m": [round(dx, 3), round(dy, 3)], "placed_by": by, "placement": how,
            "scale_vs_reference": 1.0 if f is ref else (fit or {}).get("scale"),
            "scale_from": "the reference floor" if f is ref else (fit or {}).get("from")})
    if len(placed) < 2:
        report["why_no_model"] = "fewer than two floors placed for sure"
        return report
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    pairs = [(f, s) for f, s, _, _ in placed]
    parts = _glb(pairs, os.path.join(folder, "model.glb"))
    from model3d.ifc_export import write_building_ifc
    storeys = []
    for (f, (dx, dy), _, _), row in zip(placed, report["placed"]):
        p = _parts(f)
        storeys.append(dict(p, name=f.storey, elevation_m=f.elevation_m, offset_m=(dx, dy),
                            source=dict(p["source"], placement=row["placement"])))
    counts = write_building_ifc(os.path.join(folder, "model.ifc"), project=name, storeys=storeys, building=name,
                                building_source={"stacked": f"{len(placed)} floors placed by their " + " and ".join(
                                    w for k, w in (("grid", "grid lines"), ("columns", "columns"),
                                                   ("shafts", "named stairs and elevators"))
                                    if any(p[3] in (k, "reference") and (k != "grid" or p[0].lines) for p in placed))
                                    + ", at the elevations the job's section sheets print"})
    report["ifc"] = {"file": "model.ifc", **counts}
    try:
        from model3d.ifc_check import check_ifc, short
        report["ifc"]["ids"] = short(check_ifc(os.path.join(folder, "model.ifc")))
    except Exception as exc:  # noqa: BLE001 - ifctester missing: the file stands unchecked
        report["ifc"]["ids"] = {"error": f"{type(exc).__name__}: {exc}"}
    from model3d.export import write_viewer
    grade = min((f.grade for f, _, _, _ in placed if f.grade), key=lambda g: GRADE_ORDER.get(g, 1), default=None)
    reasons = [f"{r['storey']} ({r['sheet']}) at {r['elevation_source'].split(' (')[0]}: {r['placement']}; "
               f"walls {r['wall_height_m']:.2f} m high; graded {r['grade']}" for r in report["placed"]]
    reasons += [f"not placed: {r.get('storey') or r['sheet']} ({r['sheet']}): {r['why']}" for r in report["not_placed"]
                if r.get("storey")]
    floors_ui = [{"node": f"storey_{i}", "label": f"{f.storey} ({f.elevation_source.split(' (')[0].split(' ', 2)[-1]})"}
                 for i, (f, _) in enumerate(pairs)]
    write_viewer(os.path.join(folder, "model.glb"), os.path.join(folder, "viewer.html"), title=f"{name} stacked",
                 info={"sheet": f"{name}: {len(placed)} floors stacked",
                       "view": ", ".join(f.storey for f, _ in pairs), "floors": report["placed"]},
                 legend={p: None for p in parts}, quality={"grade": grade, "reasons": reasons} if grade else None,
                 floors=floors_ui)
    report["folder"] = os.path.relpath(folder, os.path.dirname(out_dir))
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1)
    return report


def stack_root(root: str, out_name: str = OUT_NAME, log=print) -> dict:
    """Every building under ``root`` stacked into ``root/<out_name>/``; returns and writes ``stack_report.json``.
    The per-floor folders are only read."""
    floors = find_floors(root, out_name)
    out_dir = os.path.join(root, out_name)
    groups = collections.defaultdict(list)
    for f in floors:
        groups[_prefix(f.sheet)].append(f)
    reports = [stack_building(name, fs, out_dir) for name, fs in sorted(groups.items())]
    summary = {"root": os.path.abspath(root), "floors_found": len(floors), "buildings": reports,
               "stacked": [r["folder"] for r in reports if r.get("folder")]}
    if floors:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "stack_report.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
    for r in reports:
        if r.get("folder"):
            log(f"stacked: {r['building']}: " + ", ".join(f"{p['storey']} ({p['sheet']})" for p in r["placed"])
                + f" -> {r['folder']}")
        elif r["placed"] or any(x.get("storey") for x in r["not_placed"]):
            log(f"not stacked: {r['building']}: {r.get('why_no_model') or 'no floor placed'}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the folder holding the per-floor model folders (drawings_2d_3d, a run's 3D output)")
    ap.add_argument("--out-name", default=OUT_NAME)
    args = ap.parse_args(argv)
    s = stack_root(args.root, args.out_name)
    for r in s["buildings"]:
        for p in r["placed"]:
            print(f"  {r['building']:8s} {p['storey']:10s} {p['sheet']:12s} +{p['elevation_m']:.3f} m  {p['placement']}")
        for p in r["not_placed"]:
            if p.get("storey"):
                print(f"  {r['building']:8s} {p['storey']:10s} {p['sheet']:12s} not placed: {p['why']}")
    print(f"{s['floors_found']} floor model(s); stacked: {', '.join(s['stacked']) or 'none'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
