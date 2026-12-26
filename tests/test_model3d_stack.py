"""Floors stacked into one building only where their place and height are sure (model3d/stack.py, learning/46)."""
import hashlib
import json
import os

import fitz
import pytest

from model3d.stack import align

ifcopenshell = pytest.importorskip("ifcopenshell")
S = 25.4 / 72 * 50 / 1000   # metres per point at 1:50

LEVELS = {"levels": {"Level 2": {"elevation_m": 3.5052, "printed": "+11' - 6\"", "marks": 12, "sheets": 2},
                     "Level 3": {"elevation_m": 7.0104, "printed": "+23' - 0\"", "marks": 16, "sheets": 5},
                     "Level 4": {"elevation_m": 10.5156, "printed": "+34' - 6\"", "marks": 18, "sheets": 6},
                     "Level 5": {"elevation_m": 14.0208, "printed": "+46' - 0\"", "marks": 20, "sheets": 6}},
          "dropped": {}}


def _dashes(page, p, q, oc):
    """A grid line as CAD draws it: dashes on a GRID layer."""
    (x0, y0), (x1, y1) = p, q
    n = int(max(abs(x1 - x0), abs(y1 - y0)) // 25)
    for i in range(n):
        a, b = i / n, (i + 0.8) / n
        page.draw_line(fitz.Point(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a),
                       fitz.Point(x0 + (x1 - x0) * b, y0 + (y1 - y0) * b), color=(0.4, 0.4, 0.4), width=0.3, oc=oc)


# nine structural columns, page points before ``shift``: placed unevenly, so only one shift lands them all
COLUMNS_PT = [(85, 85), (150, 95), (262, 80), (395, 90), (95, 205), (205, 175), (330, 215), (415, 195), (250, 135)]


def make_floor(path, title, shift=(0, 0), grid=True, wing=False, columns=False):
    """A 1:50 floor plan: one room (10 pt double-line walls) inside a framed, titled view; its grid (lines 1-3
    up, A-B across, labels in their bubbles) drawn where the building is. ``shift`` moves the whole drawing on
    the sheet (another sheet of the set); ``wing`` adds a room on the west, beyond grid line 1; ``columns``
    draws the nine columns (a 0.3 m square and its diagonal, two paths each) on a columns layer."""
    sx, sy = shift
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    wall = doc.add_ocg("A-WALL", on=True)
    anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    g_line, g_text = doc.add_ocg("S-GRID", on=True), doc.add_ocg("S-GRID-IDEN", on=True)
    if columns:
        col = doc.add_ocg("S-COLUMNS", on=True)
        half = 0.15 / S
        for x, y in COLUMNS_PT:
            page.draw_rect(fitz.Rect(x - half + sx, y - half + sy, x + half + sx, y + half + sy), color=(0, 0, 0),
                           fill=(0.6, 0.6, 0.6), width=0.3, oc=col)
            page.draw_line(fitz.Point(x - half + sx, y - half + sy), fitz.Point(x + half + sx, y + half + sy),
                           color=(0, 0, 0), width=0.3, oc=col)
    page.draw_rect(fitz.Rect(50 + sx, 50 + sy, 450 + sx, 250 + sy), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(60 + sx, 60 + sy, 440 + sx, 240 + sy), color=(0, 0, 0), width=1, oc=wall)
    if wing:
        page.draw_rect(fitz.Rect(10 + sx, 100 + sy, 50 + sx, 200 + sy), color=(0, 0, 0), width=1, oc=wall)
        page.draw_rect(fitz.Rect(20 + sx, 110 + sy, 50 + sx, 190 + sy), color=(0, 0, 0), width=1, oc=wall)
    if grid:
        for name, x in (("1", 55), ("2", 250), ("3", 445)):
            _dashes(page, (x + sx, 30 + sy), (x + sx, 262 + sy), g_line)
            page.insert_text(fitz.Point(x + sx - 2.5, 26 + sy), name, fontsize=7, oc=g_text)
        for name, y in (("A", 55), ("B", 245)):
            _dashes(page, (25 + sx, y + sy), (470 + sx, y + sy), g_line)
            page.insert_text(fitz.Point(14 + sx, y + sy + 2.5), name, fontsize=7, oc=g_text)
    page.draw_rect(fitz.Rect(2 + sx, 15 + sy, 480 + sx, 270 + sy), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(10 + sx, 288 + sy), "1", fontsize=14)
    page.insert_text(fitz.Point(32 + sx, 288 + sy), title, fontsize=14)
    page.insert_text(fitz.Point(32 + sx, 302 + sy), "SCALE: 1 : 50", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def _hashes(folder):
    out = {}
    for dp, _, files in os.walk(folder):
        for f in files:
            p = os.path.join(dp, f)
            out[os.path.relpath(p, folder)] = hashlib.sha1(open(p, "rb").read()).hexdigest()
    return out


@pytest.fixture
def built(tmp_path):
    from model3d.build_sheet import build_sheet
    root = tmp_path / "models"
    sheets = [make_floor(str(tmp_path / "T-202.pdf"), "LEVEL 2 FLOOR PLAN"),
              make_floor(str(tmp_path / "T-203.pdf"), "LEVEL 3 FLOOR PLAN", shift=(120, 70), wing=True),
              make_floor(str(tmp_path / "T-204.pdf"), "LEVEL 4 FLOOR PLAN", grid=False),
              make_floor(str(tmp_path / "T-213.pdf"), "LEVEL 3 LIGHTING LAYOUT")]
    for pdf in sheets:
        s = build_sheet(pdf, str(root), check=False, preview=False, levels=LEVELS)
        assert s["views"][0]["status"] == "built", s
    return root


def test_floors_are_stacked_in_their_own_folder_without_touching_the_floors(built):
    from model3d.stack import stack_root
    before = {d: _hashes(built / d) for d in os.listdir(built) if d != "stacked_3d"}
    summary = stack_root(str(built))
    after = {d: _hashes(built / d) for d in os.listdir(built) if d != "stacked_3d"}
    assert after == before                                    # the per-floor models are only read
    assert summary["stacked"] == [os.path.join("stacked_3d", "T")]
    folder = built / "stacked_3d" / "T"
    assert {"model.glb", "model.ifc", "viewer.html", "report.json"} <= set(os.listdir(folder))
    assert (built / "stacked_3d" / "stack_report.json").is_file()


def test_a_floor_is_placed_by_its_grid_at_its_printed_height(built):
    from model3d.stack import stack_root
    rep = stack_root(str(built))["buildings"][0]
    placed = {p["storey"]: p for p in rep["placed"]}
    assert list(placed) == ["Level 2", "Level 3"]
    assert placed["Level 2"]["elevation_m"] == pytest.approx(3.5052)
    assert placed["Level 3"]["elevation_m"] == pytest.approx(7.0104)
    # Level 3 is drawn 120 x 70 pt away on its sheet and its west wing starts 40 pt before grid line 1: its model
    # starts 40 pt further west, so the two models differ by 40 pt (0.706 m) east-west on the same grid
    ref = next(p for p in rep["placed"] if p["placement"] == "reference floor")
    other = next(p for p in rep["placed"] if p is not ref)
    assert abs(other["offset_m"][0]) == pytest.approx(40 * S, abs=0.01)
    assert other["offset_m"][1] == pytest.approx(0, abs=0.01)
    assert (other["offset_m"][0] > 0) == (ref["storey"] == "Level 3")
    assert "5 grid lines matched (1, 2, 3, A, B)" in other["placement"]
    why = {p.get("storey"): p["why"] for p in rep["not_placed"]}
    assert "no grid line" in why["Level 4"]
    assert "trade or demolition" in next(p["why"] for p in rep["not_placed"] if p["sheet"] == "T-213")


def test_the_stacked_ifc_has_each_storey_at_its_elevation_and_meets_our_ids(built):
    import ifcopenshell.geom
    import ifcopenshell.util.element as ue
    from model3d.stack import stack_root
    rep = stack_root(str(built))["buildings"][0]
    assert rep["ifc"]["storeys"] == 2 and rep["ifc"]["ids"] == {"met": 6, "of": 6, "failed": []}
    f = ifcopenshell.open(str(built / "stacked_3d" / "T" / "model.ifc"))
    assert {s.Name: round(s.Elevation, 4) for s in f.by_type("IfcBuildingStorey")} == {"Level 2": 3.5052, "Level 3": 7.0104}
    st = ifcopenshell.geom.settings()
    st.set("use-world-coords", True)
    lo = {}
    for w in f.by_type("IfcWall"):
        v = ifcopenshell.geom.create_shape(st, w).geometry.verts
        name = ue.get_container(w).Name
        lo[name] = min(lo.get(name, 1e9), min(v[2::3]))
    assert lo["Level 2"] == pytest.approx(3.5052, abs=1e-3) and lo["Level 3"] == pytest.approx(7.0104, abs=1e-3)


def test_the_stacked_viewer_turns_each_floor_on_and_off(built):
    import trimesh
    from model3d.stack import stack_root
    stack_root(str(built))
    folder = built / "stacked_3d" / "T"
    html = (folder / "viewer.html").read_text(encoding="utf-8")
    assert '"node": "storey_0"' in html and '"node": "storey_1"' in html and "Level 3 (+23' - 0\\\")" in html
    scene = trimesh.load(str(folder / "model.glb"), force="scene")
    assert {"storey_0", "storey_1"} <= set(scene.graph.nodes)
    assert any(n.startswith("walls - Level 3") for n in scene.graph.nodes_geometry)
    y = scene.bounds[:, 1]
    assert y[1] == pytest.approx(7.0104 + 3.5052, abs=0.01)   # Level 3's walls reach Level 4


def _lines(shift=(0.0, 0.0), off=None):
    """Grid lines 1, 2 (up) and A, B (across) shifted by ``shift``; ``off`` moves one line by 0.5 m."""
    dx, dy = shift
    lines = {"1": ((1.0, 0.0), 0.0 - dx), "2": ((1.0, 0.0), 8.0 - dx), "A": ((0.0, 1.0), 0.0 - dy),
             "B": ((0.0, 1.0), 6.0 - dy)}
    if off:
        n, c = lines[off]
        lines[off] = (n, c + 0.5)
    return lines


def test_grids_that_agree_give_the_shift_and_others_place_nothing():
    shift, info = align(_lines(), _lines((2.0, -1.0)))
    assert shift == pytest.approx((2.0, -1.0)) and info["misfit_m"] == pytest.approx(0.0, abs=1e-9)
    shift, info = align(_lines(), _lines((2.0, -1.0), off="B"))
    assert shift is None and "do not agree" in info["why"]
    one_across = {k: v for k, v in _lines().items() if k != "B"}
    shift, info = align(_lines(), one_across)
    assert shift is None and "2 each way are needed" in info["why"]
    assert align(_lines(), {"X": ((1.0, 0.0), 1.0)})[1]["why"] == "no grid line in common"


# columns as a second way to place a floor (2026-12-23, learning/46): ten columns placed unevenly, in metres
COLS = [(0.0, 0.0), (6.1, 0.4), (13.0, -0.2), (19.5, 0.3), (0.5, 7.2), (7.0, 6.8), (12.4, 7.5), (20.1, 6.6),
        (9.8, 3.9), (3.3, 11.0)]


def _moved(points, shift, jitter=0.0):
    """The same columns in another floor's model plan: ``shift`` puts them back on ``points``."""
    dx, dy = shift
    return [(x - dx + jitter * (-1) ** i, y - dy + jitter * (-1) ** (i // 2)) for i, (x, y) in enumerate(points)]


def test_columns_that_land_on_each_other_give_the_shift():
    from model3d.stack import align_columns
    shift, info = align_columns(COLS, _moved(COLS, (2.0, -1.0), jitter=0.04))
    assert shift == pytest.approx((2.0, -1.0), abs=0.02)
    assert info["matched"] == 10 and info["of"] == 10 and info["misfit_m"] <= 0.07
    # two columns gone and three new ones (a floor that changed): the eight left still place it
    other = _moved(COLS[:8], (2.0, -1.0)) + [(30.0, 30.0), (-20.0, 4.0), (5.0, -25.0)]
    shift, info = align_columns(COLS, other)
    assert shift == pytest.approx((2.0, -1.0), abs=1e-6) and (info["matched"], info["of"]) == (8, 11)


def test_too_few_columns_or_a_regular_grid_of_them_place_nothing():
    from model3d.stack import align_columns
    shift, info = align_columns(COLS, _moved(COLS[:6], (2.0, -1.0)))
    assert shift is None and "8 are needed" in info["why"]
    # a regular 6 m grid: one bay over lands 12 of the 16 as well, so the place is not sure
    grid = [(6.0 * i, 6.0 * j) for i in range(4) for j in range(4)]
    shift, info = align_columns(grid, _moved(grid, (2.0, -1.0)))
    assert shift is None and "another shift lands 12" in info["why"]


def _floor(storey, lines=None, columns=None):
    from model3d.stack import Floor
    return Floor(folder=storey, sheet="T-" + storey[-1], view=f"{storey.upper()} FLOOR PLAN", storey=storey,
                 elevation_m=3.5 * int(storey[-1]), elevation_source="", grade="High", report={},
                 lines=lines or {}, columns=columns or [])


def test_columns_place_a_floor_without_a_grid_but_never_against_its_grid():
    from model3d.stack import place
    ref = _floor("Level 3", _lines(), COLS)
    anchors = [(ref, (0.0, 0.0))]
    shift, how = place(_floor("Level 4", columns=_moved(COLS, (2.0, -1.0))), anchors)
    assert shift == pytest.approx((2.0, -1.0), abs=1e-6) and how.startswith("10 of 10 columns land on Level 3's")
    one_across = {k: v for k, v in _lines((2.0, -1.0)).items() if k != "B"}   # too few grid lines: columns decide
    assert place(_floor("Level 5", one_across, _moved(COLS, (2.0, -1.0))), anchors)[0] == pytest.approx((2.0, -1.0))
    # a grid that disagrees is a conflict: the columns do not overrule it
    shift, why = place(_floor("Level 6", _lines((2.0, -1.0), off="B"), _moved(COLS, (2.0, -1.0))), anchors)
    assert shift is None and "do not agree" in why
    # a floor placed by its grid passes its place on: columns matched to it add its shift
    placed_l2 = (_floor("Level 2", _lines((5.0, 5.0)), _moved(COLS, (5.0, 5.0))), (5.0, 5.0))
    shift, how = place(_floor("Level 7", columns=_moved(_moved(COLS, (5.0, 5.0)), (1.0, 2.0))),
                       [(_floor("Level 3", _lines()), (0.0, 0.0)), placed_l2])
    assert shift == pytest.approx((6.0, 7.0), abs=1e-6) and "Level 2's" in how
    shift, why = place(_floor("Level 1", columns=COLS[:3]), anchors)
    assert shift is None and "no grid line" in why and "3 columns drawn" in why


@pytest.fixture
def built_columns(tmp_path):
    """Level 2 and 3 with grid and columns, Level 5 with columns only, drawn elsewhere on its sheet."""
    from model3d.build_sheet import build_sheet
    root = tmp_path / "models"
    sheets = [make_floor(str(tmp_path / "C-202.pdf"), "LEVEL 2 FLOOR PLAN", columns=True),
              make_floor(str(tmp_path / "C-203.pdf"), "LEVEL 3 FLOOR PLAN", shift=(120, 70), wing=True, columns=True),
              make_floor(str(tmp_path / "C-205.pdf"), "LEVEL 5 FLOOR PLAN", shift=(40, 90), grid=False, columns=True)]
    for pdf in sheets:
        s = build_sheet(pdf, str(root), check=False, preview=False, levels=LEVELS)
        assert s["views"][0]["status"] == "built", s
    return root


def test_a_floor_without_a_grid_is_placed_by_its_columns(built_columns):
    from model3d.stack import stack_root
    rep = stack_root(str(built_columns))["buildings"][0]
    placed = {p["storey"]: p for p in rep["placed"]}
    assert list(placed) == ["Level 2", "Level 3", "Level 5"]
    assert placed["Level 5"]["elevation_m"] == pytest.approx(14.0208)
    # Level 5 is Level 2 drawn elsewhere: its columns put it where Level 2's grid put Level 2
    assert placed["Level 5"]["offset_m"] == pytest.approx(placed["Level 2"]["offset_m"], abs=0.02)
    ref = next(p for p in rep["placed"] if p["placed_by"] == "reference")
    assert placed["Level 5"]["placed_by"] == "columns"
    assert placed["Level 5"]["placement"].startswith(f"9 of 9 columns land on {ref['storey']}'s ({ref['sheet']})")
    assert [p["placed_by"] for p in rep["placed"]].count("grid") == 1   # the other of Levels 2 and 3
    assert rep["ifc"]["storeys"] == 3 and rep["ifc"]["ids"]["failed"] == []


# ---------- a scale fitted whenever floors are matched (2026-12-23, learning/49) ----------

UP_M = [0.0, 6.0, 9.5, 17.0]   # uneven bays: a fit shows which line is which (evenly spaced ones fit any scale)


def _grid(scale=1.0, shift=(0.0, 0.0), up=("1", "2", "3", "4"), across=("A", "B")):
    """Grid lines up at ``UP_M`` and 7 m apart across, drawn ``scale`` times their size and moved by ``shift``."""
    dx, dy = shift
    lines = {k: ((1.0, 0.0), UP_M[i] / scale - dx) for i, k in enumerate(up)}
    lines.update({k: ((0.0, 1.0), 7.0 * i / scale - dy) for i, k in enumerate(across)})
    return lines


def test_a_grid_that_fits_only_stretched_shows_the_floors_scale_is_off():
    from model3d.stack import grid_scale
    g = grid_scale(_grid(), _grid(1.029, (3.0, 1.0)))
    assert g["up"]["scale"] == pytest.approx(1.029, abs=1e-3) and g["up"]["lines"] == 4
    assert "across" not in g                                       # 2 lines across: too few to fit a scale
    assert grid_scale(_grid(), _grid(1.0, (3.0, 1.0)))["up"]["scale"] == pytest.approx(1.0, abs=1e-6)


def test_a_floor_whose_grid_is_off_scale_is_listed_with_its_scale():
    from model3d.stack import place
    ref = _floor("Level 3", _grid())
    one_across = {k: v for k, v in _grid(1.029, (3.0, 1.0)).items() if k != "B"}   # Level 7 of HPHA: 1 line across
    shift, why = place(_floor("Level 7", one_across), [(ref, (0.0, 0.0))])
    assert shift is None and "only when stretched by 2.9%" in why and "its scale is off" in why


def test_the_stack_report_states_each_placed_floors_scale(built_columns):
    from model3d.stack import stack_root
    rep = stack_root(str(built_columns))["buildings"][0]
    for p in rep["placed"]:
        assert p["scale_vs_reference"] == pytest.approx(1.0, abs=0.005), p
    assert {p["placed_by"]: p["scale_from"] for p in rep["placed"]}["columns"].endswith("columns")
    assert rep["scale_suspects"] == []


# ---------- named stairs and elevators: a third way to place a floor (2026-12-23, learning/49) ----------

def _core(x, y):
    """A stair core 3 x 6 m at (x, y): its walls, 0.2 m thick."""
    from shapely.geometry import box
    return box(x, y, x + 3, y + 6).difference(box(x + 0.2, y + 0.2, x + 2.8, y + 5.8))


def _shaft_floor(storey, shift=(0.0, 0.0), f_extra=(0.0, 0.0), names=("STAIR E", "STAIR F")):
    """A floor with two stair cores (E at 5, 5; F at 40, 20) and an outline, moved by ``shift`` in its own plan;
    ``f_extra`` moves core F further (a floor whose cores do not agree)."""
    from shapely import affinity
    from shapely.geometry import box
    from shapely.ops import unary_union
    dx, dy = shift
    cores = {"STAIR E": _core(5, 5), "STAIR F": affinity.translate(_core(40, 20), *f_extra)}
    outline = box(0, 0, 60, 35).difference(box(0.3, 0.3, 59.7, 34.7))
    walls = affinity.translate(unary_union([outline, *cores.values()]), -dx, -dy)
    rooms = {n: affinity.translate(box(*c.bounds), -dx, -dy) for n, c in cores.items() if n in names}
    f = _floor(storey)
    f.shafts, f.walls_m = rooms, walls
    return f


def test_two_named_shafts_that_agree_place_a_floor():
    from model3d.stack import align_shafts
    shift, info = align_shafts(_shaft_floor("Level 3"), _shaft_floor("Level 2", (2.0, -1.0)))
    assert shift == pytest.approx((2.0, -1.0), abs=0.06)
    assert info["names"] == ["STAIR E", "STAIR F"]


def test_shafts_that_disagree_or_stand_alone_place_nothing():
    from model3d.stack import align_shafts
    shift, info = align_shafts(_shaft_floor("Level 3"), _shaft_floor("Level 2", (2.0, -1.0), f_extra=(1.0, 0.0)))
    assert shift is None and "disagree" in info["why"]
    shift, info = align_shafts(_shaft_floor("Level 3"), _shaft_floor("Level 1", (2.0, -1.0), names=("STAIR E",)))
    assert shift is None and "1 named stair or elevator in common (STAIR E); 2 are needed" in info["why"]


def test_a_floor_with_no_grid_or_columns_is_placed_by_its_shafts():
    from model3d.stack import place
    ref = _shaft_floor("Level 3")
    shift, how = place(_shaft_floor("Level 2", (2.0, -1.0)), [(ref, (0.0, 0.0))])
    assert shift == pytest.approx((2.0, -1.0), abs=0.06) and how.startswith("2 named stairs and elevators agree")


def test_a_floors_named_shafts_come_from_its_rooms(tmp_path):
    import json
    from shapely.geometry import box
    from model3d.stack import Floor, shaft_rooms
    d3 = tmp_path / "F" / "3d"
    d3.mkdir(parents=True)
    rooms = [[box(5000, 5000, 8000, 11000).wkt, "W3-302", "STAIR E", 18.0],
             [box(20000, 5000, 23000, 8000).wkt, "W.400 E1", "Elevator #3", 9.0],
             [box(30000, 5000, 34000, 9000).wkt, "W3-310", "STAIRCASE STORAGE", 16.0],
             [box(40000, 5000, 44000, 9000).wkt, "W3-311", "OFFICE", 16.0]]
    json.dump({"walls": [], "rooms": rooms, "origin_m": [1.0, 2.0]}, open(d3 / "model_parts.json", "w"))
    f = Floor(folder=str(tmp_path / "F"), sheet="T-1", view="LEVEL 3 FLOOR PLAN", storey="Level 3", elevation_m=7.0,
              elevation_source="", grade="High", report={})
    names = shaft_rooms(f)
    assert sorted(names) == ["ELEVATOR 3", "STAIR E"]
    assert names["STAIR E"].bounds == pytest.approx((4.0, 3.0, 7.0, 9.0))      # metres, the origin taken off


# ---------- a sheet with two views: each view's own grid (2026-12-23, learning/49) ----------

def make_two_views(path):
    """One sheet, two framed floor plans of one building with the same grid labels: LEVEL 2 at 1:50 on the left,
    LEVEL 3 at 1:60 on the right (drawn 5/6 size, its dashed grid lines still over MIN_LINE_PT). Each must take
    its own grid lines, not the other's."""
    doc = fitz.open()
    page = doc.new_page(width=1100, height=420)
    wall = doc.add_ocg("A-WALL", on=True)
    g_line, g_text = doc.add_ocg("S-GRID", on=True), doc.add_ocg("S-GRID-IDEN", on=True)
    for ox, k, title, ratio in ((0, 1.0, "LEVEL 2 FLOOR PLAN", 50), (560, 5 / 6, "LEVEL 3 FLOOR PLAN", 60)):
        P = lambda x, y: fitz.Point(ox + x * k, y * k)
        page.draw_rect(fitz.Rect(P(50, 50), P(450, 250)), color=(0, 0, 0), width=1, oc=wall)
        page.draw_rect(fitz.Rect(P(60, 60), P(440, 240)), color=(0, 0, 0), width=1, oc=wall)
        for name, x in (("1", 55), ("2", 250), ("3", 445)):
            a, b = P(x, 30), P(x, 262)
            n = int((b.y - a.y) // 12)
            for i in range(n):
                page.draw_line(fitz.Point(a.x, a.y + (b.y - a.y) * i / n), fitz.Point(a.x, a.y + (b.y - a.y) * (i + 0.8) / n),
                               color=(0.4, 0.4, 0.4), width=0.3, oc=g_line)
            page.insert_text(fitz.Point(a.x - 2.5, a.y - 4), name, fontsize=7, oc=g_text)
        for name, y in (("A", 55), ("B", 245)):
            a, b = P(25, y), P(470, y)
            n = int((b.x - a.x) // 12)
            for i in range(n):
                page.draw_line(fitz.Point(a.x + (b.x - a.x) * i / n, a.y), fitz.Point(a.x + (b.x - a.x) * (i + 0.8) / n, a.y),
                               color=(0.4, 0.4, 0.4), width=0.3, oc=g_line)
            page.insert_text(fitz.Point(a.x - 11, a.y + 2.5), name, fontsize=7, oc=g_text)
        page.draw_rect(fitz.Rect(P(2, 15), P(480, 270)), color=(0.5, 0.5, 0.5), width=0.5)
        ty = 270 * k + 18                                       # the title just under its frame
        page.insert_text(fitz.Point(ox + 10, ty), "1" if k == 1 else "2", fontsize=14)
        page.insert_text(fitz.Point(ox + 32, ty), title, fontsize=14)
        page.insert_text(fitz.Point(ox + 32, ty + 14), f"SCALE: 1 : {ratio}", fontsize=9)
    doc.save(path)
    return path


def test_two_views_on_one_sheet_each_take_their_own_grid(tmp_path):
    from model3d.build_sheet import build_sheet
    from model3d.stack import find_floors, grid_lines, stack_root
    root = tmp_path / "models"
    s = build_sheet(make_two_views(str(tmp_path / "V-201.pdf")), str(root), check=False, preview=False, levels=LEVELS)
    assert [v["status"] for v in s["views"]] == ["built", "built"], s
    floors = {f.storey: f for f in find_floors(str(root))}
    for f in floors.values():
        others = [o.report["region"] for o in floors.values() if o is not f]
        assert sorted(grid_lines(f, others)) == ["1", "2", "3", "A", "B"]
    rep = stack_root(str(root))["buildings"][0]
    placed = {p["storey"]: p for p in rep["placed"]}
    assert set(placed) == {"Level 2", "Level 3"}
    other = next(p for p in rep["placed"] if p["placed_by"] == "grid")
    assert other["scale_vs_reference"] == pytest.approx(1.0, abs=0.01)


def test_a_small_view_does_not_take_a_grid_drawn_far_from_it(tmp_path):
    """A detail (HPHA-06813's WALL AT WINDOW MULLION, 1:12) on a sheet whose plan has a grid: the grid's labels lie
    more than a view's size away from the detail's frame, so the detail has no grid (it took the plan's at its own
    scale and "fitted" Level 3's at x6)."""
    from model3d.stack import Floor, grid_lines
    path = make_floor(str(tmp_path / "D-501.pdf"), "LEVEL 2 FLOOR PLAN")      # the plan's grid, labels at y 26, x 14
    page_w, page_h = 800, 600
    frame = {"view_matrix": [1, 0, 0, 1, 0, 0], "mm_per_pt": 25.4 / 72 * 12, "origin_m": [0.0, 0.0]}
    detail = Floor(folder=str(tmp_path), sheet="D-501", view="WALL AT WINDOW MULLION", storey="", elevation_m=None,
                   elevation_source="", grade="", report={"pdf": path, "page": 0, "frame": frame,
                                                          "region": [600 / page_w, 400 / page_h, 700 / page_w, 480 / page_h]})
    assert grid_lines(detail) == {}
    plan = Floor(folder=str(tmp_path), sheet="D-501", view="LEVEL 2 FLOOR PLAN", storey="Level 2", elevation_m=3.5,
                 elevation_source="", grade="", report={"pdf": path, "page": 0, "frame": frame,
                                                        "region": [2 / page_w, 15 / page_h, 480 / page_w, 270 / page_h]})
    assert sorted(grid_lines(plan)) == ["1", "2", "3", "A", "B"]
