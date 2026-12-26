"""2D -> 3D detail: every view on a sheet, doors, windows, fixtures, coloured parts, one build per sheet."""
import json
import math

import numpy as np
import os

import fitz
import pytest
import trimesh
from shapely.geometry import Polygon

from model3d.views import classify_view, find_views
from page_source import open_page

K = 0.5523  # cubic Bezier handle length for a quarter circle, as a share of the radius
MM_PER_PT_1_50 = 25.4 / 72 * 50  # 17.64 mm of building per point of paper at 1:50


def make_detail_sheet(path):
    """600 x 400 pt sheet at 1:50.

    View 1 (floor plan): a room with 10 pt double-line walls on A-WALL, a 52 pt door (917 mm)
    hinged at (200, 240) swinging into the room with its leaf drawn open, a tiny arc on the door
    layer, an 80 pt glazing line and a 10 pt one, a sink block on A-FLOR-PFIX and a huge hatch on
    A-EQPM. View 2 is a ceiling plan at 1:100, view 3 a key plan (NTS). Each view has a frame on
    A-ANNO-NPLT, a title line (bubble number + title) and a scale line under it.
    """
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    door = doc.add_ocg("A-DOOR-SWNG", on=True)
    glaz = doc.add_ocg("A-GLAZ", on=True)
    pfix = doc.add_ocg("A-FLOR-PFIX", on=True)
    eqpm = doc.add_ocg("A-EQPM", on=True)
    anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    page.draw_rect(fitz.Rect(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(60, 60, 440, 240), color=(0, 0, 0), width=1, oc=wall)
    # door: hinge (200, 240), closed tip (252, 240) on the wall line, open tip (200, 188)
    sh = page.new_shape()
    sh.draw_bezier((252, 240), (252, 240 - K * 52), (200 + K * 52, 188), (200, 188))
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.draw_rect(fitz.Rect(198, 188, 202, 240))  # the leaf, drawn open
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.draw_bezier((302, 300), (302, 300 - K * 2), (300 + K * 2, 298), (300, 298))  # 35 mm: hardware
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.commit()
    page.draw_line(fitz.Point(300, 55), fitz.Point(380, 55), color=(0, 0, 1), width=0.5, oc=glaz)
    page.draw_line(fitz.Point(100, 55), fitz.Point(110, 55), color=(0, 0, 1), width=0.5, oc=glaz)
    page.draw_rect(fitz.Rect(100, 100, 120, 130), color=(0, 0, 0), width=0.5, oc=pfix)
    page.draw_circle(fitz.Point(110, 118), 6, color=(0, 0, 0), width=0.5, oc=pfix)
    page.draw_rect(fitz.Rect(70, 70, 430, 230), color=(0.8, 0.8, 0.8), fill=(0.9, 0.9, 0.9), oc=eqpm)
    # view frames, titles and scales
    page.draw_rect(fitz.Rect(40, 40, 460, 270), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(48, 288), "1", fontsize=14)
    page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 2", fontsize=14)
    page.insert_text(fitz.Point(70, 302), "SCALE: 1 : 50", fontsize=9)
    page.draw_rect(fitz.Rect(470, 40, 590, 200), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(472, 218), "2", fontsize=14)
    page.insert_text(fitz.Point(490, 218), "RCP: LEVEL 2", fontsize=14)
    page.insert_text(fitz.Point(490, 232), "SCALE: 1 : 100", fontsize=9)
    page.draw_rect(fitz.Rect(470, 250, 590, 318), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(472, 336), "3", fontsize=14)
    page.insert_text(fitz.Point(490, 336), "KEY PLAN", fontsize=14)
    page.insert_text(fitz.Point(490, 350), "NTS", fontsize=9)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def detail_sheet(tmp_path):
    return make_detail_sheet(str(tmp_path / "detail.pdf"))


# ---------- every view on a sheet ----------

def test_find_views_reads_titles_scales_and_frames(detail_sheet):
    with open_page(detail_sheet, 0) as page:
        views = {v.number: v for v in find_views(page)}
    assert set(views) == {"1", "2", "3"}
    v1, v2, v3 = views["1"], views["2"], views["3"]
    assert (v1.title, v1.kind, v1.ratio) == ("FLOOR PLAN - LEVEL 2", "floor_plan", 50)
    assert v1.region == pytest.approx([40 / 600, 40 / 400, 460 / 600, 270 / 400], abs=0.01)
    assert (v2.kind, v2.ratio) == ("ceiling_plan", 100)
    assert (v3.kind, v3.ratio, v3.scale_text) == ("key_plan", None, "NTS")


@pytest.mark.parametrize("title,walls,kind", [
    ("PROCEDURE ROOM 2NU293 - DEMO", True, "floor_plan"),
    ("PROCEDURE ROOM 2NU293 - DEMO", False, "other"),
    ("RCP: PROCEDURE ROOM 2NU293 - EXISTING", True, "ceiling_plan"),
    ("TGH - 2NU293 HHS ELEVATION", True, "elevation"),
    ("TYPICAL MOUNTING HEIGHTS", True, "elevation"),
    ("DEMOLITION PLAN KEY NOTES", False, "notes"),
    ("DEMOLITION PLAN LEGEND", False, "notes"),
    ("KEY PLAN - FOURTEENTH FLOOR", True, "key_plan"),
    ("LOCATION PLAN", False, "key_plan"),
    ("HOARDING PLAN", False, "floor_plan"),
    ("CONSTRUCTION PLAN", True, "floor_plan"),
])
def test_classify_view(title, walls, kind):
    assert classify_view(title, has_walls=walls) == kind


# ---------- doors, windows, fixtures ----------

from model3d.openings import find_doors, find_fixtures, find_windows  # noqa: E402


def test_find_doors_reads_hinge_radius_and_which_way_it_swings(detail_sheet):
    with open_page(detail_sheet, 0) as page:
        doors = find_doors(page, None, MM_PER_PT_1_50)
    assert len(doors) == 1  # the 35 mm arc is hardware, not a door
    d = doors[0]
    assert d.hinge == pytest.approx((200, 240), abs=0.5)
    assert d.radius_pt * MM_PER_PT_1_50 == pytest.approx(917, abs=10)
    assert d.closed_tip == pytest.approx((252, 240), abs=0.5)  # the leaf is drawn open towards (200, 188)
    assert d.open_tip == pytest.approx((200, 188), abs=0.5)


def test_door_lintel_sits_in_the_wall_away_from_the_swing(detail_sheet):
    with open_page(detail_sheet, 0) as page:
        d = find_doors(page, None, MM_PER_PT_1_50)[0]
    x0, y0, x1, y1 = d.lintel(10.0).bounds
    assert (x0, y0, x1, y1) == pytest.approx((200, 240, 252, 250), abs=0.5)
    lx0, ly0, lx1, ly1 = d.leaf(2.0).bounds
    assert (lx0, ly0, lx1, ly1) == pytest.approx((199, 188, 201, 240), abs=0.5)


def test_find_windows_keeps_long_glazing_only(detail_sheet):
    with open_page(detail_sheet, 0) as page:
        panes = find_windows(page, None, MM_PER_PT_1_50)
    assert len(panes) == 1
    x0, _, x1, _ = panes[0].bounds
    assert x1 - x0 == pytest.approx(80, abs=0.5)


def test_find_fixtures_makes_blocks_and_drops_big_hatches(detail_sheet):
    with open_page(detail_sheet, 0) as page:
        blocks = find_fixtures(page, None, MM_PER_PT_1_50)
    assert [(b.category, round(b.height_m, 2)) for b in blocks] == [("plumbing", 0.85)]
    x0, y0, x1, y1 = blocks[0].polygon.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((20, 30), abs=1.5)


# ---------- coloured parts, viewer legend, the build ----------

from model3d.export import PART_COLORS, Prism, extrude, write_glb, write_viewer  # noqa: E402


def test_extrude_adds_named_parts_at_their_heights():
    walls = [Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])]
    lintel = Polygon([(1000, 0), (1900, 0), (1900, 100), (1000, 100)])
    glass = Polygon([(2000, 40), (3000, 40), (3000, 60), (2000, 60)])
    scene = extrude(walls, height_m=3.0, extras=[Prism("lintels", [lintel], 2.134, 3.0),
                                                  Prism("glass", [glass], 0.9, 2.1)])
    assert {"walls", "floor", "lintels", "glass"} <= set(scene.geometry)
    assert list(scene.geometry["lintels"].bounds[:, 1]) == pytest.approx([2.134, 3.0])  # glTF: y is up
    assert list(scene.geometry["glass"].bounds[:, 1]) == pytest.approx([0.9, 2.1])
    assert list(scene.geometry["lintels"].bounds[:, 0]) == pytest.approx([1.0, 1.9])  # same origin as walls


def test_viewer_has_a_legend_that_turns_parts_on_and_off(tmp_path):
    scene = extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0)
    glb = write_glb(scene, str(tmp_path / "m.glb"))
    html = open(write_viewer(glb, str(tmp_path / "v.html"), legend={"walls": 1, "doors": 3}), encoding="utf-8").read()
    assert 'type="checkbox"' in html or "checkbox" in html
    assert '"doors"' in html and PART_COLORS["doors"] in html


def test_build_model_adds_doors_windows_and_fixtures(detail_sheet, tmp_path):
    from model3d.build_model import main
    out = tmp_path / "run"
    rc = main([detail_sheet, "--box", "0.0667", "0.1", "0.7667", "0.675", "--printed-scale", "1:50", "--out", str(out)])
    assert rc == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["scale_source"].startswith("printed 1:50")
    assert (rep["doors"]["count"], rep["windows"]["count"], rep["fixtures"]) == (1, 1, {"plumbing": 1})
    names = set(trimesh.load(str(out / "model.glb")).geometry)
    assert {"walls", "floor", "doors", "lintels", "glass", "plumbing"} <= names


def test_build_sheet_builds_every_floor_plan_with_its_own_scale(detail_sheet, tmp_path):
    from model3d.build_sheet import main
    root = tmp_path / "pairs"
    assert main([detail_sheet, "--out-root", str(root)]) == 0
    folder = root / "detail_view1_1-50"
    assert (folder / "2d" / "detail.pdf").exists() and (folder / "2d" / "plan_view.png").exists()
    for name in ("model.glb", "viewer.html", "walls_overlay.png", "report.json", "check.json", "preview_3d.png"):
        assert (folder / "3d" / name).exists(), name
    rep = json.load(open(folder / "3d" / "report.json", encoding="utf-8"))
    assert (rep["view"]["title"], rep["view"]["kind"]) == ("FLOOR PLAN - LEVEL 2", "floor_plan")
    sheet = json.load(open(root / "sheets" / "detail.json", encoding="utf-8"))
    assert [(v["number"], v["kind"], v["status"]) for v in sheet["views"]] == [
        ("1", "floor_plan", "built"), ("2", "ceiling_plan", "skipped: ceiling plan"), ("3", "key_plan", "skipped: key plan")]
    assert [p.name for p in root.iterdir() if p.is_dir()] == sorted(["detail_view1_1-50", "sheets"])


def test_preview_draws_the_model_on_a_clear_background(tmp_path):
    from PIL import Image
    from model3d.preview import render_preview
    scene = extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0)
    glb = write_glb(scene, str(tmp_path / "m.glb"))
    img = Image.open(render_preview(glb, str(tmp_path / "p.png"), width=300))
    assert img.mode == "RGBA" and img.width == 300
    assert img.getpixel((0, 0))[3] == 0 and max(img.getchannel("A").getdata()) == 255


def test_build_sheet_says_why_a_sheet_gave_no_views(tmp_path):
    from model3d.build_sheet import build_sheet
    pdf = str(tmp_path / "blank.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.draw_line(fitz.Point(10, 10), fitz.Point(100, 10))
    doc.save(pdf)
    doc.close()
    assert build_sheet(pdf, str(tmp_path / "pairs"))["status"] == "no titled views found"


def test_glass_runs_join_parallel_lines_and_pieces_broken_by_mullions(tmp_path):
    from model3d.openings import glass_runs
    pdf = str(tmp_path / "glass.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    glaz = doc.add_ocg("A-GLAZ", on=True)
    for y in (100, 103):  # double glazing, 53 mm apart at 1:50, broken by a mullion at x 200..202
        page.draw_line(fitz.Point(100, y), fitz.Point(200, y), oc=glaz)
        page.draw_line(fitz.Point(202, y), fitz.Point(300, y), oc=glaz)
    page.draw_line(fitz.Point(100, 300), fitz.Point(200, 300), oc=glaz)  # a second window, far away
    doc.save(pdf)
    doc.close()
    with open_page(pdf, 0) as pg:
        panes = find_windows(pg, None, MM_PER_PT_1_50)
    assert len(panes) == 5
    assert glass_runs(panes, MM_PER_PT_1_50) == 2


# ---------- the look: cut caps, a metre grid, outlines, overlay legend and scale bar ----------

def test_wall_tops_are_coloured_as_cut_caps():
    from model3d.export import CAP_COLOR, hex_rgba, part_rgba
    scene = extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0)
    walls = scene.geometry["walls"]
    colors = walls.visual.face_colors[:, :3].tolist()
    up = walls.face_normals[:, 1] > 0.9
    assert up.any() and (~up).any()
    assert all(c == hex_rgba(CAP_COLOR)[:3] for c, u in zip(colors, up) if u)
    assert all(c == part_rgba("walls")[:3] for c, u in zip(colors, up) if not u)


def test_viewer_has_a_metre_grid_outlines_and_a_top_view(tmp_path):
    scene = extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0)
    glb = write_glb(scene, str(tmp_path / "m.glb"))
    html = open(write_viewer(glb, str(tmp_path / "v.html")), encoding="utf-8").read()
    assert "EdgesGeometry" in html and "Grid (1 m)" in html and 'id="top"' in html


def test_preview_draws_a_metre_grid_on_the_floor(tmp_path):
    import numpy as np
    from PIL import Image
    from model3d.preview import render_preview
    walls = [Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)]), Polygon([(0, 3900), (4000, 3900), (4000, 4000), (0, 4000)])]
    glb = write_glb(extrude(walls, height_m=0.5), str(tmp_path / "m.glb"))
    plain = np.asarray(Image.open(render_preview(glb, str(tmp_path / "a.png"), width=400, grid_m=None, edges=False)), dtype=int)
    grid = np.asarray(Image.open(render_preview(glb, str(tmp_path / "b.png"), width=400, grid_m=1.0, edges=False)), dtype=int)
    darker = (plain[..., :3] - grid[..., :3]).sum(axis=2) > 30
    assert darker.sum() > 200


def test_nice_scale_bar_picks_a_round_length():
    from model3d.build_model import nice_scale_bar
    assert nice_scale_bar(10.0, 300) == (2.0, 200)
    assert nice_scale_bar(50.0, 300) == (10.0, 200)


def test_overlay_legend_lists_what_was_drawn_in_part_order():
    from model3d.build_model import overlay_legend
    labels = [label for label, _ in overlay_legend(["plumbing", "glass", "doors", "lintels"])]
    assert labels == ["Walls found", "Wall above doors", "Doors", "Glass", "Plumbing fixtures"]


# ---------- window openings cut with Manifold ----------

def test_opening_cutter_spans_the_wall_but_not_past_the_window_ends():
    from model3d.openings import opening_cutter
    pane = Polygon([(300, 54.5), (380, 54.5), (380, 55.5), (300, 55.5)])  # 80 pt long, 1 pt thick
    x0, y0, x1, y1 = opening_cutter(pane, 10.0).bounds
    assert (x0, x1) == pytest.approx((300, 380), abs=0.01)
    assert (y0, y1) == pytest.approx((44.5, 65.5), abs=0.01)


def test_extrude_cuts_window_openings_out_of_the_walls():
    wall = Polygon([(0, 0), (4000, 0), (4000, 200), (0, 200)])
    cut = Polygon([(1000, -50), (2000, -50), (2000, 250), (1000, 250)])
    scene = extrude([wall], height_m=3.0, cuts=[Prism("openings", [cut], 0.9, 2.1)])
    walls = scene.geometry["walls"]
    closed = walls.copy()
    closed.merge_vertices()  # the glb keeps one set of vertices per face, for the colours
    assert closed.is_watertight
    assert walls.volume == pytest.approx(4.0 * 0.2 * 3.0 - 1.0 * 0.2 * 1.2, rel=1e-6)
    heights = set(round(float(y), 3) for y in walls.vertices[:, 1])
    assert {0.9, 2.1} <= heights  # the sill and the head of the opening


def test_extrude_merges_touching_wall_pieces_into_one_clean_solid():
    import numpy as np
    a = Polygon([(0, 0), (4000, 0), (4000, 200), (0, 200)])
    b = Polygon([(3800, 0), (4000, 0), (4000, 3000), (3800, 3000)])  # an L corner, overlapping
    walls = extrude([a, b], height_m=3.0).geometry["walls"]
    m = walls.copy()
    m.merge_vertices()
    _, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    assert m.is_watertight and counts.max() == 2
    assert walls.volume == pytest.approx((4.0 * 0.2 + 0.2 * 2.8) * 3.0, rel=1e-6)


def test_build_model_cuts_the_window_into_the_wall(detail_sheet, tmp_path):
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([detail_sheet, "--box", "0.0667", "0.1", "0.7667", "0.675", "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["windows"]["openings_cut"] == 1



def test_build_sheet_leaves_an_identical_pdf_copy_alone(detail_sheet, tmp_path, monkeypatch):
    import shutil
    from model3d.build_sheet import build_sheet
    root = str(tmp_path / "pairs")
    build_sheet(detail_sheet, root, check=False, preview=False)

    def locked(src, dst, *a, **k):  # the copy is open in a PDF viewer: Windows refuses to overwrite it
        raise PermissionError("[WinError 32] being used by another process")
    monkeypatch.setattr(shutil, "copy2", locked)
    s = build_sheet(detail_sheet, root, check=False, preview=False)
    assert s["views"][0]["status"] == "built"


def test_viewer_gives_each_part_its_own_material(tmp_path):
    # The glb has no materials, so three.js shares one default material across every part; setting
    # glass see-through on it made every wall 35 % opaque (seen in Chrome, 2026-12-18).
    glb = write_glb(extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0), str(tmp_path / "m.glb"))
    html = open(write_viewer(glb, str(tmp_path / "v.html")), encoding="utf-8").read()
    js = html[html.index("g.scene.traverse"):]
    assert js.index("o.material = o.material.clone()") < js.index("o.material.opacity = 0.35")


# ---------- doors the Azure check found missing: unequal pairs, doors drawn on wall layers ----------

def _door(shape, hinge, r, closed_dir, open_dir):
    """A quarter-circle swing from the closed tip to the open tip, and the leaf drawn open."""
    hx, hy = hinge
    c = (hx + closed_dir[0] * r, hy + closed_dir[1] * r)
    o = (hx + open_dir[0] * r, hy + open_dir[1] * r)
    shape.draw_bezier(c, (c[0] + open_dir[0] * K * r, c[1] + open_dir[1] * K * r),
                      (o[0] + closed_dir[0] * K * r, o[1] + closed_dir[1] * K * r), o)
    shape.draw_line(hinge, o)


def make_pair_sheet(path):
    """At 1:50: a 1,225 mm leaf (69.4 pt) and a 300 mm leaf (17 pt) of an unequal pair, their closed
    tips meeting at x = 169.4; a lone 300 mm arc elsewhere (a cabinet door); a 915 mm door drawn on a
    wall layer with its leaf; a quarter arc on a wall layer with no leaf (a curved wall)."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    door = doc.add_ocg("A-DOOR-SWNG", on=True)
    wall = doc.add_ocg("A-Wall", on=True)
    sh = page.new_shape()
    _door(sh, (100, 200), 69.4, (1, 0), (0, -1))          # big leaf, hinge left
    _door(sh, (186.4, 200), 17.0, (-1, 0), (0, -1))       # small leaf, hinge right, closed tip meets at 169.4
    _door(sh, (400, 100), 17.0, (1, 0), (0, -1))          # lone small arc: not a door
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    _door(sh, (300, 300), 51.9, (1, 0), (0, -1))          # 915 mm door on the wall layer, leaf drawn
    sh.finish(color=(0, 0, 0), width=0.5, oc=wall)
    sh.draw_bezier((520, 300), (520, 300 - K * 50), (470 + K * 50, 250), (470, 250))  # curved wall, no leaf
    sh.finish(color=(0, 0, 0), width=0.5, oc=wall)
    sh.commit()
    doc.save(path)
    doc.close()
    return path


def test_find_doors_takes_the_small_leaf_of_an_unequal_pair_only(tmp_path):
    pdf = make_pair_sheet(str(tmp_path / "pairs.pdf"))
    with open_page(pdf, 0) as page:
        doors = find_doors(page, None, MM_PER_PT_1_50)
    on_door_layer = sorted(round(d.radius_pt * MM_PER_PT_1_50) for d in doors if "DOOR" in d.layer)
    assert on_door_layer == [300, 1224]
    assert [d.leaf_source for d in doors if round(d.radius_pt * MM_PER_PT_1_50) == 300] == ["pair"]


def test_find_doors_takes_a_door_drawn_on_a_wall_layer_with_its_leaf(tmp_path):
    pdf = make_pair_sheet(str(tmp_path / "pairs.pdf"))
    with open_page(pdf, 0) as page:
        doors = find_doors(page, None, MM_PER_PT_1_50)
    on_wall = [d for d in doors if d.layer == "A-Wall"]
    assert len(on_wall) == 1 and on_wall[0].hinge == pytest.approx((300, 300), abs=0.5)


# ---------- speed: the PDF page is loaded once per open page ----------

def test_page_loads_its_pdf_page_once(detail_sheet):
    # Each load parsed the page again: about 8 ms on a TrueView sheet with 215,000 paths, paid on
    # every coordinate conversion (find_views took ~27 min there, 2026-12-19).
    with open_page(detail_sheet, 0) as page:
        assert page.pdf_page is page.pdf_page


# ---------- #2 a quality grade on every model ----------

@pytest.mark.parametrize("scale,metrics_ok,closed,ratio,grade", [
    ("calibrated (2 dimensions), matches printed 1:50", True, True, 1.0, "High"),
    ("printed 1:20 (no dimensions to measure in the view)", True, True, 1.0, "Medium"),
    ("calibrated (2 dimensions), matches printed 1:50", False, True, 1.0, "Medium"),
    ("printed 1:50 (dimensions in the view disagree (1:62.0))", True, True, 1.0, "Low"),
    ("calibrated (2 dimensions), matches printed 1:50", True, False, 1.0, "Low"),
    ("calibrated (2 dimensions), matches printed 1:50", True, True, 0.9, "Low"),
    ("--scale 1:75", True, True, 1.0, "Medium"),
])
def test_grade_model(scale, metrics_ok, closed, ratio, grade):
    from model3d.quality import grade_model
    q = grade_model(scale_source=scale, metrics_ok=metrics_ok, walls_closed=closed, footprint_ratio=ratio,
                    door_sources=["leaf", "pair"])
    assert q["grade"] == grade
    assert (q["reasons"] == []) == (grade == "High")


def test_grade_model_notes_guessed_door_swings():
    from model3d.quality import grade_model
    q = grade_model(scale_source="calibrated (2 dimensions), matches printed 1:50", metrics_ok=True,
                    walls_closed=True, footprint_ratio=1.0, door_sources=["leaf", "guess", "guess"])
    assert q["grade"] == "Medium" and any("2 door" in r for r in q["reasons"])


def test_build_model_reports_quality_and_the_viewer_shows_it(detail_sheet, tmp_path):
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([detail_sheet, "--box", "0.0667", "0.1", "0.7667", "0.675", "--printed-scale", "1:50", "--out", str(out)]) == 0
    q = json.load(open(out / "report.json", encoding="utf-8"))["quality"]
    assert q["grade"] == "Medium"  # printed scale only; walls from line pairs only
    assert q["checks"]["walls_closed"] is True and q["checks"]["footprint_ratio"] == pytest.approx(1.0, abs=0.005)
    import re
    shown = re.sub(r"<[^>]+>", "", open(out / "viewer.html", encoding="utf-8").read())  # the text on screen
    assert "Quality: Medium" in shown and "printed label only" in shown


# ---------- #3 the 2D plan on the floor of the 3D model ----------

def test_extrude_lays_the_plan_image_on_the_floor_in_the_walls_frame():
    from PIL import Image
    walls = [Polygon([(1000, 1000), (5000, 1000), (5000, 1200), (1000, 1200)])]
    img = Image.new("RGB", (200, 100), "white")
    scene = extrude(walls, height_m=3.0, plan=(img, (0.0, 0.0, 6000.0, 3000.0)))
    plan = scene.geometry["plan"]
    (x0, y0, z0), (x1, y1, z1) = plan.bounds
    # walls start at x = 1 m, y = 1 m: the origin moves there, so the plan runs from -1 to 5 m across
    assert (x0, x1) == pytest.approx((-1.0, 5.0)) and (z0, z1) == pytest.approx((-2.0, 1.0))
    assert 0.0 < y0 == y1 < 0.01
    assert plan.visual.kind == "texture" and plan.visual.material.image.size == (200, 100)


def test_build_model_puts_the_plan_in_the_model_and_the_legend(detail_sheet, tmp_path):
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([detail_sheet, "--box", "0.0667", "0.1", "0.7667", "0.675", "--printed-scale", "1:50", "--out", str(out)]) == 0
    assert "plan" in trimesh.load(str(out / "model.glb")).geometry
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert '"plan"' in html and "key === 'plan') o.material = new THREE.MeshBasicMaterial" in html


# ---------- #12 a measuring tool in the viewer ----------

def test_viewer_has_a_measuring_tool(tmp_path):
    glb = write_glb(extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0), str(tmp_path / "m.glb"))
    html = open(write_viewer(glb, str(tmp_path / "v.html")), encoding="utf-8").read()
    assert 'id="measure"' in html and "Raycaster" in html and "measureBetween" in html


def test_preview_leaves_the_plan_image_out(tmp_path):
    from PIL import Image
    from model3d.preview import render_preview
    walls = [Polygon([(0, 0), (4000, 0), (4000, 200), (0, 200)])]
    big = (Image.new("RGB", (50, 50), "white"), (-6000.0, -6000.0, 10000.0, 10000.0))  # far larger than the walls
    a = write_glb(extrude(walls, height_m=3.0), str(tmp_path / "a.glb"))
    b = write_glb(extrude(walls, height_m=3.0, plan=big), str(tmp_path / "b.glb"))
    ia = Image.open(render_preview(a, str(tmp_path / "a.png"), width=300))
    ib = Image.open(render_preview(b, str(tmp_path / "b.png"), width=300))
    assert ia.size == ib.size


def test_wall_checks_call_two_bodies_touching_at_an_edge_closed_and_a_holed_one_open():
    from model3d.quality import wall_checks
    a = trimesh.creation.box(extents=(1, 1, 1))
    b = trimesh.creation.box(extents=(1, 1, 1)); b.apply_translation((1, 1, 0))  # touches a along one edge
    touching = trimesh.Scene(); touching.add_geometry(trimesh.util.concatenate([a, b]), geom_name="walls")
    assert wall_checks(touching, None)[0] is True
    holed = a.copy(); holed.update_faces(np.arange(len(holed.faces)) > 1)  # two triangles gone: a hole
    open_scene = trimesh.Scene(); open_scene.add_geometry(holed, geom_name="walls")
    assert wall_checks(open_scene, None)[0] is False


# ---------- #14 the coverage run ----------

def test_build_sheet_names_later_pages_apart(detail_sheet, tmp_path):
    from model3d.build_sheet import build_sheet
    two = str(tmp_path / "two.pdf")
    doc = fitz.open(detail_sheet); doc.insert_pdf(fitz.open(detail_sheet)); doc.save(two)
    root = tmp_path / "out"
    assert build_sheet(two, str(root), 1, check=False, preview=False)["views"][0]["folder"] == "two_p2_view1_1-50"
    assert (root / "sheets" / "two_p2.json").exists()
    assert build_sheet(two, str(root), 0, check=False, preview=False)["views"][0]["folder"] == "two_view1_1-50"


def test_coverage_counts_every_view_and_what_became_of_it(detail_sheet, tmp_path):
    import csv
    import shutil
    from model3d.coverage import main
    jobs = tmp_path / "SO-1" / "Project, Bunker 1"  # a job folder holds its project folders
    jobs.mkdir(parents=True)
    shutil.copy(detail_sheet, jobs / "A-101.pdf")
    (jobs / "A-101.dwg").write_bytes(b"AC1032")  # a DWG beside the PDF is noted, for the accuracy check
    scan = fitz.open(); pg = scan.new_page(width=300, height=200)
    pg.insert_image(pg.rect, pixmap=fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 30, 20), 0)); scan.save(jobs / "S-1.pdf")
    out = tmp_path / "cov"
    assert main([str(tmp_path / "SO-1"), "--out", str(out), "--workers", "1"]) == 0
    cov = json.load(open(out / "coverage.json", encoding="utf-8"))
    t = cov["totals"]
    assert (t["pdfs"], t["pages"], t["vector_pages"], t["views"]) == (2, 2, 1, 3)
    assert t["views_by_kind"] == {"floor_plan": 1, "ceiling_plan": 1, "key_plan": 1}
    assert t["floor_plans"] == {"built": 1}
    assert t["quality"] == {"Medium": 1}
    assert t["rooms"] == {"plans_with_rooms": 1, "rooms": 1, "named": 0} and t["before_after"] == 0
    rows = list(csv.DictReader(open(out / "coverage.csv", encoding="utf-8")))
    plan = [r for r in rows if r["kind"] == "floor_plan"][0]
    assert (plan["job"], plan["sheet"], plan["status"], plan["quality"], plan["has_dwg"], plan["rooms"]) == (
        "SO-1", "A-101", "built", "Medium", "yes", "1")
    assert any(r["sheet"] == "S-1" and r["status"].startswith("not a vector PDF") for r in rows)
    assert not (out / "models").exists()  # models are not kept unless asked
    assert "floor plans" in open(out / "summary.md", encoding="utf-8").read()


# ---------- imperial scales (the coverage run: 384 of them on the SO jobs, 2026-12-19) ----------

@pytest.mark.parametrize("text,expected", [
    ("1:50", ("1:50", 50)),
    ("SCALE: 1:100", ("1:100", 100)),
    ('SCALE  1/4"=1\'-0"', ('1/4"=1\'-0"', 48)),
    ('1/8" = 1\'-0"', ('1/8"=1\'-0"', 96)),
    ('3/16"=1\'-0"', ('3/16"=1\'-0"', 64)),
    ("1″ = 1′-0″", ('1"=1\'-0"', 12)),
    ('1 1/2" = 1\'-0"', ('1 1/2"=1\'-0"', 8)),
    ('3" = 1\'-0"', ('3"=1\'-0"', 4)),
    ('1" = 20\'', ('1"=20\'', 240)),
    ('SCALE: 1"=20\'-0"', ('1"=20\'-0"', 240)),
    ("N.T.S.", ("N.T.S", None)),
    ("NOT TO SCALE", ("NOT TO SCALE", None)),
    ('12\'-6"', None),
    ('1/4" GYP. BOARD', None),
    ("1:5000000", None),
])
def test_parse_scale(text, expected):
    from model3d.views import parse_scale
    assert parse_scale(text) == expected


def test_find_views_reads_an_imperial_scale(tmp_path):
    p = str(tmp_path / "imp.pdf")
    doc = fitz.open(); pg = doc.new_page(width=600, height=400)
    pg.draw_rect(fitz.Rect(40, 40, 460, 270), color=(0, 0, 0), width=0.5)
    pg.insert_text((60, 290), "PARTIAL PLAN: BASEMENT", fontsize=12)
    pg.insert_text((60, 300), 'SCALE  1/4"=1\'-0"', fontsize=8)
    doc.save(p)
    with open_page(p, 0) as page:
        (v,) = find_views(page)
    assert (v.title, v.kind, v.ratio, v.scale_text) == ("PARTIAL PLAN: BASEMENT", "floor_plan", 48, '1/4"=1\'-0"')


@pytest.mark.parametrize("title,kind", [
    ("NEW PARAPET @ ELEVATED DECK", "elevation"),
    ("EXTERIOR CLADDING CONNECTION", "elevation"),
    ("WINDOW HEAD AT LEVEL 3", "elevation"),
    ("PARTIAL LEVEL 4 KEYPLAN", "key_plan"),
    ("SINGLE LINE DIAGRAM", "other"),
    ("PARTIAL LEVEL 4 POWER AND SYSTEMS LAYOUT", "floor_plan"),
    ("N", "other"),
])
def test_classify_view_details_keyplans_and_layouts(title, kind):
    # from the coverage run on the SO jobs (2026-12-19): details built as floor plans, KEYPLAN in one word
    assert classify_view(title, has_walls=True) == kind


# ---------- #4 rooms with names and areas ----------

def make_rooms_sheet(path, right=("STORAGE", "2NU102")):
    """600 x 400 pt at 1:50 (17.64 mm a point). Filled walls on A-WALL around (60,60)-(440,240) and
    a partition at x 245-255 with a 52 pt doorway (y 140-192) and its door on A-DOOR. Tags on
    A-AREA-IDEN: OFFICE 2NU101 (left), STORAGE 2NU102 (right); a dimension and a door tag that
    are not room names; a third tag outside the building."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    door = doc.add_ocg("A-DOOR", on=True)
    tag = doc.add_ocg("A-AREA-IDEN", on=True)
    dims = doc.add_ocg("A-ANNO-DIMS", on=True)
    iden = doc.add_ocg("A-ANNO-IDEN", on=True)
    anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    for r in [(50, 50, 450, 60), (50, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240),
              (245, 60, 255, 140), (245, 192, 255, 240)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    sh = page.new_shape()  # door: hinge (250, 140), closed tip (250, 192), open tip (302, 140)
    sh.draw_bezier((250, 192), (250 + K * 52, 192), (302, 140 + K * 52), (302, 140))
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.draw_rect(fitz.Rect(250, 138, 302, 142))
    sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.commit()
    page.insert_text((120, 140), "OFFICE", fontsize=8, oc=tag)
    page.insert_text((124, 150), "2NU101", fontsize=6, oc=tag)
    page.insert_text((320, 170), right[0], fontsize=8, oc=tag)
    if right[1]:
        page.insert_text((326, 180), right[1], fontsize=6, oc=tag)
    page.insert_text((330, 220), "1370", fontsize=6, oc=dims)
    page.insert_text((90, 200), "D1", fontsize=6, oc=iden)
    page.insert_text((90, 215), "2A1", fontsize=6)  # an equipment tag with no layer, not a room number
    page.insert_text((470, 150), "CORRIDOR", fontsize=8, oc=tag)
    page.draw_rect(fitz.Rect(40, 40, 520, 270), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 2", fontsize=14)
    page.insert_text(fitz.Point(70, 302), "SCALE: 1 : 50", fontsize=9)
    doc.save(path)
    return path


def test_find_rooms_names_and_measures_each_room(tmp_path):
    from model3d.openings import find_doors
    from model3d.rooms import find_rooms
    from model3d.walls import build_walls
    p = make_rooms_sheet(str(tmp_path / "rooms.pdf"))
    mm = 50 * 25.4 / 72
    with open_page(p, 0) as page:
        region = [40 / 600, 40 / 400, 520 / 600, 270 / 400]
        clip = fitz.Rect(40, 40, 520, 270)
        model = build_walls(page, region, mm_per_pt=mm)
        doors = find_doors(page, clip, mm, walls=model.footprint)
        rooms = find_rooms(page, clip, mm, model.footprint, doors=doors)
    assert len(doors) == 1
    got = sorted((r.name, r.number, round(r.area_m2, 1)) for r in rooms)
    # 185 x 180 pt inside the walls on each side of the partition
    assert got == [("OFFICE", "2NU101", 10.4), ("STORAGE", "2NU102", 10.4)]


def test_find_rooms_keeps_an_untagged_room_unnamed(tmp_path):
    from model3d.rooms import find_rooms
    from shapely.geometry import box as sbox
    p = str(tmp_path / "blank.pdf")
    doc = fitz.open(); doc.new_page(width=600, height=400); doc.save(p)
    walls = sbox(50, 50, 450, 250).difference(sbox(60, 60, 440, 240))
    with open_page(p, 0) as page:
        (room,) = find_rooms(page, fitz.Rect(40, 40, 520, 270), 17.64, walls)
    assert (room.name, room.number) == ("", "") and room.area_m2 == pytest.approx(380 * 180 * 17.64 ** 2 / 1e6, rel=1e-3)


def test_build_model_writes_rooms_to_the_report_csv_model_and_viewer(tmp_path):
    import csv
    from model3d.build_model import main
    p = make_rooms_sheet(str(tmp_path / "rooms.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", repr(40 / 600), repr(40 / 400), repr(520 / 600), repr(270 / 400),
                 "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["rooms"]["count"] == 2 and rep["rooms"]["named"] == 2
    # 2 x 185 x 180 pt, plus each room's half of the doorway up to the closed leaf (52 x 3.6 pt)
    assert rep["rooms"]["total_m2"] == pytest.approx(2 * (185 * 180 + 52 * 3.6) * 17.639 ** 2 / 1e6, abs=0.01)
    rows = list(csv.DictReader(open(out / "rooms.csv", encoding="utf-8")))
    assert [(r["number"], r["name"]) for r in rows] == [("2NU101", "OFFICE"), ("2NU102", "STORAGE")]
    assert "rooms" in trimesh.load(str(out / "model.glb")).geometry
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert "OFFICE" in html and "2NU102" in html and "Rooms (2)" not in html  # count comes from the legend data
    assert '"rooms"' in html


# ---------- #7 counters stop being walls ----------

def make_counter_sheet(path):
    """1:50. A wall on A-WALL (50,50)-(450,60); a counter block on A-FLOR-CASE (100,60)-(214,94)
    (2.0 x 0.6 m) whose front edge is drawn on A-WALL too, as a 34 pt x 2 pt filled strip that
    lies on the counter."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    case = doc.add_ocg("A-FLOR-CASE", on=True)
    page.draw_rect(fitz.Rect(50, 50, 450, 60), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    page.draw_rect(fitz.Rect(100, 60, 214, 94), color=(0, 0, 0), width=0.5, oc=case)
    page.draw_rect(fitz.Rect(100, 92, 214, 94), color=None, fill=(0.3, 0.3, 0.3), oc=wall)  # counter edge
    doc.save(path)
    return path


def test_build_walls_drops_wall_pieces_lying_on_casework(tmp_path):
    from model3d.openings import find_fixtures
    from model3d.walls import build_walls
    p = make_counter_sheet(str(tmp_path / "counter.pdf"))
    mm = 50 * 25.4 / 72
    with open_page(p, 0) as page:
        blocks = [b.polygon for b in find_fixtures(page, fitz.Rect(0, 0, 600, 400), mm) if b.category == "casework"]
        plain = build_walls(page, [0, 0, 1, 1], mm_per_pt=mm)
        model = build_walls(page, [0, 0, 1, 1], mm_per_pt=mm, casework=blocks)
    assert len(blocks) == 1
    # without the blocks the counter's edge pairs with the wall face 32 pt (565 mm) away: the whole
    # counter becomes a 0.6 m thick wall, as the AI check saw on UHN-000015 (2026-12-18)
    assert plain.footprint.area >= 400 * 10 + 114 * 32
    assert model.footprint.area == pytest.approx(400 * 10)  # the wall behind the counter stays
    assert model.source_counts["on_casework"] >= 2  # the edge strip and the pair it made


def test_build_walls_keeps_a_wall_stub_as_long_as_the_counter_in_front_of_it(tmp_path):
    from shapely.geometry import box as sbox
    from model3d.walls import build_walls
    p = str(tmp_path / "stub.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(100, 50, 214, 60), color=None, fill=(0.3, 0.3, 0.3), oc=wall)  # 2 m x 176 mm
    doc.save(p)
    with open_page(p, 0) as page:
        model = build_walls(page, [0, 0, 1, 1], mm_per_pt=17.639, casework=[sbox(100, 60, 214, 94)])
    assert model.footprint.area == pytest.approx(114 * 10) and model.source_counts["on_casework"] == 0


# ---------- #6 real heights from the sheet's own text ----------

@pytest.mark.parametrize("text,layer,metres", [
    ("2440 AFF", "", 2.44), ("CLG 2700", "", 2.7), ("CH=2600", "", 2.6), ("+2440", "A-CLNG-IDEN", 2.44),
    ("2440", "A-CLNG-TEXT", 2.44), ('8\'-0" A.F.F.', "", 2.438), ("9' - 6\"", "A-CLG-HGHT", 2.896),
    ("2440", "", None),           # a bare number off a ceiling layer: could be anything
    ('8\'-0"', "", None),         # a bare dimension
    ("1200MM AFF", "", None),     # a receptacle's mounting height, not a ceiling
    ("2440", "A-ANNO-DIMS", None),
])
def test_ceiling_tag_value(text, layer, metres):
    from model3d.heights import ceiling_tag_m
    got = ceiling_tag_m(text, layer)
    assert (got is None) if metres is None else got == pytest.approx(metres, abs=0.002)


def make_heights_sheet(path):
    """A ceiling plan with three CLG tags (two 2700, one 2440) and a door schedule whose HEIGHT
    column reads 2134, 2134, 2440 under a DOOR SCHEDULE title; a note with a height elsewhere."""
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    page.draw_rect(fitz.Rect(40, 40, 300, 250), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    for x, y, t in [(80, 100, "CLG 2700"), (180, 120, "CLG 2700"), (120, 200, "CLG 2440")]:
        page.insert_text((x, y), t, fontsize=6)
    page.insert_text((60, 268), "REFLECTED CEILING PLAN", fontsize=12)
    page.insert_text((60, 280), "1:50", fontsize=8)
    page.insert_text((340, 60), "DOOR SCHEDULE", fontsize=10)
    for x, t in [(340, "NO."), (380, "WIDTH"), (430, "HEIGHT"), (480, "TYPE")]:
        page.insert_text((x, 80), t, fontsize=6)
    for i, (n, w, h) in enumerate([("D1", "915", "2134"), ("D2", "915", "2134"), ("D3", "1830", "2440")]):
        y = 95 + 12 * i
        for x, t in [(340, n), (380, w), (432, h), (480, "A")]:
            page.insert_text((x, y), t, fontsize=6)
    page.insert_text((340, 300), "MOUNT RECEPTACLES AT 450 AFF", fontsize=6)
    doc.save(path)
    return path


def test_sheet_heights_reads_ceiling_tags_and_the_door_schedule(tmp_path):
    from model3d.heights import sheet_heights
    p = make_heights_sheet(str(tmp_path / "h.pdf"))
    with open_page(p, 0) as page:
        h = sheet_heights(page, find_views(page))
    assert h["ceiling_m"] == pytest.approx(2.7) and h["ceiling_tags"] == 3
    assert "2 of 3 ceiling tags" in h["ceiling_source"]
    assert h["door_m"] == pytest.approx(2.134) and "door schedule" in h["door_source"]


def test_sheet_heights_says_nothing_found_on_a_plain_sheet(detail_sheet):
    from model3d.heights import sheet_heights
    with open_page(detail_sheet, 0) as page:
        h = sheet_heights(page, find_views(page))
    assert h["ceiling_m"] is None and h["door_m"] is None


def test_build_sheet_builds_to_the_heights_the_sheet_gives(detail_sheet, tmp_path):
    from model3d.build_sheet import build_sheet
    p = str(tmp_path / "tall.pdf")
    doc = fitz.open(detail_sheet); page = doc[0]
    for x, y in [(490, 90), (520, 150)]:
        page.insert_text((x, y), "CLG 2700", fontsize=5)  # inside view 2, the ceiling plan
    page.insert_text((300, 330), "DOOR SCHEDULE", fontsize=8)
    page.insert_text((360, 345), "HEIGHT", fontsize=5)
    for i in range(2):
        page.insert_text((362, 357 + 9 * i), "2032", fontsize=5)
    doc.save(p)
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False)
    folder = tmp_path / "out" / s["views"][0]["folder"] / "3d"
    rep = json.load(open(folder / "report.json", encoding="utf-8"))
    assert rep["height_m"] == pytest.approx(2.7) and rep["doors"]["head_m"] == pytest.approx(2.032)
    assert "ceiling plan" in rep["heights"]["wall_source"] and "door schedule" in rep["heights"]["door_source"]
    walls = trimesh.load(str(folder / "model.glb")).geometry["walls"]
    assert walls.bounds[1][1] == pytest.approx(2.7)


def test_build_sheet_says_heights_are_defaults_when_the_sheet_gives_none(detail_sheet, tmp_path):
    from model3d.build_sheet import build_sheet
    s = build_sheet(detail_sheet, str(tmp_path / "out"), check=False, preview=False)
    rep = json.load(open(tmp_path / "out" / s["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["height_m"] == 3.0 and rep["heights"]["wall_source"].startswith("default 3.0 m")
    assert rep["heights"]["door_source"].startswith("default 2.134 m")


LEVELS = {"levels": {"Level 2": {"elevation_m": 3.5052, "printed": "+11' - 6\"", "marks": 12, "sheets": 2},
                     "Level 3": {"elevation_m": 7.0104, "printed": "+23' - 0\"", "marks": 16, "sheets": 5}},
          "dropped": {}}


def test_a_floor_takes_its_storey_height_and_elevation_from_the_jobs_level_marks(detail_sheet, tmp_path):
    # learning/46: no floor plan prints its height; the job's section sheets print every level's
    import ifcopenshell
    from model3d.build_sheet import build_sheet
    s = build_sheet(detail_sheet, str(tmp_path / "out"), check=False, preview=False, levels=LEVELS)
    folder = tmp_path / "out" / s["views"][0]["folder"] / "3d"
    rep = json.load(open(folder / "report.json", encoding="utf-8"))
    assert rep["height_m"] == pytest.approx(3.5052)
    assert rep["heights"]["wall_source"].startswith("storey height from the level marks: Level 2 +11' - 6\"")
    assert rep["storey"] == {"name": "Level 2", "elevation_m": pytest.approx(3.5052),
                             "elevation_source": "Level 2 +11' - 6\" (level marks on 2 sheet(s) of the job)"}
    assert s["views"][0]["storey"]["height_m"] == pytest.approx(3.5052)
    st = ifcopenshell.open(str(folder / "model.ifc")).by_type("IfcBuildingStorey")[0]
    assert st.Name == "Level 2" and st.Elevation == pytest.approx(3.5052)
    parts = json.load(open(folder / "model_parts.json", encoding="utf-8"))
    assert parts["storey"] == "Level 2" and parts["wall_height_m"] == pytest.approx(3.5052) and parts["walls"]
    assert rep["frame"]["mm_per_pt"] == pytest.approx(rep["mm_per_pt"], abs=1e-3)


def test_a_storey_whose_level_above_is_not_printed_keeps_the_default_height(detail_sheet, tmp_path):
    from model3d.build_sheet import build_sheet
    only = {"levels": {"Level 2": LEVELS["levels"]["Level 2"]}, "dropped": {}}
    s = build_sheet(detail_sheet, str(tmp_path / "out"), check=False, preview=False, levels=only)
    rep = json.load(open(tmp_path / "out" / s["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["height_m"] == 3.0 and "the level above Level 2 is not printed" in rep["heights"]["wall_source"]
    assert rep["storey"]["elevation_m"] == pytest.approx(3.5052)


def test_build_sheet_reads_the_level_marks_of_the_job_it_is_given(detail_sheet, tmp_path):
    from test_model3d_levels import _section_sheet
    from model3d.build_sheet import main
    job = tmp_path / "job"
    job.mkdir()
    _section_sheet(str(job / "S-301.pdf"))
    _section_sheet(str(job / "S-302.pdf"))  # a level needs two marks that agree
    assert main([detail_sheet, "--out-root", str(tmp_path / "out"), "--no-check", "--no-preview",
                 "--levels-from", str(job)]) == 0
    reps = list((tmp_path / "out").glob("*/3d/report.json"))
    rep = json.load(open(reps[0], encoding="utf-8"))
    assert rep["height_m"] == pytest.approx(3.5052) and rep["storey"]["elevation_m"] == pytest.approx(3.5052)


# ---------- #5 before and after ----------

def _walls_mm(partition_x):
    from shapely.geometry import box as sbox
    return [sbox(0, 0, 6000, 150), sbox(0, 2850, 6000, 3000), sbox(0, 0, 150, 3000), sbox(5850, 0, 6000, 3000),
            sbox(partition_x, 150, partition_x + 100, 2850)]


def test_register_finds_how_far_one_plan_sits_from_the_other():
    from shapely import affinity
    from model3d.compare import register
    before = _walls_mm(2000)
    after = [affinity.translate(p, 1234, -567) for p in before]
    (dx, dy), score = register(before, after)
    assert (dx, dy) == (pytest.approx(-1234, abs=25), pytest.approx(567, abs=25)) and score > 0.9


def test_compare_walls_splits_kept_removed_and_new():
    from shapely import affinity
    from model3d.compare import compare_walls
    before = _walls_mm(2000)
    after = [affinity.translate(p, 500, 300) for p in _walls_mm(4000)]  # the partition moves 2 m
    c = compare_walls(before, after)
    assert c["shift_mm"] == [pytest.approx(-500, abs=25), pytest.approx(-300, abs=25)]
    assert c["areas_m2"]["demolished"] == pytest.approx(0.27, abs=0.03)  # 100 x 2700 mm
    assert c["areas_m2"]["new"] == pytest.approx(0.27, abs=0.03)
    assert c["areas_m2"]["kept"] == pytest.approx(2 * 0.9 + 2 * 0.45 - 4 * 0.0225, abs=0.05)


@pytest.mark.parametrize("a,b,paired", [
    ("PROCEDURE ROOM 2NU293 - DEMO", "PROCEDURE ROOM 2NU293 - NEW CONSTRUCTION", True),
    ("LEVEL 2 DEMOLITION PLAN", "LEVEL 2 CONSTRUCTION PLAN", True),
    ("EXISTING FLOOR PLAN - LEVEL 3", "PROPOSED FLOOR PLAN - LEVEL 3", True),
    ("LEVEL 2 DEMOLITION PLAN", "LEVEL 3 CONSTRUCTION PLAN", False),
    ("FLOOR PLAN - LEVEL 2", "FLOOR PLAN - LEVEL 3", False),
])
def test_before_after_pairs(a, b, paired):
    from model3d.compare import before_after
    got = before_after(a, b)
    assert (got is not None) == paired
    if paired:
        assert got == (a, b)
        assert before_after(b, a) == (a, b)  # the before view first, whichever comes first


def _sheet_with_partition(path, partition_x):
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    for r in [(50, 50, 450, 60), (50, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240),
              (partition_x, 60, partition_x + 8, 240)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    doc.save(path)
    return path


def test_build_compare_makes_one_model_with_before_and_after_buttons(tmp_path):
    from model3d.build_model import main as build
    from model3d.compare import main as compare
    for name, x in [("before", 200), ("after", 320)]:
        pdf = _sheet_with_partition(str(tmp_path / f"{name}.pdf"), x)
        assert build([pdf, "--box", "0.05", "0.1", "0.8", "0.65", "--printed-scale", "1:50",
                      "--out", str(tmp_path / name / "3d")]) == 0
    out = tmp_path / "both"
    assert compare([str(tmp_path / "before"), str(tmp_path / "after"), "--out", str(out)]) == 0
    c = json.load(open(out / "3d" / "compare.json", encoding="utf-8"))
    part = 8 * 180 * 17.639 ** 2 / 1e6  # the 8 x 180 pt partition
    assert c["areas_m2"]["demolished"] == pytest.approx(part, rel=0.1) and c["areas_m2"]["new"] == pytest.approx(part, rel=0.1)
    geoms = trimesh.load(str(out / "3d" / "model.glb")).geometry
    assert {"walls", "demolished", "new"} <= set(geoms)
    html = open(out / "3d" / "viewer.html", encoding="utf-8").read()
    assert 'id="preset-Before"' in html and 'id="preset-After"' in html and "Walls removed" in html
    assert (out / "3d" / "preview_3d.png").exists()


def test_build_sheet_pairs_a_demo_view_with_its_new_construction_view(tmp_path):
    from model3d.build_sheet import build_sheet
    p = str(tmp_path / "pair.pdf")
    doc = fitz.open(); page = doc.new_page(width=900, height=400)
    wall = doc.add_ocg("A-WALL", on=True); anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    for x0, part, title in [(20, 150, "ROOM 101 - DEMO"), (460, 250, "ROOM 101 - NEW CONSTRUCTION")]:
        for r in [(30, 50, 400, 60), (30, 240, 400, 250), (30, 60, 40, 240), (390, 60, 400, 240), (part, 60, part + 8, 240)]:
            page.draw_rect(fitz.Rect(r[0] + x0, r[1], r[2] + x0, r[3]), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
        page.draw_rect(fitz.Rect(x0 + 10, 40, x0 + 420, 270), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
        page.insert_text((x0 + 30, 288), title, fontsize=14)
        page.insert_text((x0 + 30, 302), "SCALE: 1:50", fontsize=9)
    doc.save(p)
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False)
    assert [v["status"] for v in s["views"]] == ["built", "built"]
    (c,) = s["compare"]
    assert c["folder"] == "pair_view1-vs-view2_1-50"
    assert (tmp_path / "out" / c["folder"] / "3d" / "viewer.html").exists()
    assert c["areas_m2"]["demolished"] > 0.4 and c["areas_m2"]["new"] > 0.4


# ---------- #1 accuracy against the DWG ----------

def make_room_dxf(path, with_partition=True):
    """Inches ($INSUNITS 1): a 240 x 120 in room with 6 in walls on A-WALL (two closed polylines),
    a partition at x 120 in a block on A-WALL, furniture on I-FURN (not walls)."""
    import ezdxf
    doc = ezdxf.new("R2018")
    doc.header["$INSUNITS"] = 1
    msp = doc.modelspace()
    msp.add_lwpolyline([(0, 0), (240, 0), (240, 120), (0, 120)], close=True, dxfattribs={"layer": "A-WALL"})
    msp.add_lwpolyline([(6, 6), (234, 6), (234, 114), (6, 114)], close=True, dxfattribs={"layer": "A-WALL"})
    if with_partition:
        blk = doc.blocks.new("PART")
        blk.add_line((0, 0), (0, 108), dxfattribs={"layer": "A-WALL"})
        blk.add_line((4, 0), (4, 108), dxfattribs={"layer": "A-WALL"})
        msp.add_blockref("PART", (118, 6), dxfattribs={"layer": "A-WALL"})
    msp.add_lwpolyline([(30, 30), (60, 30), (60, 50), (30, 50)], close=True, dxfattribs={"layer": "I-FURN"})
    doc.saveas(path)
    return path


def _room_walls_mm(scale=1.0, dx=0.0, dy=0.0, partition=True):
    from shapely.geometry import box as sbox
    i = 25.4 * scale
    ws = [sbox(0, 0, 240 * i, 6 * i), sbox(0, 114 * i, 240 * i, 120 * i), sbox(0, 0, 6 * i, 120 * i),
          sbox(234 * i, 0, 240 * i, 120 * i)] + ([sbox(118 * i, 6 * i, 122 * i, 114 * i)] if partition else [])
    from shapely import affinity
    return [affinity.translate(w, dx, dy) for w in ws]


def test_dxf_walls_reads_wall_layers_inside_blocks_in_mm(tmp_path):
    from model3d.accuracy import dxf_walls
    lines = dxf_walls(make_room_dxf(str(tmp_path / "r.dxf")))
    total = sum(l.length for l in lines)
    # outer 720 in + inner 672 in + partition 2 x 108 in, no furniture
    assert total == pytest.approx((720 + 672 + 216) * 25.4, rel=1e-6)


def test_measure_against_dwg_lines_up_and_scores_a_model(tmp_path):
    from model3d.accuracy import dxf_walls, measure
    lines = dxf_walls(make_room_dxf(str(tmp_path / "r.dxf")))
    m = measure(_room_walls_mm(dx=-5000, dy=12000), lines)
    assert m["scale_found"] == 1.0 and m["rotation_deg"] == 0
    assert m["precision"] > 0.97 and m["recall"] > 0.97 and m["median_offset_mm"] < 15
    missing = measure(_room_walls_mm(dx=-5000, dy=12000, partition=False), lines)
    assert missing["precision"] > 0.97 and 0.8 < missing["recall"] < 0.92  # the partition is 216 of 1608 in


def test_measure_says_when_the_model_scale_is_wrong(tmp_path):
    from model3d.accuracy import dxf_walls, measure
    lines = dxf_walls(make_room_dxf(str(tmp_path / "r.dxf")))
    m = measure(_room_walls_mm(scale=2.0, dx=300, dy=300), lines)  # read at 1:48 when it was 1:96
    assert m["scale_found"] == 0.5 and m["precision"] > 0.95


def test_accuracy_end_to_end_a_pdf_model_against_its_dxf(tmp_path):
    import ezdxf
    from model3d.accuracy import main as accuracy
    from model3d.build_model import main as build
    pdf = make_rooms_sheet(str(tmp_path / "A-101.pdf"))
    assert build([pdf, "--box", repr(40 / 600), repr(40 / 400), repr(520 / 600), repr(270 / 400),
                  "--printed-scale", "1:50", "--out", str(tmp_path / "m" / "3d")]) == 0
    doc = ezdxf.new("R2018"); doc.header["$INSUNITS"] = 4; msp = doc.modelspace()
    k = 50 * 25.4 / 72
    for x0, y0, x1, y1 in [(50, 50, 450, 60), (50, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240),
                           (245, 60, 255, 140), (245, 192, 255, 240)]:
        msp.add_lwpolyline([(x0 * k, -y0 * k), (x1 * k, -y0 * k), (x1 * k, -y1 * k), (x0 * k, -y1 * k)],
                           close=True, dxfattribs={"layer": "A-WALL"})
    doc.saveas(str(tmp_path / "A-101.dxf"))
    out = tmp_path / "acc"
    assert accuracy(["--model", str(tmp_path / "m" / "3d"), "--dxf", str(tmp_path / "A-101.dxf"), "--out", str(out)]) == 0
    (r,) = json.load(open(out / "accuracy.json", encoding="utf-8"))
    assert r["scale_found"] == 1.0 and r["rotation_deg"] == 0
    assert r["precision"] > 0.95 and r["recall"] > 0.95 and r["median_offset_mm"] < 20
    assert "Precision" in open(out / "summary.md", encoding="utf-8").read()


def test_compare_walls_leaves_out_walls_only_one_view_reaches():
    from shapely import affinity
    from shapely.geometry import box as sbox
    from model3d.compare import compare_walls
    before = _walls_mm(2000) + [sbox(8000, 0, 8100, 3000)]  # a corridor wall the after view does not show
    after = [affinity.translate(p, 500, 300) for p in _walls_mm(4000)]
    windows = (sbox(-500, -500, 9000, 3500), affinity.translate(sbox(-500, -500, 6500, 3500), 500, 300))
    c = compare_walls(before, after, windows=windows)
    assert c["areas_m2"]["demolished"] == pytest.approx(0.27, abs=0.03)  # the moved partition only
    assert c["compared_m2"] == pytest.approx(7.0 * 4.0, abs=0.1)


@pytest.mark.parametrize("text,on_tag,number", [
    ("2NU293", True, True), ("2NU293", False, True), ("14-224", False, True), ("14-C01", True, True),
    ("W3-405", True, True), ("W4-302C", True, True), ("W-100-S1", True, True), ("W.200-S1", True, True),
    ("101", True, True), ("101", False, False), ("2A1", False, False), ("D15", False, False),
    ("OFFICE", True, False), ("1370", False, False),
])
def test_room_number_like(text, on_tag, number):
    # the HPHA job numbers its rooms W3-405, W4-302C (coverage run, 2026-12-19)
    from model3d.rooms import room_number_like
    assert room_number_like(text, on_tag) == number


# ---------- views with no frame (52 floor plans in the coverage run, 2026-12-19) ----------

def make_frameless_sheet(path):
    """900 x 500 pt, a border, a title block right of a separator at x 850. Two views with no frame:
    A (walls 60-360 x 60-300, a note right of them) and B (walls 480-820 x 80-300), each titled
    under its walls; 1/4"=1'-0"."""
    doc = fitz.open(); page = doc.new_page(width=900, height=500)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(10, 10, 890, 490), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(850, 10), fitz.Point(850, 490), color=(0, 0, 0), width=1)
    page.insert_text((855, 450), "A-301", fontsize=12)
    for x0, y0, x1, y1 in [(60, 60, 360, 66), (60, 294, 360, 300), (60, 60, 66, 300), (354, 60, 360, 300),
                           (480, 80, 820, 86), (480, 294, 820, 300), (480, 80, 486, 300), (814, 80, 820, 300)]:
        page.draw_rect(fitz.Rect(x0, y0, x1, y1), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    page.insert_text((363, 200), "NOTE", fontsize=6)  # 3 pt from the wall: within g (4.5 pt here)
    page.insert_text((60, 330), "PARTIAL PLAN: BASEMENT", fontsize=12)
    page.insert_text((60, 342), 'SCALE  1/4"=1\'-0"', fontsize=8)
    page.insert_text((500, 330), "PARTIAL PLAN: ROOF", fontsize=12)
    page.insert_text((500, 342), 'SCALE  1/4"=1\'-0"', fontsize=8)
    doc.save(path)
    return path


def test_find_views_finds_a_view_with_no_frame_from_its_drawing(tmp_path):
    p = make_frameless_sheet(str(tmp_path / "nf.pdf"))
    with open_page(p, 0) as page:
        views = {v.title: v for v in find_views(page)}
    a, b = views["PARTIAL PLAN: BASEMENT"], views["PARTIAL PLAN: ROOF"]
    ax0, ay0, ax1, ay1 = a.region[0] * 900, a.region[1] * 500, a.region[2] * 900, a.region[3] * 500
    bx0, by0, bx1, by1 = b.region[0] * 900, b.region[1] * 500, b.region[2] * 900, b.region[3] * 500
    assert ax0 <= 60 and ay0 <= 60 and ax1 >= 380 and ay1 >= 300 and ax1 < 480   # walls and note, not B
    assert bx0 <= 480 and by0 <= 80 and bx1 >= 820 and by1 >= 300 and bx1 < 850  # not the title block
    assert a.region_source == "drawing above the title" and a.kind == "floor_plan"


def test_build_sheet_builds_a_view_with_no_frame(tmp_path):
    from model3d.build_sheet import build_sheet
    p = make_frameless_sheet(str(tmp_path / "nf.pdf"))
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False)
    assert [v["status"] for v in s["views"]] == ["built", "built"]
    assert s["views"][0]["folder"].endswith("_1-48")


def test_a_frameless_view_stops_at_its_neighbours_scale_line(tmp_path):
    # HPHA-06790: a demolition plan, its floor plan and an elevation side by side in one cell; the
    # neighbours' titles were not read as views, so only their scale lines mark where they are
    doc = fitz.open(); page = doc.new_page(width=900, height=500)
    wall = doc.add_ocg("A-WALL", on=True)
    for x0 in (60, 240, 420):
        for r in [(x0, 100, x0 + 150, 104), (x0, 296, x0 + 150, 300), (x0, 100, x0 + 4, 300), (x0 + 146, 100, x0 + 150, 300)]:
            page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
        page.draw_line(fitz.Point(x0 + 150, 200), fitz.Point(x0 + 185, 200), color=(0, 0, 0), width=0.5)  # leaders join them
    page.insert_text((60, 330), "N1.430 DEMOLITION PLAN", fontsize=12)
    page.insert_text((60, 342), '1/8" = 1\'-0"', fontsize=8)
    page.insert_text((240, 330), "N1.430 FLOOR PLAN", fontsize=7)  # small: not read as a title
    page.insert_text((240, 342), '1/8" = 1\'-0"', fontsize=8)
    page.insert_text((420, 342), '1/8" = 1\'-0"', fontsize=8)
    p = str(tmp_path / "row.pdf"); doc.save(p)
    with open_page(p, 0) as pg:
        (v,) = [v for v in find_views(pg) if v.title == "N1.430 DEMOLITION PLAN"]
    assert v.region[0] * 900 <= 60 and v.region[2] * 900 >= 210 and v.region[2] * 900 < 240


def test_a_divider_line_just_above_a_title_does_not_end_the_view(tmp_path):
    # HPHA-06811: each cell has a long divider line a few points above its title
    p = make_frameless_sheet(str(tmp_path / "nf.pdf"))
    doc = fitz.open(p)
    doc[0].draw_line(fitz.Point(20, 310), fitz.Point(840, 310), color=(0, 0, 0), width=0.5)  # ~8 pt above the title
    p2 = str(tmp_path / "div.pdf"); doc.save(p2)
    with open_page(p2, 0) as page:
        views = {v.title: v for v in find_views(page)}
    a = views["PARTIAL PLAN: BASEMENT"]
    assert a.region is not None and a.region[1] * 500 <= 60 and a.region[3] * 500 >= 300


def test_a_frameless_view_stops_at_a_label_beside_it_higher_up(tmp_path):
    # HPHA-06811: the big plan in the next cell is titled higher up than this view, and a leader
    # line joins the two drawings
    doc = fitz.open(); page = doc.new_page(width=900, height=500)
    wall = doc.add_ocg("A-WALL", on=True)
    for r in [(60, 60, 300, 64), (60, 296, 300, 300), (60, 60, 64, 300), (296, 60, 300, 300),
              (400, 40, 800, 44), (400, 196, 800, 200), (400, 40, 404, 200), (796, 40, 800, 200)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    page.draw_line(fitz.Point(300, 150), fitz.Point(400, 150), color=(0, 0, 0), width=0.5)  # joins them
    page.insert_text((400, 225), "LEVEL 2 FLOOR PLAN", fontsize=12)
    page.insert_text((400, 237), '1/16" = 1\'-0"', fontsize=8)
    page.insert_text((60, 330), "PARTIAL LEVEL 0 PLAN", fontsize=12)
    page.insert_text((60, 342), '1/4" = 1\'-0"', fontsize=8)
    p = str(tmp_path / "hi.pdf"); doc.save(p)
    with open_page(p, 0) as pg:
        v = [v for v in find_views(pg) if v.title == "PARTIAL LEVEL 0 PLAN"][0]
    assert v.region is not None and v.region[0] * 900 <= 60 and 300 <= v.region[2] * 900 < 400


def test_a_frameless_view_stops_at_another_views_frame(tmp_path):
    # VH-32644: the rigging plan has no frame; the hoarding plan beside it has one, and drawing
    # runs from one into the other
    doc = fitz.open(); page = doc.new_page(width=900, height=500)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(30, 30, 330, 320), color=(0.5, 0.5, 0.5), width=0.5)  # the framed view's frame
    for r in [(60, 60, 300, 64), (60, 280, 300, 284), (60, 60, 64, 284), (296, 60, 300, 284),
              (420, 80, 700, 84), (420, 280, 700, 284), (420, 80, 424, 284), (696, 80, 700, 284)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for x0, x1 in ((200, 320), (320, 420)):  # a leader in two pieces (a long one would be a separator)
        page.draw_line(fitz.Point(x0, 200), fitz.Point(x1, 200), color=(0, 0, 0), width=0.5)
    page.insert_text((40, 340), "PHASE 2 HOARDING PLAN", fontsize=12)
    page.insert_text((40, 352), '1/4" = 1\'-0"', fontsize=8)
    page.insert_text((560, 320), "VARIAN RIGGING PLAN", fontsize=12)
    page.insert_text((560, 332), '1/4" = 1\'-0"', fontsize=8)
    p = str(tmp_path / "fr.pdf"); doc.save(p)
    with open_page(p, 0) as pg:
        views = {v.title: v for v in find_views(pg)}
    v = views["VARIAN RIGGING PLAN"]
    assert views["PHASE 2 HOARDING PLAN"].region_source == "frame"
    assert v.region is not None and 330 <= v.region[0] * 900 <= 420 and v.region[2] * 900 >= 700


# ---------- the caliper takes an imperial printed scale as the cross-check (coverage, 2026-12-19) ----------

def test_title_scale_reads_imperial_scales():
    from model3d.calibrate import title_scale
    assert title_scale('PARTIAL PLAN  SCALE: 1/8" = 1\'-0"   DETAIL 1 1/2"=1\'-0"  KEY 1:500') == [8, 96, 500]


def test_calibrate_one_axis_of_imperial_dimensions_confirmed_by_the_printed_scale(tmp_path):
    # 11 HPHA plans: their dimensions agree, all along one axis; the printed 1/4"=1'-0" was not read
    from model3d.calibrate import calibrate
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    dims = doc.add_ocg("A-ANNO-DIMS", on=True)
    # at 1:48 one point is 16.93 mm: 10'-0" (3048 mm) is 180 pt, 5'-0" is 90 pt
    for y, x1, text in [(100, 280, "10'-0\""), (160, 190, "5'-0\"")]:
        page.draw_line(fitz.Point(100, y), fitz.Point(x1, y), color=(0, 0, 0), width=0.3, oc=dims)
        for x in (100, x1):
            page.draw_line(fitz.Point(x, y - 4), fitz.Point(x, y + 4), color=(0, 0, 0), width=0.3, oc=dims)
        page.insert_text(((100 + x1) / 2 - 12, y - 3), text, fontsize=6, oc=dims)
    page.insert_text((100, 300), 'SCALE: 1/4" = 1\'-0"', fontsize=8)
    p = str(tmp_path / "imp_dims.pdf"); doc.save(p)
    cal = calibrate(fitz.open(p)[0], None)
    assert cal.ok and cal.mm_per_pt == pytest.approx(48 * 25.4 / 72, rel=0.01)
    assert "1:48" in cal.reason


def test_scale_source_says_when_the_dimensions_were_read_but_did_not_confirm(tmp_path):
    # the coverage run said "no dimensions to measure" on plans whose dimensions were read along one
    # axis only, at another scale (HPHA-06846: 1:98.6 against a printed 1:48)
    from model3d.build_model import main
    from model3d.quality import grade_model
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    dims = doc.add_ocg("A-ANNO-DIMS", on=True)
    for y, x1, text in [(100, 280, "10'-0\""), (160, 190, "5'-0\"")]:
        page.draw_line(fitz.Point(100, y), fitz.Point(x1, y), color=(0, 0, 0), width=0.3, oc=dims)
        for x in (100, x1):
            page.draw_line(fitz.Point(x, y - 4), fitz.Point(x, y + 4), color=(0, 0, 0), width=0.3, oc=dims)
        page.insert_text(((100 + x1) / 2 - 12, y - 3), text, fontsize=6, oc=dims)
    p = str(tmp_path / "unconfirmed.pdf"); doc.save(p)
    out = tmp_path / "run"
    main([p, "--box", "0", "0", "1", "1", "--printed-scale", "1:96", "--out", str(out)])
    src = json.load(open(out / "report.json", encoding="utf-8"))["scale_source"]
    assert src.startswith("printed 1:96 (its dimensions do not confirm a scale: ") and "one" not in src[:20]
    q = grade_model(scale_source=src, metrics_ok=True, walls_closed=True, footprint_ratio=1.0)
    assert q["reasons"] == ["scale from the printed label only (the view's dimensions do not confirm it)"]


# ---------- review of the UHN-000026 view 2 viewer (2026-12-21) ----------

def test_grid_layout_puts_the_5_m_lines_on_metre_lines():
    # the 5 m grid was 25 m wide, an odd size, so its lines fell half a metre off the 1 m lines
    from model3d.export import grid_layout
    bounds = (-0.001, 12.404, -9.551, 0.416)  # UHN-000026 view 2: x0, x1, z0, z1 in metres
    g = grid_layout(*bounds)

    def lines(part, axis):
        p = g[part]
        step = p["size"] / p["divisions"]
        return [p["centre"][axis] - p["size"] / 2 + i * step for i in range(p["divisions"] + 1)]

    assert g["minor"]["size"] / g["minor"]["divisions"] == 1 and g["major"]["size"] / g["major"]["divisions"] == 5
    for axis, (lo, hi) in enumerate([bounds[:2], bounds[2:]]):
        minor, major = lines("minor", axis), lines("major", axis)
        assert all(v == pytest.approx(round(v)) for v in minor)
        assert all(v / 5 == pytest.approx(round(v / 5)) for v in major)
        assert min(minor) <= lo and max(minor) >= hi and min(major) <= lo and max(major) >= hi


def test_viewer_draws_its_grid_from_the_layout(tmp_path):
    glb = write_glb(extrude([Polygon([(0, 0), (4000, 0), (4000, 100), (0, 100)])], height_m=3.0), str(tmp_path / "m.glb"))
    html = open(write_viewer(glb, str(tmp_path / "v.html")), encoding="utf-8").read()
    assert "const GRID = {" in html and "GRID.major.size" in html and "size5" not in html


def test_wall_length_estimate_follows_the_walls_not_the_median_thickness():
    # area / median thickness made 122 m of the 52 m of walls in UHN-000026 view 2: its 0.47 m
    # outside wall counted four times over
    from shapely.geometry import box as sbox
    from model3d.walls import WallModel
    walls = sbox(0, 0, 10000, 120).union(sbox(0, 1000, 5000, 1460))  # 10 m x 120 mm and 5 m x 460 mm
    m = WallModel(footprint=walls, mm_per_pt=1.0, clip=None, thickness_pt=[120.0] * 3)
    assert m.stats()["wall_length_m_est"] == pytest.approx(15.0, abs=0.7)


def test_line_pairs_reaching_past_a_filled_wall_are_dropped():
    # UHN-000026: a filled wall's face paired with a line 0.4-0.6 m beyond it made solid 3 m blocks
    # on open floor (a washroom corner, a soiled-utility corner, a recess)
    from shapely.geometry import box as sbox
    from model3d.walls import drop_pairs_across_fills
    fill = sbox(0, 0, 400, 7)
    across = sbox(0, 0, 400, 30)   # 7 pt of fill, then 23 pt of floor
    on_fill = sbox(0, 0, 400, 7)   # the filled wall's own outline
    plain = sbox(0, 100, 400, 107)  # a wall drawn as two lines with no fill
    padded = sbox(100, 0, 107, 60)  # an unfilled wall meeting the filled one, its end padded into it
    kept, dropped = drop_pairs_across_fills([across, on_fill, plain, padded], fill)
    assert [k.bounds for k in kept] == [on_fill.bounds, plain.bounds, padded.bounds] and dropped == 1


def test_find_windows_leaves_sills_and_frames_out(tmp_path):
    # UHN-000026: each window was five glass sheets: glass, both sill lines, and the frame at each jamb
    p = str(tmp_path / "win.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    lines = {"A-GLAZ-GLAS-1": [((300, 55), (380, 55))], "A-Glaz-Sill-1": [((300, 62), (380, 62))],
             "A-Glaz-Sill-Extr-1": [((300, 47), (380, 47))],
             "A-GLAZ-FRAM-1": [((300, 44), (300, 64)), ((380, 44), (380, 64))]}
    for name, segs in lines.items():
        oc = doc.add_ocg(name, on=True)
        for a, b in segs:
            page.draw_line(fitz.Point(*a), fitz.Point(*b), oc=oc)
    doc.save(p)
    with open_page(p, 0) as pg:
        panes = find_windows(pg, None, MM_PER_PT_1_50)
    assert len(panes) == 1 and panes[0].bounds == pytest.approx((300, 54.3, 380, 55.7), abs=0.1)


def test_opening_cutter_goes_through_a_wall_thicker_than_the_median():
    # a window in a 470 mm wall, glass near the outside face: a cut of the median 122 mm wall depth
    # left the inner part of the wall standing across the window
    from shapely.geometry import box as sbox
    from model3d.openings import opening_cutter
    wall = sbox(0, 50, 400, 77)       # 27 pt (476 mm) thick
    beyond = sbox(0, 97, 400, 104)    # another wall 20 pt inside: not part of this opening
    pane = sbox(100, 51.5, 180, 52.5)
    x0, y0, x1, y1 = opening_cutter(pane, 7.0, walls=wall.union(beyond)).bounds
    assert (x0, x1) == pytest.approx((100, 180), abs=0.01)
    assert y0 <= 50 and 77 <= y1 < 97


def make_note_sheet(path):
    """1:50. Filled walls around (50,50)-(450,250); two counters on A-FLOR-CASE against the top wall,
    A (100-214) and B (300-414), 0.6 m deep. A red As-Built note "MILLWORK WAS DISPOSED" with a
    leader (and arrowhead) to counter A; a note "NEW MILLWORK" with a leader to counter B."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    case = doc.add_ocg("A-FLOR-CASE", on=True)
    asb = doc.add_ocg("As-Built", on=True)
    for r in [(50, 50, 450, 57), (50, 243, 450, 250), (50, 57, 57, 243), (443, 57, 450, 243)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for x in (100, 300):
        page.draw_rect(fitz.Rect(x, 57, x + 114, 91), color=(0, 0, 0), width=0.5, oc=case)
    red = (1, 0, 0.25)
    for text, (x, y), tip in [("MILLWORK WAS DISPOSED", (110, 180), (157, 91)),
                              ("NEW MILLWORK", (310, 180), (357, 91))]:
        page.insert_text((x, y), text, fontsize=8, color=red, oc=asb)
        end = x + fitz.get_text_length(text, fontsize=8) + 1
        sh = page.new_shape()
        sh.draw_polyline([(end, y - 3), (end + 20, y - 3), tip])
        sh.finish(color=red, width=0.7, oc=asb, closePath=False)
        sh.draw_polyline([tip, (tip[0] - 2, tip[1] + 6), (tip[0] + 2, tip[1] + 6), tip])
        sh.finish(color=red, fill=red, width=0.7, oc=asb)
        sh.commit()
    doc.save(path)
    return path


def test_removal_notes_flag_the_block_their_leader_points_at(tmp_path):
    # UHN-000026: "MILLWORK WAS DISPOSED" pointed at two counters the model still built
    from model3d.openings import find_removal_notes, removed_by_notes
    p = make_note_sheet(str(tmp_path / "note.pdf"))
    with open_page(p, 0) as page:
        blocks = find_fixtures(page, None, MM_PER_PT_1_50)
        notes = find_removal_notes(page, None)
    assert [n.text for n in notes] == ["MILLWORK WAS DISPOSED"]
    removed = removed_by_notes(blocks, notes, MM_PER_PT_1_50)
    assert [(b.polygon.bounds[0], text) for b, text in removed] == [(pytest.approx(100, abs=1), "MILLWORK WAS DISPOSED")]


def test_build_model_leaves_out_what_a_note_says_was_removed(tmp_path):
    from model3d.build_model import main
    p = make_note_sheet(str(tmp_path / "note.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", "0", "0", "1", "1", "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["fixtures"] == {"casework": 1}
    assert rep["removed_by_note"] == [{"category": "casework", "note": "MILLWORK WAS DISPOSED"}]
    case = trimesh.load(str(out / "model.glb")).geometry["casework"]
    assert case.bounds[0][0] == pytest.approx((300 - 50) * MM_PER_PT_1_50 / 1000, abs=0.05)  # only B is built


def test_viewer_info_names_the_wall_area_and_can_be_scrolled(detail_sheet, tmp_path):
    # "area_m2" (the walls' footprint) read as a floor area; the card took no clicks, so it could
    # not be scrolled and a measuring click on it went through to the model
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([detail_sheet, "--box", "0.0667", "0.1", "0.7667", "0.675", "--printed-scale", "1:50", "--out", str(out)]) == 0
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert '"wall_area_m2"' in html and '"area_m2"' not in html
    info_css = html[html.index("#info{"):]
    assert "pointer-events:none" not in info_css[:info_css.index("}")]


# ---------- fire separations and exit routes, read through the sheet's own legend (2026-12-21) ----------

BLUE = (0, 0, 1)


def make_fire_sheet(path, legend=True, dashed_route=False):
    """600 x 400 pt at 1:50. Filled walls around (50,50)-(450,250) and a partition at x 245-252 with a
    doorway (y 140-192). As HPHA-06806 draws it: a thick blue dashed line on A-DETAIL LINE along the
    partition (the fire separation) tagged "1 HR / F.R.R."; a thin blue line on A-HIDDEN through the
    doorway (the travel distance) with its length 17'-7"; "EXIT" by the east wall. The legend (outside
    the plan, x > 460) says what each line means."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    detail = doc.add_ocg("A-DETAIL LINE", on=True)
    hidden = doc.add_ocg("A-HIDDEN", on=True)
    for r in [(50, 50, 450, 57), (50, 243, 450, 250), (50, 57, 57, 243), (443, 57, 450, 243),
              (245, 57, 252, 140), (245, 192, 252, 243)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for y in range(57, 243, 13):  # the separation, drawn dashed as separate short lines
        page.draw_line(fitz.Point(248.5, y), fitz.Point(248.5, min(y + 10, 243)), color=BLUE, width=1.4, oc=detail)
    page.insert_text((258, 105), "1 HR", fontsize=6)
    page.insert_text((258, 112), "F.R.R.", fontsize=6)
    sh = page.new_shape()
    if dashed_route:  # 9 pt dashes, 4.7 pt gaps, as HPHA-06806 draws its travel distance
        import math
        for a, b in [((100, 200), (230, 166)), ((230, 166), (400, 166))]:
            L = math.dist(a, b)
            u = ((b[0] - a[0]) / L, (b[1] - a[1]) / L)
            t = 0.0
            while t < L:
                e = min(t + 9, L)
                sh.draw_line(fitz.Point(a[0] + u[0] * t, a[1] + u[1] * t), fitz.Point(a[0] + u[0] * e, a[1] + u[1] * e))
                t += 13.7
    else:
        sh.draw_polyline([(100, 200), (230, 166), (400, 166)])
    sh.finish(color=BLUE, width=0.27, oc=hidden, closePath=False)
    sh.commit()
    page.insert_text((300, 160), "17'-7\"", fontsize=6)
    page.insert_text((410, 200), "EXIT", fontsize=6)
    if legend:
        page.insert_text((470, 290), "LEGEND", fontsize=8)
        for x in (470, 481):
            page.draw_line(fitz.Point(x, 302), fitz.Point(x + 8, 302), color=BLUE, width=1.4, oc=detail)
        page.insert_text((495, 305), "1 HR FRR", fontsize=6)
        page.draw_line(fitz.Point(470, 317), fitz.Point(490, 317), color=BLUE, width=0.27, oc=hidden)
        page.insert_text((495, 320), "TRAVEL DISTANCE", fontsize=6)
    doc.save(path)
    return path


FIRE_BOX = [repr(40 / 600), repr(40 / 400), repr(460 / 600), repr(260 / 400)]


def test_read_legend_pairs_each_symbol_with_its_label(tmp_path):
    from model3d.legend import read_legend
    p = make_fire_sheet(str(tmp_path / "fire.pdf"))
    with open_page(p, 0) as page:
        rows = read_legend(page)
    got = [(r.label, r.layer, r.color, round(r.width, 2)) for r in rows]
    assert got == [("1 HR FRR", "A-DETAIL LINE", (0.0, 0.0, 1.0), 1.4), ("TRAVEL DISTANCE", "A-HIDDEN", (0.0, 0.0, 1.0), 0.27)]


def test_build_model_shows_the_walls_a_fire_separation_runs_along(tmp_path):
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    fire = json.load(open(out / "report.json", encoding="utf-8"))["fire"]
    assert fire["separation"] == "1 HR FRR" and fire["tags"] == ["1 HR F.R.R."]
    assert fire["separation_m"] == pytest.approx(186 * MM_PER_PT_1_50 / 1000, rel=0.03)  # the line, gaps and all
    assert 0.29 <= fire["rated_wall_m2"] <= 0.45  # the partition (7 x 134 pt), a little of the walls it meets
    rated = trimesh.load(str(out / "model.glb")).geometry["fire_separation"]
    x0, x1 = rated.bounds[:, 0]
    partition_x = (245 - 50) * MM_PER_PT_1_50 / 1000  # model x starts at the walls' west edge
    assert partition_x - 0.3 <= x0 and x1 <= partition_x + 7 * MM_PER_PT_1_50 / 1000 + 0.3
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert "Fire separations (1 HR FRR)" in html and "1 HR F.R.R." in html and '"part": "fire_separation"' in html


def test_build_model_draws_the_exit_route_on_the_floor_with_its_length(tmp_path):
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    fire = json.load(open(out / "report.json", encoding="utf-8"))["fire"]
    assert fire["egress"] == "TRAVEL DISTANCE"
    assert fire["exit_route_m"] == pytest.approx((134.37 + 170) * MM_PER_PT_1_50 / 1000, rel=0.02)
    assert fire["travel_distances"] == ["17'-7\""] and fire["exits"] == ["EXIT"]
    route = trimesh.load(str(out / "model.glb")).geometry["egress"]
    y0, y1 = route.bounds[:, 1]
    assert 0.008 < y0 < y1 < 0.03  # on the floor, above the plan and the room colours
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert "Exit routes (TRAVEL DISTANCE)" in html and '"part": "egress"' in html
    assert "(window.__viewer.parts[t.part] || [])" in html  # each label shows with its own part


def test_a_sheet_without_a_fire_legend_gets_no_fire_parts(tmp_path):
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"), legend=False)
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    assert "fire" not in json.load(open(out / "report.json", encoding="utf-8"))
    assert not {"fire_separation", "egress"} & set(trimesh.load(str(out / "model.glb")).geometry)


# ---------- viewer layout: one folding info card, labels that do not pile up (2026-12-21, second review) ----------

def _tiny_glb(tmp_path):
    from shapely.geometry import box as sbox
    from model3d.export import extrude, write_glb
    return write_glb(extrude([sbox(0, 0, 4000, 100)], height_m=3.0), str(tmp_path / "model.glb"))


def _labels_in(html):
    return json.loads(html.split("const LABELS = ", 1)[1].split(";\n", 1)[0])


def test_viewer_info_is_a_closed_summary_with_the_grade_not_raw_numbers(tmp_path):
    # HPHA-06806 view 5: the card printed the report's raw JSON (area_pt2, line_pairs ...) over a
    # third of the screen, and the quality card sat on top of it
    from model3d.export import write_viewer
    info = {"sheet": "HPHA-06806", "view": "LEVEL 3 - FIRE SEPARATION PLAN", "quality": "Medium",
            "scale": "printed 1:192", "wall_area_m2": 246.524, "area_pt2": 53734.7, "line_pairs": 1132,
            "fire_separation_m": 163.59}
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html"), info=info,
                             quality={"grade": "Medium", "reasons": ["scale from the printed label only"]}),
                encoding="utf-8").read()
    card = html[html.index('<details id="info"'):]
    assert " open" not in card[:card.index(">")]  # closed until asked for
    head = card[card.index("<summary"):card.index("</summary>")]
    assert "HPHA-06806" in head and "LEVEL 3 - FIRE SEPARATION PLAN" in head and "Medium" in head
    assert 'id="quality"' not in html  # one card, not two
    table = card[card.index("<table"):card.index("</table>")]
    assert "Wall footprint" in table and "246.5 m²" in table and "163.6 m" in table
    assert "area_pt2" not in table and "line_pairs" not in table
    assert "scale from the printed label only" in card
    assert '"area_pt2": 53734.7' in card[card.index("All numbers"):]  # nothing is lost


def test_viewer_cards_sit_above_the_labels(tmp_path):
    # room labels were drawn over the info card (HPHA-06806 view 2)
    import re
    from model3d.export import write_viewer
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html")), encoding="utf-8").read()
    z = lambda sel: int(re.search(re.escape(sel) + r"\{\{?[^}]*z-index:(\d+)", html).group(1))
    assert z(".card") > z(".rlabel")


def test_viewer_labels_come_most_important_first_and_skip_overlaps(tmp_path):
    from model3d.export import write_viewer
    labels = [{"title": "3.1 m²", "minor": True, "prio": 3.1, "pos": [0, 0, 0]},
              {"title": "OFFICE", "sub": "10.4 m²", "prio": 10010.4, "pos": [1, 0, 0]},
              {"title": "1 HR F.R.R.", "part": "fire_separation", "prio": 1e6, "pos": [2, 3, 0]}]
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html"), labels=labels),
                encoding="utf-8").read()
    got = _labels_in(html)
    assert [l["html"].split("<")[0] for l in got] == ["1 HR F.R.R.", "OFFICE", "3.1 m²"]
    assert got[2]["cls"] == "minor" and "cls" not in got[0]
    assert "overlaps(" in html  # a label that would cover one already placed is not shown


def test_build_model_puts_fire_labels_first_and_gives_unnamed_rooms_only_their_area(tmp_path):
    import re
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    html = open(out / "viewer.html", encoding="utf-8").read()
    labels = _labels_in(html)
    parts = [l["part"] for l in labels]
    assert "rooms" in parts and parts.index("rooms") > max(i for i, p in enumerate(parts) if p != "rooms")
    unnamed = [l for l in labels if l.get("cls") == "minor"]
    assert unnamed and all(re.fullmatch(r"[\d.]+ m²", l["html"]) for l in unnamed)
    card = html[html.index('<details id="info"'):]
    assert "Fire separation line" in card and "Exit routes" in card


def test_build_model_shows_exits_before_distances_before_rating_tags(tmp_path):
    # HPHA-06806 Level 3 in 3D: five "EX. 1 HR F.R.R." tags, placed first, hid STAIR A and STAIR E
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    import html
    fire = [html.unescape(l["html"].split("<")[0]) for l in _labels_in(open(out / "viewer.html", encoding="utf-8").read())
            if l["part"] != "rooms"]
    assert fire[0] == "EXIT" and fire[1] == "17'-7\""
    assert fire[2:] and all("HR" in l for l in fire[2:])  # the rating tags last


def test_viewer_info_says_none_drawn_for_a_route_the_plan_does_not_draw(tmp_path):
    # HPHA-06806 Level 2: the legend names TRAVEL DISTANCE, the plan draws none ("Exit routes 0.0 m")
    from model3d.export import write_viewer
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html"),
                             info={"fire_separation_m": 6.92, "exit_route_m": 0.0}), encoding="utf-8").read()
    table = html[html.index("<table"):html.index("</table>")]
    assert "<th>Exit routes</th><td>none drawn</td>" in table and "6.9 m" in table


def test_compare_viewer_card_names_the_sheet_once(tmp_path):
    # UHN-000026 view 1 vs 2: the card's heading was both long view titles, again in its rows
    from model3d.build_model import main as build
    from model3d.compare import main as compare
    for name, x in [("before", 200), ("after", 320)]:
        pdf = _sheet_with_partition(str(tmp_path / f"S-{name}.pdf"), x)
        assert build([pdf, "--box", "0.05", "0.1", "0.8", "0.65", "--printed-scale", "1:50",
                      "--out", str(tmp_path / name / "3d")]) == 0
    out = tmp_path / "both"
    assert compare([str(tmp_path / "before"), str(tmp_path / "after"), "--out", str(out)]) == 0
    html = open(out / "3d" / "viewer.html", encoding="utf-8").read()
    head = html[html.index('<details id="info"'):]
    head = head[head.index("<summary>"):head.index("</summary>")]
    assert "S-before" in head and "before / after" in head



# ---------- the Level 3 check (2026-12-21): dashed fire lines, doors drawn as straight segments, travel
# distances read as dimensions, curtain walls, the floor flickering through the plan, moving the view ----------

def test_a_dashed_exit_route_is_measured_and_drawn_whole(tmp_path):
    # HPHA-06806 Level 3: the route is 2 ft dashes with gaps; adding up the dashes gave 40.0 m for 58.8 m
    from model3d.build_model import main
    p = make_fire_sheet(str(tmp_path / "fire.pdf"), dashed_route=True)
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    fire = json.load(open(out / "report.json", encoding="utf-8"))["fire"]
    assert fire["exit_route_m"] == pytest.approx((134.37 + 170) * MM_PER_PT_1_50 / 1000, rel=0.03)
    route = trimesh.load(str(out / "model.glb")).geometry["egress"]
    route.merge_vertices()  # the glb keeps each face's own corners (flat colours)
    assert len(route.split(only_watertight=False)) == 1  # one strip, not one per dash


def _door_sheet(path, sweep_deg=90, zigzag=False, radius=50, leaf=True):
    """A door swing on A-DOORS drawn as 18 straight segments (as HPHA-06806 Levels 3 and 4 draw them):
    hinge (200, 150), radius 50 pt (882 mm at 1:50), with its leaf along the first radius."""
    import math
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    door = doc.add_ocg("A-DOORS", on=True)
    sh = page.new_shape()
    pts = [(200 + radius * math.cos(math.radians(sweep_deg * i / 18)), 150 + radius * math.sin(math.radians(sweep_deg * i / 18))) for i in range(19)]
    if zigzag:
        pts = [(150 + 5 * i, 150 + (8 if i % 2 else 0)) for i in range(19)]
    sh.draw_polyline(pts)
    sh.finish(color=(0, 0, 0), width=0.3, oc=door, closePath=False)
    if leaf:
        sh.draw_line(fitz.Point(200, 150), fitz.Point(200 + radius, 150))  # the leaf, drawn open
        sh.finish(color=(0, 0, 0), width=0.3, oc=door)
    sh.commit()
    doc.save(path)
    return path


def test_find_doors_reads_a_swing_drawn_as_straight_segments(tmp_path):
    from model3d.openings import find_doors
    with open_page(_door_sheet(str(tmp_path / "d.pdf")), 0) as page:
        doors = find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50)
    assert len(doors) == 1
    d = doors[0]
    assert d.hinge == pytest.approx((200, 150), abs=0.5) and d.radius_pt * MM_PER_PT_1_50 == pytest.approx(882, rel=0.02)
    assert d.leaf_source == "leaf" and d.open_tip == pytest.approx((250, 150), abs=0.5)


@pytest.mark.parametrize("kw", [{"zigzag": True}, {"sweep_deg": 270}])
def test_find_doors_leaves_other_segment_chains_alone(tmp_path, kw):
    from model3d.openings import find_doors
    with open_page(_door_sheet(str(tmp_path / "d.pdf"), **kw), 0) as page:
        assert find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50) == []


def test_build_model_does_not_read_a_travel_distance_as_a_dimension(tmp_path):
    # Level 3: the caliper measured 78'-0" and 83'-6" (route lengths) as dimensions, and the card said
    # "its dimensions do not confirm a scale"
    from model3d.build_model import main
    doc = fitz.open(make_fire_sheet(str(tmp_path / "fire0.pdf")))
    grid = doc.add_ocg("A-GRID", on=True)
    for x in (270, 350):  # lines crossing the route on both sides of its label, as walls do on Level 3
        doc[0].draw_line(fitz.Point(x, 150), fitz.Point(x, 180), color=(0, 0, 0), width=0.3, oc=grid)
    p = str(tmp_path / "fire.pdf")
    doc.save(p)
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert all(d["text"] != "17'-7\"" for d in rep["calibration"].get("dimensions", []))
    assert "no dimensions to measure" in rep["scale_source"]


def _curtain_sheet(path):
    """1:50. Walls on A-WALL on three sides of (50,50)-(450,250); the south side is a curtain wall as
    HPHA-06806 draws it: 17 x 7 pt (300 mm) mullions about every 64 pt on "Curtain Wall Mullions", thin
    panels between them on "Curtain Panels". Without the panels the room leaks out between the
    mullions."""
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    mull = doc.add_ocg("Curtain Wall Mullions", on=True)
    panel = doc.add_ocg("Curtain Panels", on=True)
    for r in [(50, 50, 450, 57), (50, 57, 57, 250), (443, 57, 450, 250)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    xs = [57, 121, 185, 249, 313, 377, 426]  # six panels: 5 x 47 pt and one of 32 pt
    for x in xs:
        page.draw_rect(fitz.Rect(x, 243, x + 17, 250), color=None, fill=(0.3, 0.3, 0.3), oc=mull)
    for a, b in zip(xs, xs[1:]):
        page.draw_rect(fitz.Rect(a + 17, 245.5, b, 247.5), color=(0.6, 0.6, 0.6), width=0.27, oc=panel)  # 35 mm, as drawn
    doc.save(path)
    return path


def test_curtain_panels_are_full_height_glass_that_closes_the_room(tmp_path):
    from model3d.build_model import main
    p = _curtain_sheet(str(tmp_path / "cw.pdf"))
    out = tmp_path / "run"
    assert main([p, "--box", repr(40 / 600), repr(40 / 400), repr(460 / 600), repr(260 / 400),
                 "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["windows"]["curtain_panels"] == 6 and rep["windows"]["openings_cut"] == 0  # the mullions stay whole
    # each panel is a thin outline: one pane, not one for each long side (Level 3 counted 134 for 67)
    assert rep["windows"]["curtain_wall_m"] == pytest.approx((5 * 47 + 32) * MM_PER_PT_1_50 / 1000, rel=0.03)
    assert rep["windows"]["count"] == 1  # one curtain wall, not a run per panel (HPHA-06807 Level 4 said 106)
    assert rep["rooms"]["count"] == 1
    glass = trimesh.load(str(out / "model.glb")).geometry["glass"]
    assert glass.bounds[0][1] == pytest.approx(0.0, abs=0.01) and glass.bounds[1][1] == pytest.approx(3.0, abs=0.01)


def test_overlay_draws_fire_separations_in_a_colour_of_their_own():
    from model3d.build_model import WALL_OVERLAY_RGB, overlay_legend
    colours = dict(overlay_legend({"fire_separation"}))
    assert sum((a - b) ** 2 for a, b in zip(colours["Fire separations"], WALL_OVERLAY_RGB)) ** 0.5 > 150


def test_viewer_keeps_the_plan_above_the_slab_on_a_large_floor(tmp_path):
    # Level 3 (75 m across), top view: the slab 2 mm below showed through half of the plan
    from model3d.export import write_viewer
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html")), encoding="utf-8").read()
    assert "logarithmicDepthBuffer: true" in html


def test_viewer_moves_like_a_map_in_top_view_and_zooms_where_you_point(tmp_path):
    from model3d.export import write_viewer
    html = open(write_viewer(_tiny_glb(tmp_path), str(tmp_path / "viewer.html")), encoding="utf-8").read()
    assert "controls.zoomToCursor = true" in html
    assert "controls.listenToKeyEvents(window)" in html  # arrow keys move the view
    assert "LEFT: THREE.MOUSE.PAN" in html and "LEFT: THREE.MOUSE.ROTATE" in html  # top view / 3D view
    assert "'dblclick'" in html  # a double click makes that point the centre to turn around
    assert 'id="hint"' in html and "right-drag" in html


def test_find_rooms_reads_names_from_a_names_layer_with_spaced_numbers(tmp_path):
    # HPHA-06806 Level 2: 35 rooms, none named; the names ("Office", "W2 305") are on A-NAMES-EXISTING
    from model3d.rooms import find_rooms
    from shapely.geometry import box as sbox
    p = str(tmp_path / "names.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    names = doc.add_ocg("A-NAMES-EXISTING", on=True)
    page.insert_text((200, 140), "Office", fontsize=6, oc=names)
    page.insert_text((200, 150), "W2 305", fontsize=6, oc=names)
    doc.save(p)
    walls = sbox(50, 50, 450, 250).difference(sbox(60, 60, 440, 240))
    with open_page(p, 0) as page:
        (room,) = find_rooms(page, fitz.Rect(40, 40, 520, 270), 17.64, walls)
    assert (room.name, room.number) == ("Office", "W2 305")


def test_find_doors_reads_a_swing_drawn_dashed_in_pieces(tmp_path):
    # HPHA-06806 Level 4 draws each swing dashed: separate pieces of 6 short segments, none a quarter
    # circle by itself, so only 3 of its doors were found
    import math
    from model3d.openings import find_doors
    p = str(tmp_path / "d.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    door = doc.add_ocg("A-DOORS", on=True)
    sh = page.new_shape()
    for a0 in (0, 24, 48, 72):  # four dashes of 18 degrees, gaps of 6
        pts = [(200 + 50 * math.cos(math.radians(a0 + 3 * i)), 150 + 50 * math.sin(math.radians(a0 + 3 * i))) for i in range(7)]
        sh.draw_polyline(pts)
        sh.finish(color=(1, 1, 0), width=0.3, oc=door, closePath=False)
    sh.draw_line(fitz.Point(200, 150), fitz.Point(250, 150))  # the leaf
    sh.finish(color=(0, 0, 0), width=0.3, oc=door)
    # a second, unrelated dashed arc of another circle: not joined to the first
    for a0 in (200, 230):
        pts = [(420 + 40 * math.cos(math.radians(a0 + 3 * i)), 300 + 40 * math.sin(math.radians(a0 + 3 * i))) for i in range(7)]
        sh.draw_polyline(pts)
        sh.finish(color=(1, 1, 0), width=0.3, oc=door, closePath=False)
    sh.commit(); doc.save(p)
    with open_page(p, 0) as page:
        doors = find_doors(page, fitz.Rect(100, 50, 500, 380), MM_PER_PT_1_50)
    assert len(doors) == 1
    d = doors[0]
    assert d.hinge == pytest.approx((200, 150), abs=0.5) and d.radius_pt == pytest.approx(50, rel=0.01)
    assert d.leaf_source == "leaf" and d.open_tip == pytest.approx((250, 150), abs=1.0)



def test_glazing_drawn_on_a_curtain_panel_is_that_panel(tmp_path):
    # HPHA-06806 Level 3: all 38 A-GLAZING panes lie on curtain panels; the glass was counted twice
    # (60 runs for 37) and each pane cut a window hole 0.9-2.1 m into the mullions beside it
    from model3d.build_model import main
    doc = fitz.open(_curtain_sheet(str(tmp_path / "cw0.pdf")))
    glaz = doc.add_ocg("A-GLAZING", on=True)
    xs = [57, 121, 185, 249, 313, 377, 426]
    for a, b in zip(xs, xs[1:]):
        doc[0].draw_line(fitz.Point(a + 14, 246.5), fitz.Point(b + 3, 246.5), color=(0, 0, 1), width=0.3, oc=glaz)
    p = str(tmp_path / "cw.pdf")
    doc.save(p)
    out = tmp_path / "run"
    assert main([p, "--box", repr(40 / 600), repr(40 / 400), repr(460 / 600), repr(260 / 400),
                 "--printed-scale", "1:50", "--out", str(out)]) == 0
    w = json.load(open(out / "report.json", encoding="utf-8"))["windows"]
    assert w["count"] == 1 and w["glass_pieces"] == 0 and w["openings_cut"] == 0



# ---------- the facility manager's model (2026-12-21): wide and half-drawn swings, fire doors, room pressures ----------

@pytest.mark.parametrize("leaf,found", [(True, 1), (False, 0)])
def test_find_doors_takes_a_swing_over_1500_mm_only_with_its_leaf(tmp_path, leaf, found):
    # HPHA-06806 Level 4: 13 swings of 1.51-1.69 m with their leaves drawn were left out
    from model3d.openings import find_doors
    with open_page(_door_sheet(str(tmp_path / "d.pdf"), radius=93.5, leaf=leaf), 0) as page:
        doors = find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50)
    assert len(doors) == found
    if found:
        assert doors[0].radius_pt * MM_PER_PT_1_50 == pytest.approx(1650, rel=0.02)


def _lone_dash_sheet(path, leaf=True):
    """One dash of a swing (0-27 degrees, 6 segments) about hinge (200, 150), radius 50 pt, as Level 4
    draws a swing whose other dash is hidden under a wall; with its leaf along 0 degrees."""
    import math
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    door = doc.add_ocg("A-DOORS", on=True)
    sh = page.new_shape()
    sh.draw_polyline([(200 + 50 * math.cos(math.radians(4.5 * i)), 150 + 50 * math.sin(math.radians(4.5 * i))) for i in range(7)])
    sh.finish(color=(1, 1, 0), width=0.3, oc=door, closePath=False)
    if leaf:
        sh.draw_line(fitz.Point(200, 150), fitz.Point(250, 150))
        sh.finish(color=(0, 0, 0), width=0.3, oc=door)
    sh.commit(); doc.save(path)
    return path


def test_find_doors_reads_a_lone_dash_with_its_leaf(tmp_path):
    from model3d.openings import find_doors
    with open_page(_lone_dash_sheet(str(tmp_path / "d.pdf")), 0) as page:
        (d,) = find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50)
    assert d.hinge == pytest.approx((200, 150), abs=1.0) and d.radius_pt == pytest.approx(50, rel=0.03)
    assert d.open_tip == pytest.approx((250, 150), abs=1.5) and d.closed_tip == pytest.approx((200, 200), abs=2.0)


def test_find_doors_leaves_a_lone_dash_without_a_leaf(tmp_path):
    from model3d.openings import find_doors
    with open_page(_lone_dash_sheet(str(tmp_path / "d.pdf"), leaf=False), 0) as page:
        assert find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50) == []


def _fm_sheet(tmp_path, legend=True):
    """The rooms sheet (OFFICE | STORAGE, a door in the partition between them) with what HPHA-06806
    Level 4 draws: a dashed 1 HR fire separation along the partition and across its door, OFFICE
    outlined as a pressurized room, room pressures "+10" (OFFICE) and "-5" (STORAGE), and a legend."""
    doc = fitz.open(make_rooms_sheet(str(tmp_path / "base.pdf")))
    page = doc[0]
    detail = doc.add_ocg("A-DETAIL LINE", on=True)
    mem = doc.add_ocg("A-MEMBRANE", on=True)
    for y in range(60, 240, 13):
        page.draw_line(fitz.Point(250, y), fitz.Point(250, min(y + 10, 240)), color=BLUE, width=1.4, oc=detail)
    for a, b in [((62, 62), (243, 62)), ((243, 62), (243, 238)), ((243, 238), (62, 238)), ((62, 238), (62, 62))]:
        page.draw_line(fitz.Point(*a), fitz.Point(*b), color=(1, 0, 1), width=0.84, oc=mem)
    page.insert_text((120, 170), "+10", fontsize=6)
    page.insert_text((330, 200), "-5", fontsize=6)
    if legend:
        page.insert_text((300, 320), "LEGEND", fontsize=8)
        for x in (300, 311):
            page.draw_line(fitz.Point(x, 332), fitz.Point(x + 8, 332), color=BLUE, width=1.4, oc=detail)
        page.insert_text((330, 335), "1 HR FRR", fontsize=6)
        page.draw_line(fitz.Point(300, 347), fitz.Point(320, 347), color=(1, 0, 1), width=0.84, oc=mem)
        page.insert_text((330, 350), "PRESSURIZED ROOMS", fontsize=6)
    p = str(tmp_path / "fm.pdf")
    doc.save(p)
    return p


ROOMS_BOX = [repr(40 / 600), repr(40 / 400), repr(520 / 600), repr(270 / 400)]


def test_build_model_flags_a_door_in_a_fire_separation(tmp_path):
    # a facility manager's first question: which doors are fire doors (a rating, a closer, an inspection)
    import csv
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([_fm_sheet(tmp_path), "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["fire"]["doors_in_separation"] == 1
    (row,) = list(csv.DictReader(open(out / "doors.csv", encoding="utf-8")))
    assert row["fire_separation"] == "yes" and int(row["width_mm"]) == pytest.approx(917, abs=10)
    assert (row["swings_into"], row["other_side"]) == ("STORAGE 2NU102", "OFFICE 2NU101")
    assert "fire_doors" in trimesh.load(str(out / "model.glb")).geometry
    card = open(out / "viewer.html", encoding="utf-8").read()
    assert "<th>Doors in fire separations</th><td>1</td>" in card


def test_build_model_reads_room_pressures_the_legend_names(tmp_path):
    import csv
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([_fm_sheet(tmp_path), "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rows = {r["name"]: r for r in csv.DictReader(open(out / "rooms.csv", encoding="utf-8"))}
    # a pressurized room is one the legend's line outlines: OFFICE; STORAGE's "-5" has no outline (HPHA-06806
    # Level 4: corridors that took in a room through an unclosed door read "-2.5 / -7", 10 % outlined)
    assert rows["OFFICE"]["pressure"] == "+10" and rows["STORAGE"]["pressure"] == ""
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["pressure"]["label"] == "PRESSURIZED ROOMS" and len(rep["pressure"]["rooms"]) == 1
    assert "pressurized" in trimesh.load(str(out / "model.glb")).geometry
    html = open(out / "viewer.html", encoding="utf-8").read()
    assert "<th>Pressurized rooms</th><td>1</td>" in html
    office = next(l for l in _labels_in(html) if l["html"].startswith("OFFICE"))
    assert "pressure +10" in office["html"]


def test_a_number_in_a_room_is_no_pressure_without_the_legend_row(tmp_path):
    import csv
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([_fm_sheet(tmp_path, legend=False), "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    assert all(not r["pressure"] for r in csv.DictReader(open(out / "rooms.csv", encoding="utf-8")))
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert "pressure" not in rep and "fire" not in rep


def test_find_doors_reads_a_swing_cut_short_by_the_views_edge(tmp_path):
    # UHN-000026 view 2: a door at the view's edge, its leaf drawn open and only the first 8 degrees of its
    # swing inside the view (3 short segments). Taken first for a leaf's end cap; it is the swing's start.
    # (A floor on a dash's turn would also drop real dashes at 1:48: 7-14 degrees on HPHA-06847.)
    from model3d.openings import find_doors
    p = str(tmp_path / "cut.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    door = doc.add_ocg("A-DOOR-SWNG", on=True)
    sh = page.new_shape()
    # as drawn there, moved by (-163.9, -1203.93): the leaf, a thin open rectangle from hinge (200, 150)
    sh.draw_polyline([(200, 150), (200, 201.87), (198.02, 201.87), (198.02, 150)])
    sh.finish(color=(0, 0, 0), width=0.3, oc=door, closePath=False)
    sh.draw_polyline([(192.98, 201.39), (195.32, 201.66), (197.66, 201.81), (200, 201.87)])  # the swing's start
    sh.finish(color=(0, 0, 0), width=0.3, oc=door, closePath=False)
    sh.commit(); doc.save(p)
    with open_page(p, 0) as page:
        (d,) = find_doors(page, fitz.Rect(100, 50, 400, 300), MM_PER_PT_1_50)
    assert d.hinge == pytest.approx((200, 150), abs=0.5) and d.open_tip == pytest.approx((200, 201.87), abs=0.5)
    assert d.closed_tip[0] < 160 and abs(d.closed_tip[1] - 150) < 2  # it closes toward the swing's side


def test_a_pressurized_rooms_outline_closes_it_where_no_wall_is_drawn(tmp_path):
    # HPHA-06806 Level 4: partitions of pressurized rooms off the wall layers; the corridor took the room in
    # (its "-2.5" read on a 450 m2 corridor). The legend's outline runs along them: it closes the room
    import csv
    from model3d.build_model import main
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True); mem = doc.add_ocg("A-MEMBRANE", on=True)
    for r in [(50, 50, 450, 60), (50, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for a, b in [((60, 62), (250, 62)), ((250, 62), (250, 238)), ((250, 238), (60, 238)), ((61, 238), (61, 62))]:
        page.draw_line(fitz.Point(*a), fitz.Point(*b), color=(1, 0, 1), width=0.84, oc=mem)
    page.insert_text((140, 150), "+10", fontsize=6)
    page.insert_text((300, 320), "LEGEND", fontsize=8)
    page.draw_line(fitz.Point(300, 332), fitz.Point(320, 332), color=(1, 0, 1), width=0.84, oc=mem)
    page.insert_text((330, 335), "PRESSURIZED ROOMS", fontsize=6)
    p = str(tmp_path / "p.pdf"); doc.save(p)
    out = tmp_path / "run"
    assert main([p, "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rows = list(csv.DictReader(open(out / "rooms.csv", encoding="utf-8")))
    assert len(rows) == 2 and sorted(r["pressure"] for r in rows) == ["", "+10"]



# ---------- the testing pass (2026-12-21): windows on window layers, door sides ----------

def _window_gap_sheet(path):
    """1:50. Walls on A-WALL around (50,50)-(450,250); the south wall stops at a window from x 200 to
    300 drawn as HPHA-06806 Level 2 draws its windows: two parallel lines on EX-WINDOW (frame and glass,
    4 pt apart) and the sill on EX-WINDOW SILL. Without the window the room leaks out through the gap."""
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True); win = doc.add_ocg("EX-WINDOW", on=True); sill = doc.add_ocg("EX-WINDOW SILL", on=True)
    for r in [(50, 50, 450, 60), (50, 240, 200, 250), (300, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for y in (243, 247):
        page.draw_line(fitz.Point(200, y), fitz.Point(300, y), color=(0.86, 0.86, 0.86), width=0.3, oc=win)
    page.draw_line(fitz.Point(200, 250), fitz.Point(300, 250), color=(1, 0, 0), width=0.3, oc=sill)
    doc.save(path)
    return path


def test_a_window_on_a_window_layer_is_one_pane_of_glass_and_closes_its_room(tmp_path):
    # HPHA-06806 Levels 1-2: windows on EX-WINDOW / A-WINDOW were not glass, so every room on the facade
    # leaked out through its window (Level 2: 40 rooms, 15 named; with them 61 and 36)
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([_window_gap_sheet(str(tmp_path / "w.pdf")), "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["rooms"]["count"] == 1
    assert rep["windows"]["window_panes"] == 1 and rep["windows"]["count"] == 1  # frame and glass lines: one pane
    assert rep["windows"]["openings_cut"] == 0  # the window sits in the wall's gap
    glass = trimesh.load(str(out / "model.glb")).geometry["glass"]
    assert glass.bounds[0][1] == pytest.approx(0.9, abs=0.01) and glass.bounds[1][1] == pytest.approx(2.1, abs=0.01)


def test_door_sides_finds_one_room_on_each_side_of_the_door():
    # doors.csv had a blank room where the far room is 0.36-0.74 m off (HPHA Level 4: past 1.5 x the wall),
    # and two nearest rooms could both be on one side
    from shapely.geometry import box as sbox
    from model3d.build_model import door_sides
    from model3d.openings import Door
    from model3d.rooms import Room
    mm = 10.0  # mm per pt
    d = Door(hinge=(100, 100), open_tip=(100, 190), closed_tip=(190, 100), radius_pt=90, swing_mid=(164, 164),
             layer="A-DOOR", leaf_source="leaf")  # opening along y = 100, swinging to y > 100
    into = Room(sbox(60, 100, 260, 300), 4.0, 8.0, name="OFFICE")
    beside = Room(sbox(300, 100, 400, 300), 1.0, 4.0, name="STORE")  # on the swing side too, but further
    far = Room(sbox(60, -200, 260, 40), 4.0, 8.0, name="CORRIDOR")  # 600 mm beyond the wall
    assert door_sides(d, [beside, far, into], mm) == (into, far)
    assert door_sides(d, [into], mm) == (into, None)


def _curtain_and_frame_sheet(path):
    """1:50. As _window_gap_sheet, but the south wall is thick (20 pt) and its gap holds a curtain panel on
    the outer face (y 248) while EX-WINDOW draws that opening's inner frame (y 232, 234): HPHA-06806 Levels
    3-4, where every A-WINDOW pane lay one wall's thickness off a curtain panel and the glass was counted twice."""
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True); win = doc.add_ocg("EX-WINDOW", on=True)
    cp = doc.add_ocg("Curtain Panels", on=True)
    for r in [(50, 50, 450, 60), (50, 230, 200, 250), (300, 230, 450, 250), (50, 60, 60, 230), (440, 60, 450, 230)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    for y in (232, 234):
        page.draw_line(fitz.Point(200, y), fitz.Point(300, y), color=(0.86, 0.86, 0.86), width=0.3, oc=win)
    page.draw_line(fitz.Point(200, 248), fitz.Point(300, 248), color=(0.5, 0.7, 0.9), width=0.3, oc=cp)
    doc.save(path)
    return path


def test_a_window_layer_frame_beside_a_curtain_panel_is_not_glass_twice(tmp_path):
    from model3d.build_model import main
    out = tmp_path / "run"
    assert main([_curtain_and_frame_sheet(str(tmp_path / "c.pdf")), "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    assert rep["windows"]["curtain_panels"] == 1
    assert rep["windows"]["window_panes"] == 0  # the frame of the curtain panel's own opening
    assert rep["windows"]["count"] == 1


# ---------- 2026-12-22: HPHA-06806 Level 3 found 30 of its ~70 rooms ----------

def test_solid_fills_on_a_wall_pattern_layer_are_walls_but_its_hatch_lines_are_not(tmp_path):
    # HPHA-06806 fills every wall on A-WALL PATTERN (681 fills on Level 3) and outlines it on A-WALL; the existing
    # exterior walls are 630 mm thick, past what a line pair may be, so without the fills the facade had holes
    from model3d.walls import build_walls
    p = str(tmp_path / "pat.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    pat = doc.add_ocg("A-WALL PATTERN", on=True)
    for r in [(50, 50, 450, 86), (50, 214, 450, 250), (50, 86, 86, 214), (414, 86, 450, 214)]:  # 36 pt = 635 mm
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.86, 0.86, 0.86), oc=pat)
    for x in range(100, 400, 3):  # a hatch drawn as lines on the same layer: 53 mm apart, the size of a thin wall
        page.draw_line(fitz.Point(x, 100), fitz.Point(x, 200), color=(0, 0, 0), width=0.2, oc=pat)
    doc.save(p)
    with open_page(p, 0) as pg:
        m = build_walls(pg, None, MM_PER_PT_1_50)
    assert m.source_counts["fill_polygons"] == 4 and m.source_counts["line_pairs"] == 0
    assert m.footprint.area == pytest.approx(400 * 36 * 2 + 128 * 36 * 2, rel=0.01)


# the walls and the closed-door line round one doorway of HPHA-06806 Level 3 (1:192), cut to a 40 x 22 pt window:
# the door line lies along the room's face of the wall and stops 1 pt short of the wall's corner, diagonally
L3_DOOR_WALLS = ("MULTIPOLYGON (((1026.8 2546.73, 1035 2546.73, 1035 2544.69, 1026.8 2544.69, 1026.8 2546.73)), "
                 "((995.48 2546.73, 995.48 2550.78, 995 2550.78, 995 2558.85, 995.48 2558.85, 995.48 2560, 997.49 2560, "
                 "997.49 2558.85, 997.49 2555.82, 997.49 2553.81, 997.49 2550.78, 997.49 2546.73, 997.52 2546.73, "
                 "1000.52 2546.73, 1000.52 2544.69, 997.52 2544.69, 995.45 2544.69, 995 2544.69, 995 2546.73, "
                 "995.45 2546.73, 995.48 2546.73)))")


def test_room_finding_seals_a_diagonal_gap_between_a_door_line_and_a_wall_corner():
    # a mitred (square) closing never seals a corner-to-corner gap: a square slips past both corners, so the
    # room and the corridor were one space and the corridor took the room with it to the outside
    from shapely import wkt
    from shapely.geometry import LineString, Point, box
    from shapely.ops import unary_union
    from model3d.rooms import close_gaps
    pt = 1 / (25.4 / 72 * 192)
    solid = unary_union([wkt.loads(L3_DOOR_WALLS),
                         LineString([(1025.81, 2547.18), (1001.57, 2547.18)]).buffer(25 * pt, cap_style=2)])
    closed = close_gaps(solid, 300 * pt)
    assert closed.contains(Point(1026.3, 2546.77))  # in the gap
    space = box(995, 2538, 1035, 2560).difference(closed)
    corridor = [g for g in space.geoms if g.contains(Point(1010, 2545.5))]
    room = [g for g in space.geoms if g.contains(Point(1010, 2555))]
    assert corridor and room and corridor[0] is not room[0]


def test_room_finding_keeps_a_rooms_square_corners():
    # the closing that seals gaps fills a room's corners with a curve; they are given back to the room
    from shapely.geometry import box
    from shapely.ops import unary_union
    from model3d.rooms import find_rooms
    mm = MM_PER_PT_1_50
    walls = unary_union([box(50, 50, 450, 60), box(50, 240, 450, 250), box(50, 60, 60, 240), box(440, 60, 450, 240)])
    (room,) = find_rooms(None, fitz.Rect(40, 40, 460, 260), mm, walls, spans=[])
    assert room.area_m2 == pytest.approx(380 * 180 * mm * mm / 1e6, rel=0.001)


# HPHA-06806 Level 3, a 1,231 mm door where the sheet draws it: its leaf drawn open as an open rectangle, its
# swing as two pieces of 6 segments (0-25 and 65-90 degrees) with a gap between
L3_LEAF = [(948.35, 1930.38), (930.17, 1930.38), (930.17, 1929.51), (948.35, 1929.51)]
L3_SWING = [[(948.35, 1912.2), (946.94, 1912.26), (945.5, 1912.41), (944.12, 1912.68), (942.74, 1913.07),
             (941.39, 1913.58), (940.4, 1914.03)],
            [(932.0, 1922.46), (931.55, 1923.42), (931.04, 1924.77), (930.65, 1926.15), (930.38, 1927.53),
             (930.2, 1928.97), (930.17, 1930.38)]]


def test_find_doors_reads_a_swing_drawn_in_pieces_far_from_the_sheets_origin(tmp_path):
    # Level 3 missed 36 such doors: the circle fitted to each piece, solved on raw coordinates near (950, 1930)
    # pt, came out 16.5 and 19.0 pt for an 18.2 pt leaf, too far apart to join; every point lies within 2 mm of
    # the leaf's circle. About the points' mean both pieces fit 17.3-17.5 pt and join; the two together fit 18.2
    from model3d.openings import find_doors
    p = str(tmp_path / "leaf.pdf")
    doc = fitz.open(); page = doc.new_page(width=1100, height=2000)
    door = doc.add_ocg("A-DOORS", on=True)
    page.draw_polyline([fitz.Point(*q) for q in L3_LEAF], color=(0.86, 0.86, 0.86), width=0.27, oc=door)
    for piece in L3_SWING:
        page.draw_polyline([fitz.Point(*q) for q in piece], color=(0.86, 0.86, 0.86), width=0.27, oc=door)
    # an elevator's sliding door: a leaf with no swing, which is no swing door
    page.draw_polyline([fitz.Point(1000, 1930.38), fitz.Point(1018.18, 1930.38), fitz.Point(1018.18, 1929.51),
                        fitz.Point(1000, 1929.51)], color=(0.86, 0.86, 0.86), width=0.27, oc=door)
    doc.save(p)
    mm = 25.4 / 72 * 192
    with open_page(p, 0) as pg:
        doors = find_doors(pg, fitz.Rect(0, 0, 1100, 2000), mm)
    assert len(doors) == 1
    d = doors[0]
    assert d.radius_pt * mm == pytest.approx(1231, abs=25)
    assert d.hinge == pytest.approx((948.35, 1930.0), abs=0.6)
    assert d.closed_tip == pytest.approx((948.35, 1912.2), abs=0.6)
    assert d.open_tip == pytest.approx((930.17, 1930.0), abs=0.6)


def test_a_views_frame_stops_at_the_border_drawn_round_it_and_its_title(tmp_path):
    # HPHA-06806: Level 3's viewport rectangle reaches 41 pt above the border drawn round the view and its title,
    # into the band where Level 1's plan ends, so a corner of Level 1's walls was built in Level 3's model
    p = str(tmp_path / "vp.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=500)
    vp = doc.add_ocg("A-VIEWPORT", on=True); border = doc.add_ocg("A-BORDER", on=True)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(20, 20, 460, 270), color=(0.5, 0.5, 0.5), width=0.3, oc=vp)
    page.draw_rect(fitz.Rect(36, 60, 464, 318), color=(0.3, 0.3, 0.3), width=1, oc=border)
    # this view's plan: its west wall stands 5 pt outside the border (HPHA-06806 Level 4's facade does)
    for r in [(31, 100, 37, 250), (31, 100, 300, 106), (31, 244, 300, 250), (294, 100, 300, 250)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    page.draw_rect(fitz.Rect(60, 30, 140, 40), color=None, fill=(0.3, 0.3, 0.3), oc=wall)  # the neighbour's, above
    page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 3", fontsize=14)
    page.insert_text(fitz.Point(70, 302), "SCALE: 1 : 50", fontsize=9)
    doc.save(p)
    with open_page(p, 0) as pg:
        (v,) = find_views(pg)
    assert v.region == pytest.approx([31 / 600, 60 / 500, 460 / 600, 270 / 500], abs=0.003)


def make_title_block_plan_sheet(path):
    """900 x 600 pt: one plan (walls on A-WALL, x 50-600) and a title block right of x 700 printing the sheet's
    title (LEVEL 3 FLOOR PLAN) and its scale ("SCALE:" over 1/8" = 1'-0"), as HPHA-06812/15/16 do; a key plan
    on A-WALL inside the title block."""
    doc = fitz.open(); page = doc.new_page(width=900, height=600)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(10, 10, 890, 590), color=(0, 0, 0), width=1)
    page.draw_line(fitz.Point(700, 10), fitz.Point(700, 590), color=(0, 0, 0), width=1)
    for r in [(50, 60, 600, 66), (50, 494, 600, 500), (50, 60, 56, 500), (594, 60, 600, 500), (300, 66, 305, 494)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    page.draw_rect(fitz.Rect(720, 100, 800, 160), color=None, fill=(0.3, 0.3, 0.3), oc=wall)  # key plan
    page.insert_text((710, 480), "LEVEL 3 FLOOR PLAN", fontsize=16)
    page.insert_text((710, 520), "SCALE:", fontsize=6)
    page.insert_text((720, 530), '1/8" = 1\'-0"', fontsize=6)
    page.insert_text((710, 570), "A-203", fontsize=14)
    doc.save(path)
    return path


def test_a_sheet_with_one_plan_and_its_scale_in_the_title_block_is_one_view(tmp_path):
    # HPHA-06812/15/16 (the Level 3, 6 and 7 floor plans) gave "no titled views found": no title under the plan
    p = make_title_block_plan_sheet(str(tmp_path / "tb.pdf"))
    with open_page(p, 0) as pg:
        (v,) = find_views(pg)
    assert (v.title, v.kind, v.ratio, v.region_source) == ("LEVEL 3 FLOOR PLAN", "floor_plan", 96, "sheet title block")
    x0, y0, x1, y1 = v.region[0] * 900, v.region[1] * 600, v.region[2] * 900, v.region[3] * 600
    assert x0 <= 50 and y0 <= 60 and x1 >= 600 and y1 >= 500 and x1 < 700  # the plan, not the title block


def test_a_stair_named_as_a_room_and_as_an_exit_is_labelled_once(tmp_path):
    # HPHA-06806 Level 3 showed "STAIR E" twice: its tag is the room's name and also an exit on the fire plan
    from model3d.build_model import main
    doc = fitz.open(make_rooms_sheet(str(tmp_path / "base.pdf"), right=("STAIR B", None)))
    page = doc[0]
    detail = doc.add_ocg("A-DETAIL LINE", on=True)
    for y in range(60, 240, 13):
        page.draw_line(fitz.Point(250, y), fitz.Point(250, min(y + 10, 240)), color=BLUE, width=1.4, oc=detail)
    page.insert_text((300, 320), "LEGEND", fontsize=8)
    page.draw_line(fitz.Point(300, 332), fitz.Point(320, 332), color=BLUE, width=1.4, oc=detail)
    page.insert_text((330, 335), "1 HR FRR", fontsize=6)
    hidden = doc.add_ocg("A-HIDDEN", on=True)  # the legend names an exit route, as Level 3's does
    page.draw_line(fitz.Point(300, 347), fitz.Point(320, 347), color=(0, 0.6, 0), width=0.27, dashes="[2 2] 0", oc=hidden)
    page.insert_text((330, 350), "TRAVEL DISTANCE", fontsize=6)
    p = str(tmp_path / "stair.pdf"); doc.save(p)
    out = tmp_path / "run"
    assert main([p, "--box", *ROOMS_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    assert json.load(open(out / "report.json", encoding="utf-8"))["fire"]["exits"] == ["STAIR B"]
    stair = [l for l in _labels_in(open(out / "viewer.html", encoding="utf-8").read()) if "STAIR B" in l["html"]]
    assert len(stair) == 1 and "m\u00b2" in stair[0]["html"]


def test_the_grade_counts_wall_pattern_fills_as_the_walls_hatch(tmp_path):
    # the walls used the A-WALL PATTERN fills, but the grade's own count did not, and said "walls from line pairs
    # only (no filled wall hatch to confirm them)" for HPHA-06806 Levels 2 and 3 (587 and 681 fills)
    from model3d.check_walls import measure_page
    p = str(tmp_path / "pat.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    pat = doc.add_ocg("A-WALL PATTERN", on=True)
    for r in [(50, 50, 450, 60), (50, 240, 450, 250), (50, 60, 60, 240), (440, 60, 450, 240)]:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.86, 0.86, 0.86), oc=pat)
    doc.save(p)
    with open_page(p, 0) as pg:
        m = measure_page(pg, [0.0, 0.0, 1.0, 1.0], MM_PER_PT_1_50)
    assert m["fill_polygons"] == 4


def test_wall_pattern_fills_do_not_turn_line_pair_walls_off():
    # fills on a wall's own layer mean the CAD draws walls as solids, so pairs with spread gaps are casework
    # (UHN-000064); HPHA's electrical layouts hatch only their new walls on A-WALL-PATT and draw every existing
    # wall as a line pair: counted as such fills, they turned the pairs off (HPHA-06913: 34 rooms -> 0)
    from model3d.pair_gate import decide_pairs
    spread = {"pair_rectangles": 500, "gap_peak_share": 0.2, "gap_share_150_600": 0.7}
    assert decide_pairs({**spread, "fill_polygons": 51, "pattern_fill_polygons": 51}).use_pairs is True
    assert decide_pairs({**spread, "fill_polygons": 51, "pattern_fill_polygons": 0}).use_pairs is False


def test_check_walls_counts_wall_pattern_fills_apart(tmp_path):
    from model3d.check_walls import measure_page
    p = str(tmp_path / "pat2.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    pat = doc.add_ocg("A-WALL-PATT", on=True); wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(50, 50, 450, 60), color=None, fill=(1, 0.67, 0.67), oc=pat)
    page.draw_rect(fitz.Rect(50, 240, 450, 250), color=None, fill=(0.3, 0.3, 0.3), oc=wall)
    doc.save(p)
    with open_page(p, 0) as pg:
        m = measure_page(pg, [0.0, 0.0, 1.0, 1.0], MM_PER_PT_1_50)
    assert (m["fill_polygons"], m["pattern_fill_polygons"]) == (2, 1)


def test_a_title_block_title_on_two_lines_is_read_whole(tmp_path):
    # HPHA-06833 titles itself "LEVEL 3 REFLECTED" over "CEILING PLAN", HPHA-06840 "LEVEL 4 DEMOLITION" over "PLAN"
    p = str(tmp_path / "tb2.pdf")
    doc = fitz.open(make_title_block_plan_sheet(str(tmp_path / "base.pdf")))
    page = doc[0]
    page.add_redact_annot(fitz.Rect(705, 462, 890, 486)); page.apply_redactions()  # the one-line title
    page.insert_text((710, 455), "LEVEL 3 REFLECTED", fontsize=16)  # as HPHA's: the title well above the scale
    page.insert_text((710, 474), "CEILING PLAN", fontsize=16)
    doc.save(p)
    with open_page(p, 0) as pg:
        (v,) = find_views(pg)
    assert (v.title, v.kind) == ("LEVEL 3 REFLECTED CEILING PLAN", "ceiling_plan")


@pytest.mark.parametrize("title,ratio,kind", [
    ("WINDOW VALANCE", 8, "elevation"),      # HPHA-06824 view 3, 1 1/2" = 1'-0": a detail, its walls a section's
    ("WINDOW VALANCE", None, "floor_plan"),  # no scale given: as before
    ("DEMOLITION PLAN", 20, "floor_plan"),   # UHN-000018 at 1:20 says PLAN
    ("PROCEDURE ROOM 2NU293 - DEMO", 50, "floor_plan"),
])
def test_a_view_drawn_at_1_12_or_larger_that_says_no_plan_is_a_detail(title, ratio, kind):
    assert classify_view(title, has_walls=True, ratio=ratio) == kind


def test_polygons_turned_to_mm_are_always_valid():
    # HPHA-06913 failed whole ("TopologyException: side location conflict" building the scene): one wall
    # polygon came to the export self-intersecting; every polygon leaving pt_polys_to_mm is valid now
    from model3d.walls import pt_polys_to_mm
    bowtie = Polygon([(0, 0), (10, 10), (10, 0), (0, 10)])
    out = pt_polys_to_mm([bowtie, Polygon([(20, 0), (30, 0), (30, 10), (20, 10)])], (1, 0, 0, 1, 0, 0), 2.0)
    assert all(p.is_valid and p.geom_type == "Polygon" for p in out)
    assert sum(p.area for p in out) == pytest.approx(50 * 4 + 100 * 4, rel=0.01)


def test_room_tags_off_the_tag_layer_count_when_they_have_the_sheets_tag_format(tmp_path):
    # HPHA-06812 (the Level 3 floor plan) prints 69 room numbers, 61 of them as text on no layer ("W3-342" beside
    # its name "ORDER ENTRY"); off the tag layers only digit-first codes counted, so 4 of 75 rooms were named.
    # The sheet's own tag-layer codes give the format ("W3-427A": letter, digit, dash, 3 digits)
    from shapely.geometry import box
    from shapely.ops import unary_union
    from model3d.rooms import find_rooms
    p = str(tmp_path / "tags.pdf")
    doc = fitz.open(); page = doc.new_page(width=600, height=400)
    tag = doc.add_ocg("A-ROOM TAG", on=True)
    for (x, num, name, on) in [(80, "W3-101", "OFFICE", True), (180, "W3-104", "CLEAN ROOM", True),
                               (280, "W3-102", "STORAGE", False), (380, "W3-103", "LAB", False)]:
        page.insert_text((x, 150), num, fontsize=6, oc=tag if on else 0)
        page.insert_text((x + 28, 150), name, fontsize=6, oc=tag if on else 0)
    page.insert_text((380, 220), "D1", fontsize=6)        # a door tag on no layer: no room number
    page.insert_text((280, 220), "SEE NOTE 4", fontsize=6)  # a note on no layer, far from a number: no name
    doc.save(p)
    walls = unary_union([box(50, 50, 450, 60), box(50, 240, 450, 250), box(50, 60, 60, 240), box(440, 60, 450, 240)]
                        + [box(x, 60, x + 4, 240) for x in (160, 260, 360)])
    with open_page(p, 0) as pg:
        rooms = find_rooms(pg, fitz.Rect(40, 40, 460, 260), MM_PER_PT_1_50, walls)
    got = {r.number: r.name for r in rooms}
    assert got == {"W3-101": "OFFICE", "W3-104": "CLEAN ROOM", "W3-102": "STORAGE", "W3-103": "LAB"}


def test_the_grade_says_why_line_pair_walls_are_unconfirmed():
    # HPHA-06806 Levels 0-2 have 587-637 wall fills, but their line pairs' gaps spread as casework's do: the reason
    # said "no filled wall hatch", which was no longer so
    from model3d.quality import grade_model
    printed = "printed 1:192 (no dimensions to measure in the view)"
    none = grade_model(printed, False, True, 1.0, fills=0)["reasons"]
    some = grade_model(printed, False, True, 1.0, fills=587)["reasons"]
    assert "walls from line pairs only (no filled wall hatch to confirm them)" in none
    assert any("line-pair walls not confirmed" in r for r in some) and not any("no filled wall hatch" in r for r in some)
    assert not any(";" in r for r in none + some)  # coverage.csv joins the reasons with "; "


# ---------- 2026-12-22 (research round, learning/45): the printed scale checked against the doors ----------

PRINTED_NO_DIMS = "printed 1:192 (no dimensions to measure in the view)"


def test_door_sizes_that_agree_with_the_printed_scale_are_named_in_the_grade():
    # HPHA-06806 Level 3 (1:192, no dimensions): 115 doors, median 1,214 mm, hospital doors
    from model3d.quality import grade_model
    q = grade_model(scale_source=PRINTED_NO_DIMS, metrics_ok=True, walls_closed=True, footprint_ratio=1.0,
                    door_widths_mm=[411] * 4 + [824] * 20 + [1214] * 60 + [1500] * 31)
    assert q["grade"] == "Medium"  # agreement is not a measurement: the scale is still unconfirmed
    assert any("the door sizes agree" in r and "1214 mm" in r and "115 doors" in r for r in q["reasons"])
    assert q["checks"]["door_scale"] == {"doors": 115, "median_mm": 1214, "agrees": True}
    assert not any(";" in r for r in q["reasons"])  # the coverage CSV joins reasons with "; "


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_doors_twice_or_half_a_doors_size_make_the_printed_scale_a_hard_fault(factor):
    # a sheet printed at half size, or the wrong view's 1:96 for 1:192: every door comes out 0.46 m or 1.83 m
    from model3d.quality import grade_model
    q = grade_model(scale_source=PRINTED_NO_DIMS, metrics_ok=True, walls_closed=True, footprint_ratio=1.0,
                    door_widths_mm=[915 * factor] * 22)
    assert q["grade"] == "Low"
    assert any("door sizes disagree with the printed scale" in r for r in q["reasons"])


def test_too_few_doors_or_a_measured_scale_leave_the_door_check_out():
    from model3d.quality import grade_model
    few = grade_model(scale_source=PRINTED_NO_DIMS, metrics_ok=True, walls_closed=True, footprint_ratio=1.0,
                      door_widths_mm=[2500] * 4)
    assert few["grade"] == "Medium" and few["checks"]["door_scale"] is None
    # calibrated from dimensions: the doors do not overrule a measurement (odd door counts are the detector's)
    cal = grade_model(scale_source="calibrated (6 dimensions), matches printed 1:50", metrics_ok=True,
                      walls_closed=True, footprint_ratio=1.0, door_widths_mm=[2500] * 10)
    assert cal["grade"] == "High"


# ---------- 2026-12-22 (learning/45): walls on a PDF with no CAD layers, from its grey wall fill ----------

def make_unlayered_sheet(path, with_layer=False, leaf=True):
    """The rooms sheet's building (1:50) as a PDF without layers draws it: the walls a grey (0.6) fill in 12
    pieces, a door swing with its leaf, OFFICE / STORAGE as plain text; a stair as 12 grey (0.73) treads
    (70 mm, 0.5 m long) packed in one corner and a wide light-grey (0.85) shading block; no optional content at all.
    ``with_layer``: one stray line on an A-ANNO layer, so the PDF has CAD layers."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    walls = [(50, 50, 150, 60), (150, 50, 300, 60), (300, 50, 450, 60), (50, 240, 150, 250), (150, 240, 300, 250),
             (300, 240, 450, 250), (50, 60, 60, 150), (50, 150, 60, 240), (440, 60, 450, 150), (440, 150, 450, 240),
             (245, 60, 255, 140), (245, 192, 255, 240)]
    for r in walls:
        page.draw_rect(fitz.Rect(*r), color=None, fill=(0.6, 0.6, 0.6))
    for i in range(12):  # stair treads 4 pt (70 mm) thick, 4.5 pt apart: 53.5 x 30 pt in all
        page.draw_rect(fitz.Rect(380 + 4.5 * i, 70, 384 + 4.5 * i, 100), color=None, fill=(0.73, 0.73, 0.73))
    page.draw_rect(fitz.Rect(470, 60, 560, 240), color=None, fill=(0.85, 0.85, 0.85))  # 4.5 m wide shading
    sh = page.new_shape()  # door: hinge (250, 140), closed tip (250, 192), open tip (302, 140)
    sh.draw_bezier((250, 192), (250 + K * 52, 192), (302, 140 + K * 52), (302, 140))
    sh.finish(color=(0, 0, 0), width=0.5)
    if leaf:
        sh.draw_line((250, 140), (302, 140))
        sh.finish(color=(0, 0, 0), width=0.5)
    sh.commit()
    page.insert_text((120, 140), "OFFICE", fontsize=8)
    page.insert_text((320, 170), "STORAGE", fontsize=8)
    if with_layer:
        page.draw_line((40, 300), (60, 300), color=(0, 0, 0), oc=doc.add_ocg("A-ANNO-NPLT", on=True))
    page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 2", fontsize=14)
    page.insert_text(fitz.Point(70, 302), "SCALE: 1 : 50", fontsize=9)
    doc.save(path)
    return path


def test_walls_on_a_pdf_without_layers_come_from_its_grey_wall_fill(tmp_path):
    # HPHA-06784..06791, VH-32644 (2026-12-22): no line names a layer, the walls are a grey fill; 37 plans
    # had "no walls found". Checked on 10 views of PDFs with layers, ignoring them: median precision 0.994
    from model3d.walls import build_walls
    from page_source import open_page
    with open_page(make_unlayered_sheet(str(tmp_path / "u.pdf")), 0) as page:
        m = build_walls(page, None, mm_per_pt=25.4 / 72 * 50)
    got = m.source_counts["unlayered_fill"]
    assert got["colour"] == [0.6, 0.6, 0.6] and got["pieces"] == 12
    walls_pt2 = 2 * 400 * 10 + 2 * 180 * 10 + 80 * 10 + 48 * 10
    assert abs(m.footprint.area - walls_pt2) / walls_pt2 < 0.02  # the walls, and nothing else


def test_a_stair_of_grey_treads_or_a_wide_shading_is_not_taken_for_walls(tmp_path):
    from model3d.walls import unlayered_wall_fills
    from page_source import open_page
    with open_page(make_unlayered_sheet(str(tmp_path / "u.pdf")), 0) as page:
        colour, polys, seen = unlayered_wall_fills(page, page.pdf_page.rect, 25.4 / 72 * 50)
    assert colour == (0.6, 0.6, 0.6)
    # the treads are wall-thick strips, but 12 packed in a corner span 9 % of the view; the shading is 4.5 m thick
    assert seen[(0.73, 0.73, 0.73)] == "its strips span 9% of the view (a stair or a symbol, not a floor's walls)"
    assert seen[(0.85, 0.85, 0.85)] == "0 of 1 pieces wall-thick"


def test_a_pdf_with_layers_never_takes_its_walls_from_a_colour(tmp_path):
    from model3d.walls import build_walls
    from page_source import open_page
    with open_page(make_unlayered_sheet(str(tmp_path / "l.pdf"), with_layer=True), 0) as page:
        m = build_walls(page, None, mm_per_pt=25.4 / 72 * 50)
    assert "unlayered_fill" not in m.source_counts and m.footprint.is_empty


def test_a_pdf_without_layers_builds_walls_doors_and_rooms_graded_for_it(tmp_path):
    from model3d.build_model import main as build_main
    pdf = make_unlayered_sheet(str(tmp_path / "u.pdf"))
    out = tmp_path / "3d"
    assert build_main([pdf, "--box", "0.05", "0.1", "0.95", "0.7", "--printed-scale", "1:50",
                       "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["doors"]["count"] == 1 and rep["doors"]["leaf_found"] == 1
    assert rep["rooms"]["count"] == 2
    assert "walls from the sheet's grey wall fill (the PDF has no CAD layers to name them)" in rep["quality"]["reasons"]


def test_on_a_pdf_without_layers_a_swing_counts_only_with_its_leaf(tmp_path):
    from model3d.build_model import main as build_main
    pdf = make_unlayered_sheet(str(tmp_path / "u.pdf"), leaf=False)
    out = tmp_path / "3d"
    assert build_main([pdf, "--box", "0.05", "0.1", "0.95", "0.7", "--printed-scale", "1:50",
                       "--out", str(out)]) == 0
    assert json.loads((out / "report.json").read_text(encoding="utf-8"))["doors"]["count"] == 0


def test_a_swing_whose_dashes_are_drawn_as_separate_segments_is_found(tmp_path):
    # HPHA-06787 (no layers): every dash of a swing is 4-6 straight segments, each its own path, meeting end to end;
    # 4 dashes with gaps of ~5 pt. Joined end to end they are dashed pieces of one circle, as a dashed swing is
    from model3d.openings import find_doors
    from page_source import open_page
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    hinge, r = (250.0, 140.0), 52.0
    for d0 in (0, 24, 48, 72):  # four 18-degree dashes, 6 degrees apart, from 0 to 90 degrees
        pts = [(hinge[0] + r * math.cos(math.radians(a)), hinge[1] + r * math.sin(math.radians(a)))
               for a in [d0 + 18 * k / 5 for k in range(6)]]
        for a, b in zip(pts, pts[1:]):
            page.draw_line(a, b, color=(0, 0, 0), width=0.24)
    page.draw_line(hinge, (hinge[0], hinge[1] + r), color=(0, 0, 0), width=0.24)  # the leaf, drawn open
    path = str(tmp_path / "dashes.pdf")
    doc.save(path)
    with open_page(path, 0) as pg:
        doors = find_doors(pg, pg.pdf_page.rect, 25.4 / 72 * 50, layers=r"(?!)", wall_layers=r"^$")
    assert len(doors) == 1 and doors[0].leaf_source == "leaf"
    assert abs(doors[0].radius_pt - r) < 1.0


# ---------- 2026-12-22 (learning/45): the room names a sheet prints, for its summary ----------

def test_the_room_names_a_sheet_prints_are_read_from_its_tags(tmp_path):
    from model3d.rooms import printed_room_names
    pdf = make_rooms_sheet(str(tmp_path / "r.pdf"))
    with fitz.open(pdf) as doc:
        # OFFICE and STORAGE on the tag layer, in reading order; CORRIDOR is a corridor; dimension, door and
        # equipment tags are no names
        assert printed_room_names(doc[0]) == ["OFFICE", "STORAGE"]


def test_a_room_name_on_two_lines_is_one_name(tmp_path):
    from model3d.rooms import printed_room_names
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    tag = doc.add_ocg("A-AREA-IDEN", on=True)
    page.insert_text((100, 100), "HOSPITAL", fontsize=8, oc=tag)
    page.insert_text((100, 109), "MANAGERS OFFICE", fontsize=8, oc=tag)
    page.insert_text((110, 118), "W3-207", fontsize=6, oc=tag)
    page.insert_text((300, 100), "PHARMACY", fontsize=8, oc=tag)
    page.insert_text((305, 109), "W3-310", fontsize=6, oc=tag)
    page.insert_text((300, 300), "PHARMACY", fontsize=8, oc=tag)  # printed twice, named once
    page.insert_text((305, 309), "W3-311", fontsize=6, oc=tag)
    page.insert_text((450, 300), "ROOM NUMBER", fontsize=8, oc=tag)  # a tag legend's words, no number beside
    page.insert_text((450, 340), "LOADING DOCK", fontsize=8, oc=tag)  # no room number beside it
    assert printed_room_names(page) == ["HOSPITAL MANAGERS OFFICE", "PHARMACY"]


def test_a_sheet_without_room_tags_names_no_rooms(tmp_path):
    from model3d.rooms import printed_room_names
    with fitz.open(make_unlayered_sheet(str(tmp_path / "u.pdf"))) as doc:
        assert printed_room_names(doc[0]) == []  # OFFICE / STORAGE as plain text on a PDF without layers
