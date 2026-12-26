import base64

import fitz
import pytest
from shapely.ops import unary_union

from conftest import make_sheet
from model3d.calibrate import (calibrate, check_two_point, mm_per_pt_for_ratio, parse_dimension,
                               title_scale, two_point)
from model3d.export import extrude, write_glb, write_viewer
from model3d.walls import build_walls
from page_source import open_page


def _with_vertical_ticks(path):
    """The conftest sheet's vertical 4000 dimension has no ticks; add them."""
    doc = fitz.open(path)
    page = doc[0]
    rot = page.rotation
    page.set_rotation(0)
    page.draw_line(fitz.Point(465, 50), fitz.Point(475, 50), color=(0, 0, 0), width=0.3)
    page.draw_line(fitz.Point(465, 250), fitz.Point(475, 250), color=(0, 0, 0), width=0.3)
    page.set_rotation(rot)
    out = path.replace(".pdf", "_ticks.pdf")
    doc.save(out)
    doc.close()
    return out


@pytest.mark.parametrize("text, mm", [
    ("8000", 8000.0), ("974", 974.0), ("12'-6\"", 3810.0), ("6\"", 152.4),
    ("3'-4 1/2\"", 1028.7), ("10'", 3048.0), ("", None), ("A-101", None), ("12", None), ("1:50", None),
])
def test_parse_dimension(text, mm):
    got = parse_dimension(text)
    assert (got is None) if mm is None else got == pytest.approx(mm)


# A stacked fraction comes out of the PDF run together: 2'-9 3/8" as 2'-938" (GEN-07268, 2026-12-22)
@pytest.mark.parametrize("text, inches", [
    ("2'-938\"", 2 * 12 + 9 + 3 / 8), ("4'-538\"", 4 * 12 + 5 + 3 / 8), ("10'-1012\"", 10 * 12 + 10 + 1 / 2),
    ("1'-6\"", 18), ("2'-99\"", None), ("3'-14\"", None),  # 14 inches is no reading, nor 1 4/?
])
def test_a_run_together_stacked_fraction_is_read_or_refused(text, inches):
    got = parse_dimension(text)
    assert (got is None) if inches is None else got == pytest.approx(inches * 25.4)


@pytest.mark.parametrize("label, units", [
    ('SCALE: 1/8" = 1\'-0"', "imperial"), ("3/16\" = 1'-0\"", "imperial"), ("SCALE 1:50", "auto"),
    ('1:96 and 1/8"=1\'-0"', "auto"), ("SCALE: AS NOTED", "auto"), ("", "auto"),
    # the plot stamp's time is no 1:22 scale (HPHA-06756, 06846: their years and room numbers stayed "dimensions")
    ('SCALE: 1/4" = 1\'-0"  2024-10-30 1:22:54 PM', "imperial"),
])
def test_units_follow_the_printed_scale(label, units):
    from model3d.calibrate import scale_units
    assert scale_units(label) == units


def _year_beside_a_line(path, label):
    """A bare 4-digit number over a ticked 250 pt line (a wing's year, a duct size), and a scale label."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.draw_line(fitz.Point(50, 105), fitz.Point(300, 105), color=(0, 0, 0), width=0.3)
    page.draw_line(fitz.Point(50, 100), fitz.Point(50, 110), color=(0, 0, 0), width=0.3)
    page.draw_line(fitz.Point(300, 100), fitz.Point(300, 110), color=(0, 0, 0), width=0.3)
    page.insert_text(fitz.Point(160, 102), "2021", fontsize=8)
    page.insert_text(fitz.Point(400, 380), label, fontsize=8)
    doc.save(path)
    doc.close()
    return path


def test_a_bare_number_is_no_dimension_on_a_feet_and_inches_sheet(tmp_path):
    # HPHA-06901, 06902, 06874: wing years ("1948", "2021") and duct sizes ("215") read as millimetres made
    # three plans Low ("the view's own dimensions disagree with its printed scale") on 1/8" = 1'-0" sheets
    with fitz.open(_year_beside_a_line(str(tmp_path / "imp.pdf"), 'SCALE: 1/8" = 1\'-0"')) as doc:
        assert calibrate(doc[0]).estimates == []
    with fitz.open(_year_beside_a_line(str(tmp_path / "met.pdf"), "SCALE 1:100")) as doc:
        assert len(calibrate(doc[0]).estimates) == 1  # a metric sheet still reads it


def test_title_scale_and_ratio():
    assert title_scale("SCALE: 1 : 50   DETAIL 1:100") == [50, 100]
    assert title_scale("PLOTTED 2024-10-30 1:22:54 PM") == []  # a time, not a scale
    assert mm_per_pt_for_ratio(50) == pytest.approx(25.4 / 72 * 50)


def test_two_point_and_check():
    s = two_point((0, 0), (300, 400), 10000)
    assert s == pytest.approx(20.0)
    assert check_two_point(s, (0, 0), (100, 0), 2000) == pytest.approx(0.0)
    assert check_two_point(s, (0, 0), (100, 0), 1900) == pytest.approx(100 / 1900)
    with pytest.raises(ValueError):
        two_point((1, 1), (1, 1), 100)


def test_calibrate_one_axis_is_not_confirmed(sheet):
    with fitz.open(sheet) as doc:
        cal = calibrate(doc[0])
    assert cal.mm_per_pt == pytest.approx(20.0, rel=0.01)
    assert not cal.ok  # only the horizontal dimension has ticks; 1:50 title disagrees with 20 mm/pt
    assert cal.title_ratios == [50]


def test_calibrate_perpendicular_cross_check(sheet):
    with fitz.open(_with_vertical_ticks(sheet)) as doc:
        cal = calibrate(doc[0])
    assert cal.ok, cal.reason
    assert cal.mm_per_pt == pytest.approx(20.0, rel=0.01)
    assert {e.orientation for e in cal.inliers} == {"h", "v"}
    assert max(abs(e) for e in cal.holdout_errors) < 0.01


def test_calibrate_rotated_sheet(rotated_sheet):
    with fitz.open(_with_vertical_ticks(rotated_sheet)) as doc:
        cal = calibrate(doc[0])
    assert cal.ok, cal.reason
    assert cal.mm_per_pt == pytest.approx(20.0, rel=0.01)


def test_build_walls_from_line_pairs(sheet):
    with open_page(sheet) as page:
        model = build_walls(page, mm_per_pt=20.0, use_fills=False)
    area = sum(p.area for p in model.polygons)
    assert area == pytest.approx(400 * 200 - 380 * 180, rel=0.15)
    stats = model.stats()
    assert stats["median_thickness_mm"] == pytest.approx(200, rel=0.05)
    minx, miny, maxx, maxy = unary_union(model.to_mm()).bounds
    assert (maxx - minx, maxy - miny) == (pytest.approx(8000, rel=0.02), pytest.approx(4000, rel=0.02))


def test_build_walls_follows_page_rotation(rotated_sheet):
    with open_page(rotated_sheet) as page:
        model = build_walls(page, mm_per_pt=20.0, use_fills=False)
    minx, miny, maxx, maxy = unary_union(model.to_mm()).bounds
    # the sheet is read turned a quarter: the 8000 mm side runs up the model
    assert (maxx - minx, maxy - miny) == (pytest.approx(4000, rel=0.02), pytest.approx(8000, rel=0.02))


def test_build_walls_ignores_other_layers(sheet):
    with open_page(sheet) as page:
        model = build_walls(page, mm_per_pt=20.0, layers="FURN", exclude="")
    assert model.source_counts["fill_polygons"] == 1
    minx, miny, maxx, maxy = unary_union(model.to_mm()).bounds
    assert (maxx - minx, maxy - miny) == (pytest.approx(1600, rel=0.05), pytest.approx(1200, rel=0.05))


def test_to_mm_needs_scale(sheet):
    with open_page(sheet) as page:
        model = build_walls(page, use_fills=False)
    with pytest.raises(ValueError):
        model.to_mm()


def test_extrude_glb_and_viewer(sheet, tmp_path):
    with open_page(sheet) as page:
        model = build_walls(page, mm_per_pt=20.0, use_fills=False)
    scene = extrude(model.to_mm(), height_m=3.0)
    assert set(scene.geometry) == {"walls", "floor"}
    walls = scene.geometry["walls"]
    lo, hi = walls.bounds
    assert hi[1] - lo[1] == pytest.approx(3.0)  # Y up
    assert hi[0] - lo[0] == pytest.approx(8.0, rel=0.02)
    glb = write_glb(scene, str(tmp_path / "out" / "model.glb"))
    with open(glb, "rb") as fh:
        assert fh.read(4) == b"glTF"
    html = write_viewer(glb, str(tmp_path / "out" / "viewer.html"), title="test", info={"area_m2": 1})
    text = open(html, encoding="utf-8").read()
    with open(glb, "rb") as fh:
        assert base64.b64encode(fh.read()).decode("ascii") in text
    assert "<title>test</title>" in text


def test_extrude_empty():
    assert len(extrude([]).geometry) == 0


def test_build_model_refuses_when_no_walls_are_found(sheet, tmp_path):
    # CNT-09131 / 09132 (2026-11-20): no wall paths in the view, then trimesh raised "Can't export
    # empty scenes!"; now exit 4 and a report that says why
    import json

    from model3d.build_model import main

    out = tmp_path / "run"
    code = main([str(sheet), "--box", "0", "0", "1", "1", "--scale", "1:50",
                 "--wall-layers", "NO-SUCH-LAYER", "--no-pairs", "--out", str(out)])
    assert code == 4
    report = json.load(open(out / "report.json", encoding="utf-8"))
    assert report["status"] == "no_walls" and report["walls"]["polygons"] == 0
    assert not (out / "model.glb").exists()
