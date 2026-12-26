"""A floor's scale corrected by the building's grid on another floor, only when sure (model3d/floor_scale.py,
2026-12-23, learning/49)."""
import json
import os

import fitz
import pytest

from model3d.floor_scale import correction

UP = [0.0, 6.18, 9.96, 17.07, 22.83, 26.48]       # HPHA's lines A-F on Level 3: uneven bays


def _lines(offsets, scale=1.0, shift=0.0, names="ABCDEF", across=()):
    """Grid lines up at ``offsets`` (metres), drawn ``scale`` times too small, moved by ``shift``."""
    out = {k: ((1.0, 0.0), x / scale - shift) for k, x in zip(names, offsets)}
    out.update({k: ((0.0, 1.0), y) for k, y in across})
    return out


def test_six_uneven_lines_off_by_the_same_ratio_correct_the_scale():
    c = correction(_lines(UP), _lines(UP, scale=1.0292, shift=25.0), [], "job sections 1:71 from level marks")
    assert c["scale"] == pytest.approx(1.0292, abs=1e-4) and c["lines"] == 6 and "6 grid lines" in c["from"]


def test_three_lines_need_the_doors_to_agree():
    three = [42.36, 45.40, 51.51]                      # HPHA-06867's lines 2, 3, 4 on Level 3
    ref, off = _lines(three, names="234"), _lines(three, scale=1.5668, names="234")
    standard = [914.4, 1066.8, 1219.2, 914.4, 1066.8, 914.4, 812.8, 914.4]   # 36", 42", 48" ... leaves
    doors_now = [w / 1.5668 for w in standard]       # as the floor's model measures them now
    c = correction(ref, off, doors_now, "job sections 1:71")
    assert c["scale"] == pytest.approx(1.5668, abs=1e-3) and c["doors"]["at_corrected"] == 1.0
    assert correction(ref, off, [], "job sections 1:71") is None                       # no doors: not sure
    # doors standard as they are, and not at the grid's scale: they refuse it
    assert correction(ref, off, standard, "job sections 1:71") is None


def test_a_fit_that_is_not_exact_or_lines_evenly_spaced_correct_nothing():
    ref = _lines(UP[:4], names="FGHJ")
    one_off = dict(_lines(UP[:4], scale=1.0, names="FGHJ"))
    n, c = one_off["F"]
    one_off["F"] = (n, c - 0.28)                     # one line 0.28 m off (HPHA's MEP layouts' F)
    assert correction(ref, one_off, [], "job sections") is None
    even = [0.0, 6.0, 12.0, 18.0, 24.0, 30.0]
    assert correction(_lines(even), _lines(even, scale=1.05), [], "job sections") is None   # any scale fits
    # a scale measured on the floor's own sheet is not overruled
    assert correction(_lines(UP), _lines(UP, scale=1.0292), [], "measured 1:142 from the sheet's printed sizes") is None
    assert correction(_lines(UP), _lines(UP, scale=1.004), [], "job sections") is None      # within 1 %: right


# ---------- a building: one floor drawn 4 % too large on its sheet, found and rebuilt ----------

GRID_X = [55, 130, 250, 330, 445]                   # five lines up, uneven bays
NAMES = ["1", "2", "3", "4", "5"]


def make_floor(path, title, k=1.0, shift=(0, 0)):
    """A 1:50 floor plan whose grid (five uneven lines up, two across) and room are drawn ``k`` times their size."""
    from test_model3d_stack import _dashes
    sx, sy = shift
    doc = fitz.open()
    page = doc.new_page(width=900, height=600)
    wall = doc.add_ocg("A-WALL", on=True)
    g_line, g_text = doc.add_ocg("S-GRID", on=True), doc.add_ocg("S-GRID-IDEN", on=True)
    P = lambda x, y: (sx + x * k, sy + y * k)
    page.draw_rect(fitz.Rect(*P(50, 50), *P(450, 250)), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(*P(60, 60), *P(440, 240)), color=(0, 0, 0), width=1, oc=wall)
    for name, x in zip(NAMES, GRID_X):
        _dashes(page, P(x, 20), P(x, 280), g_line)
        page.insert_text(fitz.Point(P(x, 20)[0] - 2.5, P(x, 20)[1] - 4), name, fontsize=7, oc=g_text)
    for name, y in (("A", 55), ("B", 245)):
        _dashes(page, P(20, y), P(480, y), g_line)
        page.insert_text(fitz.Point(P(20, y)[0] - 11, P(20, y)[1] + 2.5), name, fontsize=7, oc=g_text)
    page.draw_rect(fitz.Rect(*P(2, 5), *P(490, 290)), color=(0.5, 0.5, 0.5), width=0.5)
    ty = P(0, 290)[1] + 18
    page.insert_text(fitz.Point(sx + 10, ty), "1", fontsize=14)
    page.insert_text(fitz.Point(sx + 32, ty), title, fontsize=14)
    page.insert_text(fitz.Point(sx + 32, ty + 14), "SCALE: 1 : 50", fontsize=9)
    doc.save(path)
    return path


@pytest.fixture
def building(tmp_path):
    from model3d.build_sheet import build_sheet
    from test_model3d_stack import LEVELS
    root = tmp_path / "models"
    for name, title, k, shift in (("F-202", "LEVEL 2 FLOOR PLAN", 1.0, (0, 0)), ("F-203", "LEVEL 3 FLOOR PLAN", 1.0, (60, 40)),
                                  ("F-205", "LEVEL 5 FLOOR PLAN", 1.0, (20, 70)), ("F-204", "LEVEL 4 FLOOR PLAN", 1.04, (10, 10))):
        s = build_sheet(make_floor(str(tmp_path / f"{name}.pdf"), title, k, shift), str(root), check=False,
                        preview=False, levels=LEVELS)
        assert s["views"][0]["status"] == "built", s
    return root


def _report(root, sheet):
    import glob
    for p in glob.glob(os.path.join(root, f"{sheet}_*", "3d", "report.json")):
        return json.load(open(p, encoding="utf-8"))


def test_a_floor_drawn_off_scale_is_found_corrected_and_then_placed(building, tmp_path):
    from model3d import floor_scale, levels
    from model3d.stack import stack_root
    from test_model3d_stack import LEVELS
    before = stack_root(str(building), log=lambda m: None)["buildings"][0]
    # 4 % over this small building is within the grid's 0.15 m, but the fit shows the scale: a suspect
    (sus,) = [s for s in before["scale_suspects"] if s["storey"] == "Level 4"]
    assert sus["scale"] == pytest.approx(1 / 1.04, abs=0.002)
    path = str(tmp_path / "levels.json")
    json.dump(LEVELS, open(path, "w"))                                      # the job's levels file
    res = floor_scale.apply(str(building), path)
    (c,) = res["corrections"].values()
    assert c["sheet"] == "F-204" and c["scale"] == pytest.approx(1 / 1.04, abs=0.002)
    mm_before = _report(building, "F-204")["mm_per_pt"]
    floor_scale.rebuild(res["rebuild"], levels.load(path))
    rep = _report(building, "F-204")
    assert rep["mm_per_pt"] == pytest.approx(mm_before / 1.04, rel=0.003)
    assert rep["scale_source"].startswith("building grid 1:48")
    assert rep["quality"]["grade"] == "Medium" and any("building's grid" in r for r in rep["quality"]["reasons"])
    after = stack_root(str(building), log=lambda m: None)["buildings"][0]
    placed = {p["storey"]: p for p in after["placed"]}
    assert "Level 4" in placed and placed["Level 4"]["scale_vs_reference"] == pytest.approx(1.0, abs=0.003)
    assert after["scale_suspects"] == []
    assert floor_scale.apply(str(building), path)["rebuild"] == []           # once is enough
