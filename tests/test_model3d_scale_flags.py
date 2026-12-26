"""A sheet printed reduced is caught by its text, and takes its scale from the same view reissued full size
(2026-12-23, learning/49)."""
import fitz
import pytest

from model3d.quality import grade_model

LABEL_ONLY = "printed 1:96 (no dimensions to measure in the view)"


def _text_page(sizes):
    """A page whose text runs at the given font sizes: [(size, characters)]."""
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    y = 30
    for size, chars in sizes:
        line = "ABCDEFGHIJ KLMNOPQRST " * 10
        while chars > 0:
            page.insert_text(fitz.Point(20, y), line[:min(chars, 60)], fontsize=size)
            chars -= 60
            y += size * 1.4
    return doc, page


def test_the_sheets_text_size_is_the_size_most_of_its_text_is():
    from model3d.sheet_scale import sheet_text_pt
    doc, page = _text_page([(9.5, 600), (20, 120), (3.0, 60)])
    assert sheet_text_pt(page) == {"pt": 9.5, "share": pytest.approx(0.77, abs=0.02), "chars": 780}
    doc, page = _text_page([(9.5, 120)])
    assert sheet_text_pt(page) is None            # too little text to say


def test_a_reduced_print_is_graded_low_when_nothing_measured_its_scale():
    q = grade_model(LABEL_ONLY, True, True, 1.0, sheet_text_pt=3.75)   # HPHA's 11 x 17 sheets
    assert q["grade"] == "Low"
    assert "3.75 pt" in q["reasons"][0] and "reduced print" in q["reasons"][0]
    assert grade_model(LABEL_ONLY, True, True, 1.0, sheet_text_pt=9.5)["grade"] == "Medium"   # full size
    # HPHA's electrical sheets print small text at full size (their doors: 3 % off, not 2.1 times)
    assert grade_model(LABEL_ONLY, True, True, 1.0, sheet_text_pt=5.75)["grade"] == "Medium"
    # a scale the sheet measured stands, whatever the text
    assert grade_model("calibrated (4 dimensions), matches printed 1:96", True, True, 1.0,
                       sheet_text_pt=3.75)["grade"] == "High"


def make_reduced_sheet(path, text_pt=3.5):
    """A titled 1:50 floor plan with no dimension, all its text at ``text_pt`` (a reduced print)."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=420)
    wall = doc.add_ocg("A-WALL", on=True)
    page.draw_rect(fitz.Rect(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(60, 60, 440, 240), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(2, 15, 480, 270), color=(0.5, 0.5, 0.5), width=0.5)
    page.insert_text(fitz.Point(10, 288), "1", fontsize=14)
    page.insert_text(fitz.Point(32, 288), "LEVEL 2 FLOOR PLAN", fontsize=14)
    page.insert_text(fitz.Point(32, 302), "SCALE: 1 : 50", fontsize=9)
    notes = "GENERAL NOTES: VERIFY ALL DIMENSIONS ON SITE. DO NOT SCALE DRAWINGS. " * 12
    page.insert_textbox(fitz.Rect(490, 20, 595, 410), notes, fontsize=text_pt)
    page.insert_textbox(fitz.Rect(100, 320, 480, 410), notes, fontsize=text_pt)
    doc.save(path)
    return path


def test_a_built_reduced_print_says_why_its_scale_does_not_hold(tmp_path):
    import json
    import os
    from model3d.build_sheet import build_sheet
    s = build_sheet(make_reduced_sheet(str(tmp_path / "R-102.pdf")), str(tmp_path / "models"), check=False,
                    preview=False)
    v = s["views"][0]
    assert v["status"] == "built", s
    rep = json.load(open(os.path.join(tmp_path, "models", v["folder"], "3d", "report.json"), encoding="utf-8"))
    assert rep["sheet_text"]["pt"] == 3.5
    assert rep["quality"]["grade"] == "Low"
    assert any("reduced print" in r for r in rep["quality"]["reasons"])


# ---------- the same view reissued: its scale from the full-size sheet (model3d/twins.py) ----------

INNER = {"LEVEL 2 FLOOR PLAN": [(200, 60, 210, 240)], "LEVEL 3 FLOOR PLAN": [(140, 60, 150, 240), (300, 140, 440, 150)],
         "LEVEL 4 FLOOR PLAN": [(60, 120, 260, 130), (350, 60, 360, 240)]}


def make_plan(path, title, k=1.0, dims=True, text_pt=8):
    """A titled 1:50 floor plan (one room, inner walls by title) drawn ``k`` times its size on a page ``k`` times
    800 x 600: k = 1 with two dimensions that confirm 1:50, k = 0.5 the same sheet printed at half size."""
    doc = fitz.open()
    page = doc.new_page(width=800 * k, height=600 * k)
    wall = doc.add_ocg("A-WALL", on=True)
    R = lambda x0, y0, x1, y1: fitz.Rect(x0 * k, y0 * k, x1 * k, y1 * k)
    page.draw_rect(R(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(R(60, 60, 440, 240), color=(0, 0, 0), width=1, oc=wall)
    for x0, y0, x1, y1 in INNER[title]:
        page.draw_rect(R(x0, y0, x1, y1), color=(0, 0, 0), width=1, oc=wall)
    if dims:   # at 1:50 a point is 17.64 mm: 400 pt = 7056 mm, 200 pt = 3528 mm
        for (a, b), (c, d), (tx, ty), text, rot in (((50, 30), (450, 30), (238, 27), "7056", 0),
                                                    ((470, 50), (470, 250), (467, 160), "3528", 90)):
            page.draw_line(fitz.Point(a * k, b * k), fitz.Point(c * k, d * k), color=(0, 0, 0), width=0.3)
            for x, y in ((a, b), (c, d)):
                tick = ((x - 5, y), (x + 5, y)) if rot else ((x, y - 5), (x, y + 5))
                page.draw_line(fitz.Point(tick[0][0] * k, tick[0][1] * k), fitz.Point(tick[1][0] * k, tick[1][1] * k),
                               color=(0, 0, 0), width=0.3)
            page.insert_text(fitz.Point(tx * k, ty * k), text, fontsize=8 * k, rotate=rot)
    page.draw_rect(R(2, 15, 480, 270), color=(0.5, 0.5, 0.5), width=0.5)
    page.insert_text(fitz.Point(10 * k, 288 * k), "1", fontsize=14 * k)
    page.insert_text(fitz.Point(32 * k, 288 * k), title, fontsize=14 * k)
    page.insert_text(fitz.Point(32 * k, 302 * k), "SCALE: 1 : 50", fontsize=9 * k)
    notes = "GENERAL NOTES: VERIFY ALL DIMENSIONS ON SITE. DO NOT SCALE DRAWINGS. " * 12
    page.insert_textbox(R(500, 20, 790, 590), notes, fontsize=text_pt * k)
    doc.save(path)
    return path


@pytest.fixture
def reissued(tmp_path):
    """Three plans full size (T-2xx, dimensioned) and the same three printed at half size (T-3xx, no dimension)."""
    from model3d.build_sheet import build_sheet
    root = tmp_path / "models"
    for i, title in enumerate(INNER, 2):
        for name, k, dims in ((f"T-20{i}", 1.0, True), (f"T-30{i}", 0.5, False)):
            s = build_sheet(make_plan(str(tmp_path / f"{name}.pdf"), title, k, dims), str(root), check=False,
                            preview=False)
            assert s["views"][0]["status"] == "built", s
    return root


def _reports(root):
    import glob
    import json
    import os
    out = {}
    for p in glob.glob(os.path.join(root, "*", "3d", "report.json")):
        r = json.load(open(p, encoding="utf-8"))
        out[os.path.basename(r["pdf"])[:-4]] = r
    return out


def test_a_view_reissued_full_size_gives_its_page_size_a_factor(reissued, tmp_path):
    from model3d import levels, twins
    before = _reports(reissued)
    assert before["T-302"]["scale_source"].startswith("printed 1:50")
    assert before["T-302"]["quality"]["grade"] == "Low"                      # its text: a reduced print
    assert before["T-202"]["scale_source"].startswith("calibrated")
    obs = twins.observations(str(reissued))
    assert sorted(o["sheet"] for o in obs.values()) == ["T-302", "T-303", "T-304"]
    # LEVEL 4 at half size on its label reads more wall (the wall finder's sizes are in mm): 53 % lands, still a twin
    assert all(o["factor"] == pytest.approx(2.0, abs=0.01) and o["lands"] >= twins.MIN_LAND for o in obs.values())
    assert {o["twin"] for o in obs.values()} == {"T-202", "T-203", "T-204"}
    path = str(tmp_path / "levels.json")
    res = twins.apply(str(reissued), path)
    entry = levels.job_scale_for(levels.load(path), 400, 300)
    assert entry["kind"] == "reissued views" and entry["factor"] == pytest.approx(2.0, abs=0.01) and entry["twins"] == 3
    assert levels.job_scale_for(levels.load(path), 800, 600) is None          # the full-size sheets keep theirs
    assert sorted(t["sheet"] for t in res["rebuild"]) == ["T-302", "T-303", "T-304"]


def test_a_reduced_view_rebuilt_takes_its_twins_scale(reissued, tmp_path):
    from model3d import levels, twins
    path = str(tmp_path / "levels.json")
    res = twins.apply(str(reissued), path)
    twins.rebuild(res["rebuild"], levels.load(path))
    after = _reports(reissued)
    small, big = after["T-302"], after["T-202"]
    assert small["mm_per_pt"] == pytest.approx(2 * big["mm_per_pt"], rel=0.01)
    assert small["scale_source"].startswith("job reissues 1:100")
    assert small["quality"]["grade"] == "Medium"
    assert any("reissued" in r for r in small["quality"]["reasons"])
    assert small["walls"]["area_m2"] == pytest.approx(big["walls"]["area_m2"], rel=0.03)
    # a second pass finds nothing more to rebuild, and the factor stays
    res2 = twins.apply(str(reissued), path)
    assert res2["rebuild"] == [] and levels.job_scale_for(levels.load(path), 400, 300)["factor"] == pytest.approx(2.0, abs=0.01)


def test_twins_need_matching_extents_and_landing_walls():
    from shapely.geometry import box
    from model3d.twins import match
    from shapely import affinity
    a = box(0, 0, 10, 5).difference(box(0.2, 0.2, 9.8, 4.8)).union(box(4, 0, 4.2, 5))
    m = match(a, affinity.translate(affinity.scale(a, 2.1, 2.1, origin=(0, 0)), 30, -12))
    assert m["factor"] == pytest.approx(2.1, abs=0.005) and m["lands"] >= 0.9
    assert match(a, affinity.scale(a, 2.1, 1.7, origin=(0, 0))) is None      # extents disagree: another area
    # the same extents, walls that do not land: another drawing of that size
    grid = box(0, 0, 21, 10.5).difference(box(0.4, 0.4, 20.6, 10.1))
    scattered = grid.union(box(3, 3, 3.3, 3.3)).union(box(17, 7, 17.3, 7.3))
    walls_a = a
    for b in (box(1, 1, 9, 1.2), box(1, 1.6, 9, 1.8), box(1, 2.2, 9, 2.4), box(1, 2.9, 9, 3.1), box(1, 3.5, 9, 3.7),
              box(1, 4.2, 9, 4.4), box(2, 0, 2.2, 5), box(5.6, 0, 5.8, 5), box(7, 0, 7.2, 5), box(8.5, 0, 8.7, 5)):
        walls_a = walls_a.union(b)                                            # the outline under half its walls
    assert match(walls_a, scattered) is None
