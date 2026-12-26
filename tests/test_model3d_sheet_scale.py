"""A view's scale from what its sheet prints about itself (model3d/sheet_scale.py, learning/48).

HPHA's PDFs measure 1.348 times their printed scales (learning/47): the section level marks, the travel
distances and the doors all say so. These tests draw sheets whose sizes say a known factor and check that the
build finds it, applies it only when enough agree, and says where it came from.
"""
import json

import fitz
import pytest

from page_source import open_page

FT = 0.3048
LEVELS = (("LEVEL 2", "+11' - 6\"", 3.5052), ("LEVEL 3", "+23' - 0\"", 7.0104),
          ("LEVEL 4", "+34' - 6\"", 10.5156), ("LEVEL 5", "+46' - 0\"", 14.0208))


def mm_per_pt(ratio):
    return 25.4 / 72 * ratio


def draw_section(page, x0, y0, ratio, factor, number="5", title="BUILDING SECTION", levels=LEVELS):
    """A titled section at 1:``ratio`` whose level lines are drawn ``1 / factor`` times their printed gaps: a
    factor of 0.75 is a sheet printed 1.33 times its scale. Returns the bottom of its frame."""
    top = levels[-1][2]
    ys = []
    for name, text, metres in levels:
        y = y0 + 20 + (top - metres) * 1000 / (mm_per_pt(ratio) * factor)
        page.draw_line(fitz.Point(x0, y), fitz.Point(x0 + 100, y), color=(0, 0, 0), width=0.5)
        page.insert_text(fitz.Point(x0 + 105, y - 3), name, fontsize=7)
        page.insert_text(fitz.Point(x0 + 105, y + 8), text, fontsize=7)
        ys.append(y)
    bottom = max(ys) + 20
    page.draw_rect(fitz.Rect(x0 - 10, y0, x0 + 170, bottom), color=(0.5, 0.5, 0.5), width=0.5)
    page.insert_text(fitz.Point(x0 - 8, bottom + 18), number, fontsize=14)
    page.insert_text(fitz.Point(x0 + 12, bottom + 18), title, fontsize=14)
    page.insert_text(fitz.Point(x0 + 12, bottom + 32), f"SCALE: 1 : {ratio}", fontsize=9)
    return bottom


def plan_and_section_sheet(path, factor, plan=True):
    """800 x 700 pt: the detail sheet's floor plan at 1:50 (walls on A-WALL, a frame, its title) and a section at
    1:100 whose level marks say the sheet is drawn ``1 / factor`` times its printed scales."""
    doc = fitz.open()
    page = doc.new_page(width=800, height=700)
    if plan:
        wall = doc.add_ocg("A-WALL", on=True)
        anno = doc.add_ocg("A-ANNO-NPLT", on=True)
        page.draw_rect(fitz.Rect(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
        page.draw_rect(fitz.Rect(64, 64, 436, 236), color=(0, 0, 0), width=1, oc=wall)  # 185 mm walls at x0.75
        page.draw_rect(fitz.Rect(40, 40, 460, 270), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
        page.insert_text(fitz.Point(48, 288), "1", fontsize=14)
        page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 2", fontsize=14)
        page.insert_text(fitz.Point(70, 302), "SCALE: 1 : 50", fontsize=9)
    draw_section(page, 560, 40, 100, factor)
    doc.save(path)
    return path


# ---------- deciding from estimates ----------

from model3d.sheet_scale import Estimate, decide  # noqa: E402


def E(f, kind="level marks"):
    return Estimate(f, kind, "S-1")


def test_estimates_that_agree_away_from_one_correct_the_scale():
    d = decide([E(0.742), E(0.7416), E(0.738, "travel distance"), E(0.741, "travel distance")])
    assert d["corrects"] and d["factor"] == pytest.approx(0.7408, abs=0.002) and (d["agree"], d["of"]) == (4, 4)
    assert d["kinds"] == {"level marks": 2, "travel distance": 2}


def test_estimates_near_one_confirm_the_printed_scale():
    d = decide([E(1.004), E(0.998), E(1.0)])
    assert d["corrects"] is False and d["factor"] == pytest.approx(1.0, abs=0.005)


@pytest.mark.parametrize("factors", [
    [0.742, 0.741],                           # two are not enough
    [0.742, 0.741, 0.742, 0.9, 1.0, 1.1],     # three of six agree: not most of them
])
def test_too_few_agreeing_estimates_decide_nothing(factors):
    assert decide([E(f) for f in factors]) is None


# ---------- level marks in a section ----------

from model3d.sheet_scale import level_gap_factors  # noqa: E402
from model3d.views import find_views  # noqa: E402


def test_a_sections_level_marks_measure_how_its_sheet_is_drawn(tmp_path):
    p = plan_and_section_sheet(str(tmp_path / "s.pdf"), 0.75)
    with open_page(p, 0) as page:
        est = level_gap_factors(page, find_views(page))
    assert len(est) == 3 and all(e.kind == "level marks" for e in est)
    assert [e.factor for e in est] == pytest.approx([0.75] * 3, abs=0.003)
    assert "BUILDING SECTION" in est[0].where and "1:100" in est[0].where


def test_marks_of_two_sections_are_never_paired_across_them(tmp_path):
    # one column of marks down the page, but two views at two factors: a pair across them is no storey
    doc = fitz.open()
    page = doc.new_page(width=400, height=1100)
    bottom = draw_section(page, 100, 20, 100, 0.75, number="1")
    draw_section(page, 100, bottom + 60, 100, 1.0, number="2", title="WALL SECTION")
    p = str(tmp_path / "two.pdf")
    doc.save(p)
    with open_page(p, 0) as pg:
        est = level_gap_factors(pg, find_views(pg))
    got = sorted(round(e.factor, 2) for e in est)
    assert got == [0.75, 0.75, 0.75, 1.0, 1.0, 1.0]


# ---------- the job's sections, by page size ----------

from model3d.levels import job_scale, job_scale_for, load, save, scan_scale  # noqa: E402


def test_the_job_factor_pools_sheets_of_one_page_size():
    obs = {"S-1": {"page_pt": [800, 700], "factors": [0.742, 0.7418, 0.7419]},
           "S-2": {"page_pt": [800, 700], "factors": [0.7418] * 5},
           "S-3": {"page_pt": [600, 400], "factors": [1.0, 1.0, 1.0]}}   # alone on its page size
    js = job_scale(obs)
    by = {tuple(b["page_pt"]): b for b in js["by_page"]}
    assert set(by) == {(800, 700)}
    assert by[(800, 700)]["factor"] == pytest.approx(0.7418, abs=0.0005)
    assert by[(800, 700)]["sheets"] == ["S-1", "S-2"] and by[(800, 700)]["gaps"] == 8
    assert job_scale_for({"scale": js}, 801, 699)["factor"] == pytest.approx(0.7418, abs=0.0005)
    assert job_scale_for({"scale": js}, 600, 400) is None and job_scale_for({}, 800, 700) is None


def test_a_jobs_section_sheets_give_its_factor_in_the_levels_file(tmp_path):
    job = tmp_path / "job"
    job.mkdir()
    for n in ("S-301", "S-302"):
        plan_and_section_sheet(str(job / f"{n}.pdf"), 0.75, plan=False)
    obs = scan_scale([str(job)])
    assert set(obs) == {"S-301", "S-302"} and obs["S-301"]["page_pt"] == [800, 700]
    assert obs["S-301"]["factors"] == pytest.approx([0.75] * 3, abs=0.003)
    path = str(tmp_path / "levels.json")
    save(path, {}, obs)
    data = load(path)
    assert data["scale_observations"] == obs
    assert data["scale"]["by_page"][0]["factor"] == pytest.approx(0.75, abs=0.003)


# ---------- the travel distance, measured from its start dot ----------

from test_vision_model3d_detail import FIRE_BOX, MM_PER_PT_1_50, make_fire_sheet  # noqa: E402


def _fire_sheet_with_dot(tmp_path, dot=True):
    doc = fitz.open(make_fire_sheet(str(tmp_path / "fire0.pdf")))
    if dot:  # HPHA-06806 starts each travel distance at a filled dot, 12 pt across
        hatch = doc.add_ocg("A-HATCH", on=True)
        doc[0].draw_circle(fitz.Point(100, 200), 5, color=(0.3, 0.3, 0.3), fill=(0.3, 0.3, 0.3), oc=hatch)
    p = str(tmp_path / "fire.pdf")
    doc.save(p)
    return p


def test_a_travel_distance_is_measured_along_its_line_from_the_dot(tmp_path):
    from model3d.fire import find_fire
    p = _fire_sheet_with_dot(tmp_path)
    with open_page(p, 0) as page:
        clip = fitz.Rect(40, 40, 460, 260)
        plan = find_fire(page, clip)
    assert len(plan.route_checks) == 1
    text, printed_mm, drawn_pt = plan.route_checks[0]
    assert text == "17'-7\"" and printed_mm == pytest.approx(17 * 304.8 + 7 * 25.4)
    assert drawn_pt == pytest.approx(134.37 + 170, abs=0.5)


def test_a_route_with_no_start_dot_gives_no_check(tmp_path):
    from model3d.fire import find_fire
    p = _fire_sheet_with_dot(tmp_path, dot=False)
    with open_page(p, 0) as page:
        assert find_fire(page, fitz.Rect(40, 40, 460, 260)).route_checks == []


def test_the_viewer_gives_each_travel_distance_its_drawn_length(tmp_path):
    from model3d.build_model import main
    p = _fire_sheet_with_dot(tmp_path)
    out = tmp_path / "run"
    assert main([p, "--box", *FIRE_BOX, "--printed-scale", "1:50", "--out", str(out)]) == 0
    rep = json.load(open(out / "report.json", encoding="utf-8"))
    drawn = (134.37 + 170) * MM_PER_PT_1_50 / 1000
    assert rep["fire"]["route_checks"] == [{"printed": "17'-7\"", "printed_m": pytest.approx(5.359, abs=0.001),
                                            "drawn_m": pytest.approx(drawn, abs=0.01)}]
    assert f"travel distance, drawn {drawn:.1f} m" in open(out / "viewer.html", encoding="utf-8").read()


# ---------- doors against standard leaf widths ----------

from model3d.quality import door_leaves, grade_model  # noqa: E402

IN = 25.4


def test_door_leaves_counts_doors_of_a_standard_width():
    assert door_leaves([36 * IN, 42 * IN, 48 * IN, 30 * IN, 2 * 32 * IN]) == {"doors": 5, "standard": 1.0}
    assert door_leaves([1233] * 10) == {"doors": 10, "standard": 0.0}   # HPHA at its printed scale
    assert door_leaves([914] * 4) is None                                # too few to say


def test_a_printed_scale_whose_doors_are_no_standard_width_is_flagged():
    g = grade_model("printed 1:192 (no dimensions to measure in the view)", True, True, 1.0,
                    door_widths_mm=[1233] * 12 + [1437] * 8, imperial=True)
    assert g["grade"] == "Low" and any("standard door width" in r for r in g["reasons"])
    assert g["checks"]["door_leaves"] == {"doors": 20, "standard": 0.0}
    ok = grade_model("printed 1:50 (no dimensions to measure in the view)", True, True, 1.0,
                     door_widths_mm=[914.4] * 20, imperial=True)
    assert not any("standard door width" in r for r in ok["reasons"])
    metric = grade_model("printed 1:100 (no dimensions to measure in the view)", True, True, 1.0,
                         door_widths_mm=[1233] * 20, imperial=False)   # leaf sizes are checked on imperial sheets only
    assert not any("standard door width" in r for r in metric["reasons"])


def test_a_scale_measured_on_the_sheet_counts_as_confirmed():
    g = grade_model("measured 1:142 from the sheet's printed sizes (6 of 6 agree: 4 level marks, 2 travel distances; "
                    "x0.742 of the printed 1:192)", True, True, 1.0, door_widths_mm=[914.4] * 20, imperial=True)
    assert g["grade"] == "High" and g["reasons"] == []


def test_a_scale_from_the_jobs_sections_stays_unconfirmed_on_this_sheet():
    g = grade_model("job sections 1:142 from level marks on 4 other sheets (x0.742 of the printed 1:192)",
                    True, True, 1.0, door_widths_mm=[914.4] * 20, imperial=True, scale_factor=0.742)
    assert g["grade"] == "Medium" and any("the job's section sheets" in r for r in g["reasons"])
    # its own doors fit standard widths at the printed scale and not at the job's: a hard fault
    bad = grade_model("job sections 1:142 from level marks on 4 other sheets (x0.742 of the printed 1:192)",
                      True, True, 1.0, door_widths_mm=[678] * 20, imperial=True, scale_factor=0.742)
    assert bad["grade"] == "Low" and any("printed scale" in r and "standard" in r for r in bad["reasons"])


# ---------- the build applies it ----------

def test_a_plan_takes_the_scale_its_sheets_section_measures(tmp_path):
    from model3d.build_sheet import build_sheet
    p = plan_and_section_sheet(str(tmp_path / "sheet.pdf"), 0.75)
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False)
    plan = next(v for v in s["views"] if v["kind"] == "floor_plan")
    rep = json.load(open(tmp_path / "out" / plan["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["mm_per_pt"] == pytest.approx(mm_per_pt(50) * 0.75, rel=0.005)
    assert rep["scale_source"].startswith("measured 1:38 from the sheet's printed sizes")
    assert "3 level marks" in rep["scale_source"] and "printed 1:50" in rep["scale_source"]
    assert rep["scale_check"]["factor"] == pytest.approx(0.75, abs=0.003)
    assert not any("printed label" in r for r in rep["quality"]["reasons"])


def test_a_section_that_agrees_with_the_label_confirms_it(tmp_path):
    from model3d.build_sheet import build_sheet
    p = plan_and_section_sheet(str(tmp_path / "sheet.pdf"), 1.0)
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False)
    plan = next(v for v in s["views"] if v["kind"] == "floor_plan")
    rep = json.load(open(tmp_path / "out" / plan["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["mm_per_pt"] == pytest.approx(mm_per_pt(50), rel=1e-4)
    assert rep["scale_source"].startswith("printed 1:50, confirmed by the sheet's printed sizes")


def test_a_plan_with_no_sizes_of_its_own_takes_the_jobs_factor_for_its_page_size(tmp_path):
    from test_vision_model3d_detail import make_detail_sheet
    from model3d.build_sheet import build_sheet
    p = make_detail_sheet(str(tmp_path / "plan.pdf"))  # 600 x 400 pt, a floor plan at 1:50
    levels = {"levels": {}, "dropped": {},
              "scale": {"by_page": [{"page_pt": [600, 400], "factor": 1.2, "sheets": ["S-301", "S-302"], "gaps": 6}]}}
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False, levels=levels)
    rep = json.load(open(tmp_path / "out" / s["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["mm_per_pt"] == pytest.approx(mm_per_pt(50) * 1.2, rel=1e-4)   # its 10 pt walls stay walls
    assert rep["scale_source"].startswith("job sections 1:60 from level marks on 2 sheets of its size")
    other = {"levels": {}, "dropped": {}, "scale": {"by_page": [dict(levels["scale"]["by_page"][0], page_pt=[800, 700])]}}
    s2 = build_sheet(p, str(tmp_path / "out2"), check=False, preview=False, levels=other)
    rep2 = json.load(open(tmp_path / "out2" / s2["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep2["mm_per_pt"] == pytest.approx(mm_per_pt(50), rel=1e-4)   # another page size: printed differently


def _plan_with_doors(path, n=6):
    """600 x 400 pt: a floor plan at 1/4" = 1'-0" (1:48), walls on A-WALL, ``n`` doors of 54 pt (914 mm, a 36" leaf)
    hinged on the south wall with their leaves drawn open, on A-DOOR-SWNG."""
    from test_vision_model3d_detail import K
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    wall = doc.add_ocg("A-WALL", on=True)
    door = doc.add_ocg("A-DOOR-SWNG", on=True)
    anno = doc.add_ocg("A-ANNO-NPLT", on=True)
    page.draw_rect(fitz.Rect(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(60, 60, 440, 240), color=(0, 0, 0), width=1, oc=wall)
    sh = page.new_shape()
    for i in range(n):
        hx = 70 + 60 * i
        sh.draw_bezier((hx + 54, 240), (hx + 54, 240 - K * 54), (hx + K * 54, 186), (hx, 186))
        sh.finish(color=(0, 0, 0), width=0.5, oc=door)
        sh.draw_rect(fitz.Rect(hx - 2, 186, hx + 2, 240))
        sh.finish(color=(0, 0, 0), width=0.5, oc=door)
    sh.commit()
    page.draw_rect(fitz.Rect(40, 40, 460, 270), color=(0.5, 0.5, 0.5), width=0.5, oc=anno)
    page.insert_text(fitz.Point(48, 288), "1", fontsize=14)
    page.insert_text(fitz.Point(70, 288), "FLOOR PLAN - LEVEL 2", fontsize=14)
    page.insert_text(fitz.Point(70, 302), "SCALE: 1/4\" = 1'-0\"", fontsize=9)
    doc.save(path)
    return path


def test_the_jobs_factor_is_not_taken_when_the_views_doors_fit_the_printed_scale(tmp_path):
    # HPHA-06874's HVAC plans: on the job's page size, but their doors are standard widths at the printed 1/4"
    # (80-86 %) and none at x0.742: the sheet is true to its label
    from model3d.build_sheet import build_sheet
    p = _plan_with_doors(str(tmp_path / "plan.pdf"))
    s0 = build_sheet(p, str(tmp_path / "out0"), check=False, preview=False)   # the doors are found at all
    rep0 = json.load(open(tmp_path / "out0" / s0["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep0["doors"]["count"] == 6
    levels = {"levels": {}, "dropped": {}, "scale": {"by_page": [{"page_pt": [600, 400], "factor": 0.742,
                                                                     "sheets": ["S-301", "S-302"], "gaps": 6}]}}
    s = build_sheet(p, str(tmp_path / "out"), check=False, preview=False, levels=levels)
    rep = json.load(open(tmp_path / "out" / s["views"][0]["folder"] / "3d" / "report.json", encoding="utf-8"))
    assert rep["mm_per_pt"] == pytest.approx(mm_per_pt(48), rel=1e-4)
    assert rep["scale_source"].startswith("printed 1:48")
    assert "the job's sections say x0.742" in rep["scale_source"] and "doors" in rep["scale_source"]
    assert rep["scale_check"]["job_rejected"]["standard_at_printed"] >= 0.6
    assert rep["quality"]["grade"] != "Low"
