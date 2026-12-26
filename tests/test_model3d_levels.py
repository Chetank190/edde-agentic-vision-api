"""Floor levels from a job's section sheets, and each storey's height (model3d/levels.py, learning/46)."""
import fitz
import pytest

from model3d.levels import datum_m, level_name, level_table, scan, storey_info

FT = 0.3048
IN = 0.0254


@pytest.mark.parametrize("text, metres", [
    ("+23' - 0\"", 23 * FT), ("-10'-0\"", -10 * FT), ("+58' - 2 1/2\"", 58 * FT + 2.5 * IN), ("+0' - 0\"", 0.0),
    ("EL. 104.500", 104.5), ("+3.600", 3.6), ("EL. 12'-6\"", 12.5 * FT),
    ("11' - 6\"", None),   # unsigned: a floor-to-floor dimension, not a level's height
    ("\u00b10' - 0\"", 0.0), ("\u00b17'-3\"", None), ("\u00b12.210", None),  # +- only for the datum: else "about"
    ("104.500", None), ("2021", None), ("LEVEL 3", None),
])
def test_a_level_height_is_signed_or_marked_el(text, metres):
    got = datum_m(text)
    assert (got is None) if metres is None else got == pytest.approx(metres, abs=1e-4)


@pytest.mark.parametrize("text, name", [
    ("LEVEL 3", "Level 3"), ("LEVEL 03", "Level 3"), ("BASEMENT", "Basement"), ("ROOF", "Roof"),
    ("3RD FLOOR", "3rd Floor"), ("LEVEL 6 400 BLOCK", ""), ("LEVEL 3 FLOOR PLAN", ""), ("ROOF DRAIN", ""),
])
def test_a_level_mark_is_the_name_alone(text, name):
    assert level_name(text) == name


# HPHA-06819 and its sheets: 8 levels printed, the basement twice with two heights, the roof of a low block
HPHA = {
    "HPHA-06819": [["Level 1", "+0' - 0\"", 0.0], ["Level 2", "+11' - 6\"", 3.5052], ["Level 3", "+23' - 0\"", 7.0104],
                   ["Level 4", "+34' - 6\"", 10.5156], ["Basement", "-10' - 0\"", -3.048], ["Roof", "+11' - 7\"", 3.5306]],
    "HPHA-06820": [["Level 1", "+0' - 0\"", 0.0], ["Level 2", "+11' - 6\"", 3.5052], ["Level 3", "+23' - 0\"", 7.0104],
                   ["Level 4", "+34' - 6\"", 10.5156], ["Basement", "-5' - 0\"", -1.524], ["Roof", "+11' - 7\"", 3.5306],
                   ["Level 7", "+71' - 6 1/2\"", 21.8059]],
    "HPHA-06821": [["Basement", "-10' - 0\"", -3.048], ["Basement", "-5' - 0\"", -1.524]],
}


def test_levels_are_kept_only_where_the_sheets_agree_and_rise():
    t = level_table(HPHA)
    assert list(t["levels"]) == ["Level 1", "Level 2", "Level 3", "Level 4"]
    assert t["levels"]["Level 3"] == {"elevation_m": 7.0104, "printed": "+23' - 0\"", "marks": 2, "sheets": 2}
    assert "disagree" in t["dropped"]["Basement"]          # -10'-0" twice, -5'-0" twice
    assert "out of order" in t["dropped"]["Roof"]          # below Level 4
    assert "one mark only" in t["dropped"]["Level 7"]


def test_a_level_out_of_order_is_dropped():
    obs = {"A": [["Level 2", "+11'-6\"", 3.5052], ["Level 3", "+9'-0\"", 2.7432], ["Level 4", "+34'-6\"", 10.5156]],
           "B": [["Level 2", "+11'-6\"", 3.5052], ["Level 3", "+9'-0\"", 2.7432], ["Level 4", "+34'-6\"", 10.5156]]}
    t = level_table(obs)
    assert "Level 3" not in t["levels"] and "out of order" in t["dropped"]["Level 3"]


def test_a_storey_gets_its_elevation_and_the_height_to_the_level_above():
    t = level_table(HPHA)
    info = storey_info(t, "Level 3")
    assert info["elevation_m"] == pytest.approx(7.0104) and info["height_m"] == pytest.approx(10.5156 - 7.0104, abs=1e-4)
    assert "Level 3 +23' - 0\" to Level 4 +34' - 6\"" in info["height_source"]
    top = storey_info(t, "Level 4")   # Level 5 not printed: an elevation but no height
    assert top["elevation_m"] == pytest.approx(10.5156) and top["height_m"] is None
    assert storey_info(t, "Level 9") is None and storey_info(t, "") is None
    assert storey_info(t, "Level 03")["storey"] == "Level 3"   # storey_from_title keeps the leading zero


def _section_sheet(path):
    doc = fitz.open()
    page = doc.new_page(width=800, height=600)
    marks = [("LEVEL 4", "+34' - 6\"", 100), ("LEVEL 3", "+23' - 0\"", 200), ("LEVEL 2", "+11' - 6\"", 300)]
    for name, value, y in marks:
        page.draw_line(fitz.Point(80, y), fitz.Point(700, y), color=(0, 0, 0), width=0.5)
        page.insert_text(fitz.Point(710, y - 4), name, fontsize=9)
        page.insert_text(fitz.Point(710, y + 10), value, fontsize=9)
    page.insert_text(fitz.Point(60, 250), "11' - 6\"", fontsize=9)          # a dimension, unsigned
    page.insert_text(fitz.Point(300, 450), "LEVEL 6 400 BLOCK", fontsize=9)  # another block: not a mark
    page.insert_text(fitz.Point(300, 464), "+58' - 2 1/2\"", fontsize=9)
    doc.save(path)
    doc.close()
    return path


def test_a_section_sheet_gives_its_level_marks(tmp_path):
    a = _section_sheet(str(tmp_path / "S-301.pdf"))
    obs = scan([str(tmp_path)])
    assert sorted(obs["S-301"]) == sorted([["Level 4", "+34' - 6\"", 10.5156], ["Level 3", "+23' - 0\"", 7.0104],
                                           ["Level 2", "+11' - 6\"", 3.5052]])
    assert scan([a]) == obs
