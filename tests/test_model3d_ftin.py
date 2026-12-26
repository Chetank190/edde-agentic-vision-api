"""Feet and inches read one way for dimensions, ceiling tags, door heights and level marks (model3d/ftin.py)."""
import pytest

from model3d.ftin import clean, inches
from model3d.heights import ceiling_tag_m, door_height_m
from model3d.levels import datum_m

FT, IN = 0.3048, 0.0254


@pytest.mark.parametrize("parts, total", [
    (("23", "0"), 276), (("3", "4", "1", "2"), 40.5), (("1", "6"), 18),
    # a stacked fraction the PDF runs together (GEN-07268): 2'-9 3/8" printed as 2'-938"
    (("2", "938"), 33.375), (("10", "1012"), 130.5),
    (("2", "99"), None), (("3", "14"), None),   # 12 inches or more that are no fraction: no reading
    ((None, "14"), 14),                         # inches alone may be 12 or more
    (("3", "4", "1", "0"), 40),                 # a zero denominator: no fraction, as before
])
def test_feet_inches_and_a_fraction_are_inches(parts, total):
    got = inches(*parts)
    assert (got is None) if total is None else got == pytest.approx(total)


def test_quote_marks_are_straightened_and_spaces_single():
    assert clean("+23\u2032  -  0\u2033") == "+23' - 0\""
    assert clean("9\u2019-6\u201d") == "9'-6\""
    assert clean(None) == ""


@pytest.mark.parametrize("text, metres", [
    ("+58' - 212\"", 58 * FT + 2.5 * IN),      # Level 6's height with its fraction run together
    ("+8'-15\"", None),                         # 15 inches: no reading (was read as 8'-15")
])
def test_a_level_mark_reads_feet_and_inches_like_a_dimension(text, metres):
    got = datum_m(text)
    assert (got is None) if metres is None else got == pytest.approx(metres, abs=1e-4)


@pytest.mark.parametrize("text, metres", [
    ("CLG 9'-612\"", 9 * FT + 6.5 * IN), ("CLG 8'-15\"", None), ("CLG 9\u2032-6\u2033", 9 * FT + 6 * IN),
])
def test_a_ceiling_tag_reads_feet_and_inches_like_a_dimension(text, metres):
    got = ceiling_tag_m(text)
    assert (got is None) if metres is None else got == pytest.approx(metres, abs=1e-4)


@pytest.mark.parametrize("text, metres", [
    ("7'-0\"", 7 * FT), ("6'-1012\"", 6 * FT + 10.5 * IN), ("6'-13\"", None), ("2134", 2.134),
])
def test_a_door_height_reads_feet_and_inches_like_a_dimension(text, metres):
    got = door_height_m(text)
    assert (got is None) if metres is None else got == pytest.approx(metres, abs=1e-4)
