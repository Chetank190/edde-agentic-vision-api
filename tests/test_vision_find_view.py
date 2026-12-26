"""Plan-view finder and pair-gap gate."""

import fitz
import pytest

from conftest import make_sheet
from model3d.find_view import find_plan_view, pick_view_heuristic, wall_drawing_bbox
from model3d.pair_gate import decide_pairs
from page_source import open_page


def test_wall_bbox_on_fixture(sheet):
    with open_page(sheet) as page:
        pick = wall_drawing_bbox(page)
    assert pick is not None
    assert pick.source == "wall_bbox"
    x0, y0, x1, y1 = pick.region
    assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
    # wall room is left of the notes strip
    assert x1 < 0.95


def test_pick_view_heuristic_prefers_walls(sheet):
    with open_page(sheet) as page:
        pick = pick_view_heuristic(page)
    assert pick.source == "wall_bbox"
    assert pick.region != [0.0, 0.0, 1.0, 1.0]


def test_find_plan_view_no_client(sheet):
    with open_page(sheet) as page:
        pick = find_plan_view(page, client=None)
    assert pick.source == "wall_bbox"


def test_decide_pairs_rejects_spread_casework():
    measured = {
        "fill_polygons": 12,
        "pair_rectangles": 40,
        "gap_peak_share": 0.12,
        "gap_share_150_600": 0.72,
    }
    d = decide_pairs(measured)
    assert d.use_pairs is False
    assert "casework" in d.reason


def test_decide_pairs_accepts_peak():
    measured = {
        "fill_polygons": 8,
        "pair_rectangles": 20,
        "gap_peak_share": 0.45,
        "gap_share_150_600": 0.30,
    }
    d = decide_pairs(measured)
    assert d.use_pairs is True


def test_decide_pairs_force_flags():
    measured = {"fill_polygons": 1, "pair_rectangles": 5, "gap_peak_share": 0.5, "gap_share_150_600": 0.2}
    assert decide_pairs(measured, force_no_pairs=True).use_pairs is False
    assert decide_pairs(measured, force_pairs=True).use_pairs is True


def test_blank_pdf_whole_page(tmp_path):
    path = str(tmp_path / "empty.pdf")
    doc = fitz.open()
    doc.new_page(width=200, height=200)
    doc.save(path)
    doc.close()
    with open_page(path) as page:
        pick = pick_view_heuristic(page)
    assert pick.source == "whole_page"


def test_scale_cluster_splits_vertical_bands(tmp_path):
    """Two stacked scale labels → one band ≤ ~48% page height (not a glued full-height crop)."""
    from model3d.find_view import REJECT_TITLE, scale_cluster_bbox

    assert REJECT_TITLE.search("06 HOARDING PLAN")
    assert REJECT_TITLE.search("KEY PLAN")
    assert REJECT_TITLE.search("NTS")

    path = str(tmp_path / "bands.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=900)
    # Enough words for Page.has_text (≥30); upper floor plan vs lower hoarding / NTS.
    filler = " ".join(f"NOTE{i}" for i in range(25))
    page.insert_text((40, 40), filler, fontsize=8)
    page.insert_text((80, 120), "FLOOR PLAN LEVEL 2", fontsize=14)
    page.insert_text((80, 150), "SCALE 1:100", fontsize=11)
    page.insert_text((80, 700), "HOARDING PLAN", fontsize=14)
    page.insert_text((80, 730), "SCALE 1:200", fontsize=11)
    page.insert_text((80, 760), "NTS", fontsize=11)
    doc.save(path)
    doc.close()
    with open_page(path) as p:
        assert p.has_text
        pick = scale_cluster_bbox(p)
    assert pick is not None
    assert pick.source == "scale_cluster"
    x0, y0, x1, y1 = pick.region
    assert y1 - y0 <= 0.55
    # Prefer the upper floor-plan band, not the hoarding / NTS cluster near the bottom.
    assert y1 < 0.75
