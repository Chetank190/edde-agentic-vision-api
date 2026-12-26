import os
import sys

import fitz
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
VISION_ROOT = os.path.dirname(HERE)
if VISION_ROOT not in sys.path:
    sys.path.insert(0, VISION_ROOT)

import config  # noqa: E402,F401  (.env; this folder on sys.path)

@pytest.fixture(autouse=True, scope="session")
def _vision_engine_test_seal_key():
    """The ported engine keeps the bifurcation seal key out of source like EDDE's, so the ported
    tests that seal client documents register a throwaway key (edde-api tests/conftest.py does the
    same for its own ``discipline_engine.document_seal``)."""
    try:
        from cryptography.fernet import Fernet

        from vision_engine import document_seal
    except ImportError:
        yield
        return
    document_seal.register_key("k1", Fernet.generate_key())
    yield


@pytest.fixture(autouse=True)
def _no_live_document_intelligence(monkeypatch, request):
    """No test sends a page to Azure's Read: a scan whose summary has nothing to check against now asks for its
    Read text (run_extract.ocr_for_unchecked_summary, 2026-12-22). A test that wants Read text patches
    ``_docintel_call`` itself; here the call fails, as an unreachable service would, and the cache is not kept.
    test_vision_docintel_once tests ``_docintel_call`` itself, with Azure faked below it."""
    if request.node.module.__name__.endswith("test_vision_docintel_once"):
        yield
        return
    from extract import classification as cls_mod

    def refused(path):
        raise RuntimeError("no live Document Intelligence in the tests")
    monkeypatch.setattr(cls_mod, "_docintel_call", refused)
    yield


SYMBOL_CENTERS = [(100, 300), (160, 300), (220, 300), (280, 300), (340, 300)]


def make_sheet(path, rotation=0, with_ocg=True):
    """600 x 400 pt sheet: a FURN layer box, a WALL layer room (double lines 10 pt apart),
    5 identical small symbols, a dimension line of 400 pt labelled 8000 (mm), and text."""
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    furn = doc.add_ocg("A-FURN", on=True) if with_ocg else 0
    wall = doc.add_ocg("A-WALL", on=True) if with_ocg else 0
    page.draw_rect(fitz.Rect(250, 120, 330, 180), color=(1, 0, 0), fill=(1, 0, 0), oc=furn)
    # room 400 x 200 pt, walls 10 pt thick (outer and inner outlines)
    page.draw_rect(fitz.Rect(50, 50, 450, 250), color=(0, 0, 0), width=1, oc=wall)
    page.draw_rect(fitz.Rect(60, 60, 440, 240), color=(0, 0, 0), width=1, oc=wall)
    for cx, cy in SYMBOL_CENTERS:
        page.draw_rect(fitz.Rect(cx - 6, cy - 6, cx + 6, cy + 6), color=(0, 0, 1), width=0.5)
        page.draw_line(fitz.Point(cx - 6, cy - 6), fitz.Point(cx + 6, cy + 6), color=(0, 0, 1), width=0.5)
    # dimension: line from x=50 to x=450 at y=30, text "8000" centred above
    page.draw_line(fitz.Point(50, 30), fitz.Point(450, 30), color=(0, 0, 0), width=0.3)
    page.draw_line(fitz.Point(50, 25), fitz.Point(50, 35), color=(0, 0, 0), width=0.3)
    page.draw_line(fitz.Point(450, 25), fitz.Point(450, 35), color=(0, 0, 0), width=0.3)
    page.insert_text(fitz.Point(238, 27), "8000", fontsize=8)
    # vertical dimension: x=470, y 50..250 -> 4000 mm, text rotated 90
    page.draw_line(fitz.Point(470, 50), fitz.Point(470, 250), color=(0, 0, 0), width=0.3)
    page.insert_text(fitz.Point(467, 160), "4000", fontsize=8, rotate=90)
    page.insert_text(fitz.Point(480, 380), "DRAWING NO. A-101", fontsize=10)
    page.insert_text(fitz.Point(480, 392), "SCALE 1:50", fontsize=8)
    notes = ("GENERAL NOTES: VERIFY ALL DIMENSIONS ON SITE BEFORE STARTING WORK. REPORT ANY "
             "DISCREPANCY TO THE CONSULTANT. DO NOT SCALE DRAWINGS. ALL WORK TO CONFORM TO THE "
             "BUILDING CODE AND THE OWNER STANDARDS.")
    page.insert_textbox(fitz.Rect(480, 40, 595, 250), notes, fontsize=6)
    if rotation:
        page.set_rotation(rotation)
    doc.save(path)
    doc.close()
    return path


@pytest.fixture
def sheet(tmp_path):
    return make_sheet(str(tmp_path / "sheet.pdf"))


@pytest.fixture
def rotated_sheet(tmp_path):
    return make_sheet(str(tmp_path / "sheet_r90.pdf"), rotation=90)
