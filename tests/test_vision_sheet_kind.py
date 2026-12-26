"""Sheet-kind classifier: searchable / scan / raster / vector flags."""

import fitz
import pytest
from PIL import Image

from conftest import make_sheet
from page_source import open_page
from sheet_kind import SheetKind, classify_page, classify_path, kind_from_label_role


def _blank_pdf(path, words=0):
    """``words`` is the number of text tokens ``get_text('words')`` should see."""
    doc = fitz.open()
    # tall page so lines do not overlap and every insert is kept
    page = doc.new_page(width=400, height=max(300, 40 + words * 14))
    for i in range(words):
        page.insert_text(fitz.Point(10, 20 + i * 14), f"WORD{i:03d}")
    doc.save(path)
    doc.close()
    return path


def test_searchable_text_layer_sheet(sheet):
    with open_page(sheet) as page:
        k = classify_page(page)
    assert k.kind == "searchable"
    assert k.has_text is True
    assert k.has_vectors is True
    assert k.has_layers is True
    assert k.route == "cheap_first"
    assert k.vector_plan is True
    assert k.word_count >= 30
    assert k.drawing_count > 0


def test_scan_pdf_few_words(tmp_path):
    path = _blank_pdf(str(tmp_path / "scan.pdf"), words=5)
    k = classify_path(path)
    assert k.kind == "scan"
    assert k.has_text is False
    assert k.route == "full_agent"
    assert k.word_count == 5


def test_searchable_just_at_floor(tmp_path):
    path = _blank_pdf(str(tmp_path / "floor.pdf"), words=30)
    k = classify_path(path)
    assert k.kind == "searchable"
    assert k.route == "cheap_first"
    assert k.has_vectors is False
    assert k.vector_plan is False


def test_raster_jpeg(tmp_path):
    path = str(tmp_path / "scan.jpg")
    Image.new("RGB", (200, 100), (200, 200, 200)).save(path, quality=85)
    k = classify_path(path)
    assert k.kind == "raster"
    assert k.has_text is False
    assert k.has_vectors is False
    assert k.route == "full_agent"
    assert k.vector_plan is False


def test_kind_from_label_role():
    assert kind_from_label_role("text_layer") == "searchable"
    assert kind_from_label_role("scan") == "scan"
    assert kind_from_label_role("raster") == "raster"
    assert kind_from_label_role("") is None


def test_summary_dict(sheet):
    k = classify_path(sheet)
    s = k.summary()
    assert s["kind"] == "searchable"
    assert set(s) == set(SheetKind.__dataclass_fields__)
