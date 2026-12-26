"""extract/ocr_lines.py: each drawing's text lines in edde-api's OCR table layout (its ocr_data documents and
<Folder>_box.xlsx), made with no new Azure call."""
import json
import os
from types import SimpleNamespace as NS

import fitz
import pytest

from extract import classification as cls_mod
from extract import ocr_lines


def _pdf(path, text_at=((72, 144, "FIRST FLOOR PLAN"), (360, 500, "A-101")), rotate=0, size=(612, 792)):
    doc = fitz.open()
    page = doc.new_page(width=size[0], height=size[1])
    for x, y, text in text_at:
        page.insert_text((x, y), text, fontsize=12)
    if rotate:
        page.set_rotation(rotate)
    doc.save(path)
    doc.close()
    return path


def _corners(boundary):
    return [tuple(float(v) for v in pt.strip(" []").split(",")) for pt in boundary.split("], [")]


def test_a_vector_sheet_gives_its_text_layer_lines_in_inches(tmp_path):
    path = _pdf(str(tmp_path / "A-101.pdf"))
    rows, meta = ocr_lines.table(path)
    assert meta["text_source"] == "pdf_text_layer" and meta["unit"] == "inch"
    assert [r["Word_Content"] for r in rows] == ["FIRST FLOOR PLAN", "A-101"]
    assert [r["Line_Number"] for r in rows] == [0, 1]  # 0-based, as edde-api's line index
    first = rows[0]
    assert first["Image_Name"] == "A-101.pdf" and first["path"] == path
    assert first["Image_Directory"] == str(tmp_path)
    assert first["avg_word_confidence"] == 1.0  # the PDF's own text: exact
    xs, ys = zip(*_corners(first["Line_Boundary"]))
    assert min(xs) == pytest.approx(1.0, abs=0.02)  # inserted at x = 72 pt = 1 in
    assert max(ys) == pytest.approx(2.0, abs=0.1)  # baseline at y = 144 pt = 2 in
    assert list(first) == ocr_lines.COLUMNS


def test_a_rotated_sheet_gives_the_lines_as_the_page_is_shown(tmp_path):
    path = _pdf(str(tmp_path / "R.pdf"), text_at=((72, 144, "TITLE"),), rotate=90)
    rows, _ = ocr_lines.table(path)
    xs, ys = zip(*_corners(rows[0]["Line_Boundary"]))
    # shown rotated 90°, the page is 11 in wide and 8.5 in tall: every corner inside it
    assert all(0 <= x <= 11.0 for x in xs) and all(0 <= y <= 8.5 for y in ys)
    assert max(xs) > 8.5  # 2 in from the unrotated top lands near the shown right edge (11 - 2 = 9 in)


def _legacy(lines, unit="inch", width=34.0, height=22.0):
    page_words = []
    legacy_lines = []
    for content, polygon, confs in lines:
        words = [NS(content=w, confidence=c) for w, c in zip(content.split(), confs)]
        page_words += words
        legacy_lines.append(NS(content=content, polygon=[NS(x=x, y=y) for x, y in polygon],
                               get_words=(lambda ws=words: ws)))
    return NS(pages=[NS(unit=unit, width=width, height=height, lines=legacy_lines, words=page_words)])


def test_document_intelligence_lines_follow_edde_apis_rule():
    got = ocr_lines.docintel_lines(_legacy([
        ("DUCTWORK DEMOLITION", [(1.23456, 2.0), (3.0, 2.0), (3.0, 2.2), (1.23456, 2.2)], [0.99, 0.95]),
        ("~~ ..", [(5, 5), (6, 5), (6, 5.1), (5, 5.1)], [0.3, 0.4]),  # mean 0.35 <= 0.40: dropped, as edde-api
    ]))
    assert got["unit"] == "inch" and got["width"] == 34.0
    assert got["lines"] == [{"n": 0, "text": "DUCTWORK DEMOLITION", "confidence": pytest.approx(0.97),
                             "boundary": "[1.2346, 2.0], [3.0, 2.0], [3.0, 2.2], [1.2346, 2.2]"}]


def test_a_scan_uses_the_lines_its_document_intelligence_read_kept(tmp_path):
    scan = str(tmp_path / "Scans" / "M-101.tif")
    os.makedirs(os.path.dirname(scan))
    from PIL import Image
    Image.new("L", (200, 100), 255).save(scan)
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)
    try:
        ocr_lines.save_docintel_lines(scan, _legacy([("M-101", [(10, 20), (60, 20), (60, 30), (10, 30)], [0.9])],
                                                    unit="pixel", width=200, height=100))
        rows, meta = ocr_lines.table(scan)
        assert meta["text_source"] == "document_intelligence" and meta["unit"] == "pixel"
        assert [(r["Word_Content"], r["Line_Boundary"], r["avg_word_confidence"]) for r in rows] == [
            ("M-101", "[10, 20], [60, 20], [60, 30], [10, 30]", 0.9)]
    finally:
        cls_mod.configure_docintel(None)


def test_a_scan_read_before_the_lines_were_kept_gives_its_text_without_boxes(tmp_path):
    scan = str(tmp_path / "S.tif")
    from PIL import Image
    Image.new("L", (200, 100), 255).save(scan)
    cache = tmp_path / "cache"
    cls_mod.configure_docintel(str(cache), live=False)
    try:
        os.makedirs(cache)
        with open(cls_mod._docintel_content_file(scan), "w", encoding="utf-8") as fh:
            fh.write("DETAIL RAMP RAILING\n561-901\n")
        rows, meta = ocr_lines.table(scan)
        assert meta["text_source"] == "document_intelligence_text"
        assert [(r["Word_Content"], r["Line_Boundary"], r["avg_word_confidence"]) for r in rows] == [
            ("DETAIL RAMP RAILING", "N/A", None), ("561-901", "N/A", None)]
    finally:
        cls_mod.configure_docintel(None)


def test_a_scan_with_no_read_text_has_no_lines_and_no_azure_call(tmp_path, monkeypatch):
    scan = str(tmp_path / "S.tif")
    from PIL import Image
    Image.new("L", (200, 100), 255).save(scan)
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    monkeypatch.setattr(cls_mod, "_docintel_call", lambda path: pytest.fail("no Azure call for OCR lines"))
    try:
        rows, meta = ocr_lines.table(scan)
        assert rows == [] and meta["text_source"] == "none"
    finally:
        cls_mod.configure_docintel(None)


def test_save_docintel_lines_keeps_them_beside_the_text_by_content(tmp_path):
    scan = str(tmp_path / "S.tif")
    from PIL import Image
    Image.new("L", (20, 10), 255).save(scan)
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)
    try:
        target = ocr_lines.save_docintel_lines(scan, _legacy([("X", [(0, 0), (1, 0), (1, 1), (0, 1)], [1.0])]))
        assert target == cls_mod._docintel_content_file(scan)[:-len(".txt")] + ".lines.json"
        assert json.load(open(target, encoding="utf-8"))["lines"][0]["text"] == "X"
    finally:
        cls_mod.configure_docintel(None)
