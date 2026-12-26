"""The selective Document Intelligence pass sends a file at most once (no Azure: the call is faked).

Until 2026-11-27 run_extract re-classified every row on each workbook rebuild and sent a scan's page
again each time; --reclean sent it again too.
"""

import pytest

from extract import classification as cls_mod


@pytest.fixture()
def page(tmp_path):
    p = tmp_path / "scan.pdf"
    p.write_bytes(b"%PDF-1.4 fake")
    return str(p)


@pytest.fixture(autouse=True)
def reset():
    cls_mod.configure_docintel(None, live=True)
    yield
    cls_mod.configure_docintel(None, live=True)


def test_a_file_is_sent_once_per_process(page, tmp_path):
    calls = []
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    fake = lambda p: calls.append(p) or "BUILDING 103"  # noqa: E731
    assert cls_mod.docintel_text(page, call=fake) == ("BUILDING 103", "sent")
    assert cls_mod.docintel_text(page, call=fake) == ("BUILDING 103", "sent")   # same answer, no new call
    assert len(calls) == 1 and cls_mod.docintel_pages_sent() == 1


def test_reclean_reads_the_kept_text_and_never_calls(page, tmp_path):
    cache = str(tmp_path / "cache")
    cls_mod.configure_docintel(cache, live=True)
    cls_mod.docintel_text(page, call=lambda p: "BUILDING 172")
    cls_mod.configure_docintel(cache, live=False)                    # a later --reclean of that run
    boom = lambda p: pytest.fail("Azure called on a re-clean")  # noqa: E731
    assert cls_mod.docintel_text(page, call=boom) == ("BUILDING 172", "cache")
    assert cls_mod.docintel_pages_sent() == 0


def test_switched_off_and_failed_calls(page, tmp_path):
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=False)          # --no-docintel
    assert cls_mod.docintel_text(page, call=lambda p: pytest.fail("called")) == ("", "off")
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)

    def broken(p):
        raise RuntimeError("503")

    assert cls_mod.docintel_text(page, call=broken) == ("", "failed")
    assert not (tmp_path / "cache").exists()                                   # a failure is not kept
    assert cls_mod.docintel_pages_sent() == 0
    assert cls_mod.docintel_text(str(tmp_path / "missing.pdf")) == ("", "")


def test_classify_read_marks_the_sheet(page, monkeypatch, tmp_path):
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    monkeypatch.setattr(cls_mod, "_docintel_call", lambda p: "")
    monkeypatch.setattr(cls_mod, "classify_sheet", lambda *a, **k: {"buildings_cell": None})
    monkeypatch.setattr(cls_mod, "_apply_printed_discipline", lambda row, org, values: row)
    kw = dict(cleaned_values={}, project_text="", pdf_text="", text_incomplete=False, path=page)
    assert cls_mod.classify_read(None, None, has_text=False, **kw)["classification_docintel"] == "sent"
    assert cls_mod.classify_read(None, None, has_text=True, **kw)["classification_docintel"] is None
    assert "classification_docintel" in cls_mod.CLASSIFICATION_COLUMNS


def test_the_pass_reads_the_page_with_the_read_model(page, monkeypatch):
    """Since 2026-11-28 the pass sends its page to prebuilt-read (C$2.11 per 1,000 against C$42.11; the same Building
    on 13 of 14 sheets, learning/21); EDDE_VISION_DOCINTEL_MODEL=custom goes back to EDDE's custom model."""
    import types

    import azure_analyze
    import azure_upload
    import config

    sent = []
    monkeypatch.setattr(config, "docintel_credentials",
                        lambda: {"ENDPOINT": "https://x.invalid", "API_KEY": "k", "CUSTOM_MODEL_ID": "edde-custom"})
    monkeypatch.setattr(azure_upload, "configure", lambda tier, mb: 0)
    monkeypatch.setattr(azure_upload, "prepare_upload", lambda path, limit, **kw: types.SimpleNamespace(path=path))
    monkeypatch.setattr(azure_analyze, "to_legacy_result", lambda r: r)
    monkeypatch.setattr(azure_analyze, "analyze_document", lambda ep, key, model, path, **kw: sent.append(model)
                        or types.SimpleNamespace(content="BUILDING 103", pages=[], documents=[]))
    monkeypatch.setattr(config, "DOCINTEL_MODEL", "read")
    assert cls_mod._docintel_call(page) == "BUILDING 103" and sent == ["prebuilt-read"]
    monkeypatch.setattr(config, "DOCINTEL_MODEL", "custom")
    cls_mod._docintel_call(page)
    assert sent[-1] == "edde-custom"


def test_the_model_and_its_price():
    import config

    assert config._docintel_model("") == "read" and config._docintel_model(" Custom ") == "custom"
    with pytest.raises(ValueError):
        config._docintel_model("prebuilt-layout")
    # Azure's CAD list, Canada Central: S0 Read Pages (0-1M a month) and S0 Custom Pages, as billed (learning/21)
    assert config.docintel_cad_per_page("read") == pytest.approx(0.0021056)
    assert config.docintel_cad_per_page("custom") == pytest.approx(0.0421125)
    assert config.DOCINTEL_CUSTOM_CAD_PER_PAGE == pytest.approx(0.0421125)


def test_classify_read_records_the_model_it_paid(page, monkeypatch, tmp_path):
    import config

    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    monkeypatch.setattr(config, "DOCINTEL_MODEL", "read")
    monkeypatch.setattr(cls_mod, "_docintel_call", lambda p: "")
    monkeypatch.setattr(cls_mod, "classify_sheet", lambda *a, **k: {"buildings_cell": None})
    monkeypatch.setattr(cls_mod, "_apply_printed_discipline", lambda row, org, values: row)
    kw = dict(cleaned_values={}, project_text="", pdf_text="", text_incomplete=False, path=page)
    row = cls_mod.classify_read(None, None, has_text=False, **kw)
    assert (row["classification_docintel"], row["classification_docintel_model"]) == ("sent", "read")
    assert cls_mod.classify_read(None, None, has_text=True, **kw)["classification_docintel_model"] is None
    assert "classification_docintel_model" in cls_mod.CLASSIFICATION_COLUMNS


def test_every_scan_goes_to_read_when_switched_on(page, monkeypatch, tmp_path):
    """EDDE_VISION_DOCINTEL_ALL_SCANS=1: a scan whose Buildings vision already found is sent to Read once as well,
    so its discipline and the Document # check get the page's OCR text (learning/27: MEX-04218, a fire alarm
    sheet, lost that text when its building was found earlier and went Electrical → Mechanical)."""
    import config

    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    monkeypatch.setattr(cls_mod, "_docintel_call", lambda p: "FIRE ALARM RISER DIAGRAM")
    seen = []

    def building_found(*a, **k):
        seen.append(k.get("ocr_text") or "")
        return {"buildings_cell": "Torre Del Lago"}

    monkeypatch.setattr(cls_mod, "classify_sheet", building_found)
    monkeypatch.setattr(cls_mod, "_apply_printed_discipline", lambda row, org, values: row)
    kw = dict(cleaned_values={}, project_text="", pdf_text="", text_incomplete=False, path=page)
    monkeypatch.setattr(config, "DOCINTEL_ALL_SCANS", False)
    assert cls_mod.classify_read(None, None, has_text=False, **kw)["classification_docintel"] is None
    monkeypatch.setattr(config, "DOCINTEL_ALL_SCANS", True)
    row = cls_mod.classify_read(None, None, has_text=False, **kw)
    assert row["classification_docintel"] == "sent" and "FIRE ALARM RISER DIAGRAM" in seen[-1]
    seen.clear()
    assert cls_mod.classify_read(None, None, has_text=True, **kw)["classification_docintel"] is None  # text layer: never
    assert len(seen) == 1


def test_the_all_scans_switch_reads_the_environment(monkeypatch):
    import config

    for raw, want in (("", False), ("0", False), ("1", True), (" yes ", True), ("off", False), ("true", True)):
        monkeypatch.setenv("EDDE_VISION_DOCINTEL_ALL_SCANS", raw)
        assert config._flag("EDDE_VISION_DOCINTEL_ALL_SCANS") is want, raw
    monkeypatch.delenv("EDDE_VISION_DOCINTEL_ALL_SCANS")
    assert config._flag("EDDE_VISION_DOCINTEL_ALL_SCANS") is False


def test_a_scan_over_azures_pixel_limit_is_scaled_down_first(monkeypatch, tmp_path):
    """Read refuses an image over 10,000 px on a side (InvalidContentDimensions). EDDE resizes every scan before
    Azure (utils.resize_image); the pass sent the original, and Africa046.tif (7,481 × 10,092) came back with no
    text, silently (learning/28)."""
    import types

    import azure_analyze
    import config
    from PIL import Image

    big = tmp_path / "big.tif"
    Image.new("L", (10092, 300), 255).save(big)
    small = tmp_path / "small.tif"
    Image.new("L", (4000, 300), 255).save(small)
    posted = []

    def analyze(ep, key, model, path, **kw):
        with Image.open(path) as im:
            posted.append(im.size)
        return types.SimpleNamespace(content="TEXT", pages=[], documents=[])

    monkeypatch.setattr(config, "docintel_credentials",
                        lambda: {"ENDPOINT": "https://x.invalid", "API_KEY": "k", "CUSTOM_MODEL_ID": "m"})
    monkeypatch.setattr(azure_analyze, "analyze_document", analyze)
    monkeypatch.setattr(azure_analyze, "to_legacy_result", lambda r: r)
    assert cls_mod._docintel_call(str(big)) == "TEXT"
    assert max(posted[-1]) <= 10000 and posted[-1][0] > 9900          # scaled to the limit, not further
    cls_mod._docintel_call(str(small))
    assert posted[-1] == (4000, 300)                                    # within the limit: as it is


def _ocr_legacy(lines, unit="inch", width=34.0, height=22.0):
    """A Document Intelligence answer in azure_analyze's legacy shape, for extract/ocr_lines."""
    from types import SimpleNamespace as NS

    legacy_lines, page_words = [], []
    for content, polygon, confs in lines:
        words = [NS(content=w, confidence=c) for w, c in zip(content.split(), confs)]
        page_words += words
        legacy_lines.append(NS(content=content, polygon=[NS(x=x, y=y) for x, y in polygon],
                               get_words=(lambda ws=words: ws)))
    return NS(pages=[NS(unit=unit, width=width, height=height, lines=legacy_lines, words=page_words)])


def test_the_one_document_intelligence_call_keeps_its_lines(tmp_path, monkeypatch):
    """Where the Buildings pass or the summary check sends a scan (classification._docintel_call), the lines of that
    same answer are kept: the OCR table costs no call of its own."""
    import azure_analyze
    import azure_upload
    import config
    from PIL import Image
    from types import SimpleNamespace as NS

    from extract import ocr_lines

    scan = str(tmp_path / "S.tif")
    Image.new("L", (200, 100), 255).save(scan)
    legacy = _ocr_legacy([("561-901", [(1, 2), (3, 2), (3, 3), (1, 3)], [0.98])], unit="pixel", width=200, height=100)
    legacy.content = "561-901"
    calls = []
    monkeypatch.setattr(config, "docintel_credentials", lambda: {"ENDPOINT": "e", "API_KEY": "k", "CUSTOM_MODEL_ID": "c"})
    monkeypatch.setattr(azure_upload, "configure", lambda *a, **k: None)
    monkeypatch.setattr(azure_upload, "prepare_upload", lambda path, limit, out_stem, pdf_path=None: NS(path=path))
    monkeypatch.setattr(azure_analyze, "analyze_document", lambda *a, **k: calls.append(a) or "RESULT")
    monkeypatch.setattr(azure_analyze, "to_legacy_result", lambda result: legacy)
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    try:
        assert cls_mod.docintel_text(scan) == ("561-901", "sent")
        rows, meta = ocr_lines.table(scan)
        assert len(calls) == 1  # the pass's call; the table made none
        assert meta["text_source"] == "document_intelligence"
        assert [r["Word_Content"] for r in rows] == ["561-901"]
    finally:
        cls_mod.configure_docintel(None)
