"""Offline tests for --jobs-csv and scripts/cost_study.py (no Azure, no baseline-cad-api)."""

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import cost_study as cs  # noqa: E402
from extract.run_extract import jobs_from_csv  # noqa: E402


def _csv(path, rows, cols):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def test_jobs_csv_org_per_row_and_defaults(tmp_path):
    p = tmp_path / "jobs.csv"
    _csv(p, [{"path": "a.pdf", "uid": "UHN-000001", "org": "uhn", "page": "2"},
             {"path": "b.tif", "uid": "", "org": "", "page": ""}], ["path", "uid", "org", "page"])
    jobs = jobs_from_csv(str(p), default_org="cn_tower")
    assert jobs[0][1:] == (2, "uhn", "UHN-000001")
    assert jobs[1][1:] == (0, "cn_tower", "b")          # uid from the file name, the default org
    assert os.path.isabs(jobs[0][0])


def test_jobs_csv_refuses_a_repeated_uid(tmp_path):
    p = tmp_path / "jobs.csv"
    _csv(p, [{"path": "a.pdf", "uid": "X-1"}, {"path": "b.pdf", "uid": "X-1"}], ["path", "uid"])
    with pytest.raises(ValueError, match="twice"):
        jobs_from_csv(str(p))


def test_size_class_by_long_side():
    assert cs.size_class(8.5, 11) == "A (letter/legal)"
    assert cs.size_class(17, 11) == "B (11x17)"
    assert cs.size_class(36, 24) == "D (24x36)"
    assert cs.size_class(48, 36) == "E (36x48)"
    assert cs.size_class(105, 78) == "E+ (over 48 in)"


def test_is_drawing_keeps_documents_out():
    base = {"path": r"D:\BaseLINE CAD Services\x\A-101.pdf", "uid": "A-101", "ext": ".pdf",
            "size_class": "D (24x36)", "words": "400", "drawings": "5000", "w_in": "36", "h_in": "24"}
    assert cs.is_drawing(dict(base, kind="vector_text"))
    assert not cs.is_drawing(dict(base, kind="vector_text", drawings="40"))        # text with a border
    assert not cs.is_drawing(dict(base, kind="vector_text", path=r"D:\x\Warranty Letter.pdf"))
    letter_scan = dict(base, kind="scan_pdf", size_class="A (letter/legal)", uid="20181106121817_001")
    assert not cs.is_drawing(letter_scan)                                           # a scanned letter
    assert cs.is_drawing(dict(letter_scan, uid="CNT-00418"))                       # a Unique ID is a drawing
    assert cs.is_drawing(dict(base, kind="raster_file", ext=".tif", w_in="11", h_in="8"))
    assert not cs.is_drawing(dict(base, kind="raster_file", ext=".jpg", w_in="11", h_in="8"))


def test_uid_prefix_allows_a_suffix():
    assert cs.UID.match("BENZ-004355_1.00").group(1) == "BENZ"
    assert cs.UID.match("UHN-000015").group(1) == "UHN"
    assert cs.UID.match("L-011") is None and cs.UID.match("70 Canuck") is None


def test_unique_uid_is_folder_safe_and_unique():
    used = set()
    assert cs._unique_uid("70 Canuck (retrofit)", used) == "70_Canuck_retrofit"
    assert cs._unique_uid("70 Canuck (retrofit)", used) == "70_Canuck_retrofit~2"


def test_round_robin_spreads_over_sources(tmp_path):
    import random

    rows = [{"path": rf"D:\BaseLINE CAD Services\big\f\{i}.pdf", "size_class": "D (24x36)"} for i in range(20)]
    rows += [{"path": rf"D:\BaseLINE CAD Services\small\f\{i}.pdf", "size_class": "D (24x36)"} for i in range(3)]
    picked = cs.round_robin(rows, 6, random.Random(1))
    assert sum("small" in r["path"] for r in picked) == 3


def test_make_scan_is_image_only(tmp_path):
    import fitz

    src = tmp_path / "v.pdf"
    doc = fitz.open()
    page = doc.new_page(width=17 * 72, height=11 * 72)
    page.insert_text((72, 72), "DRAWING NO. A-101 GENERAL NOTES " * 3)
    page.draw_rect(fitz.Rect(36, 36, 17 * 72 - 36, 11 * 72 - 36))
    doc.save(src)
    doc.close()
    dst = tmp_path / "v_scan.pdf"
    w, h = cs.make_scan(str(src), str(dst), dpi=100)
    assert (w, h) == (1700, 1100)
    out = fitz.open(dst)
    assert out[0].get_text("words") == [] and len(out[0].get_images()) == 1
    assert round(out[0].rect.width) == 17 * 72
    info = cs.survey_file(str(dst))
    assert info["kind"] == "scan_pdf"


def test_report_sums_every_call_including_escalate(tmp_path):
    run = tmp_path / "20261127-000000_extract_abc123"
    sheet = run / "UHN-1_extract"
    (sheet / "escalate").mkdir(parents=True)

    def step(pt, cached, ct, rs, cad, images=1):
        return json.dumps({"event": "step", "usage": {"prompt_tokens": pt, "cached_tokens": cached,
                                                     "completion_tokens": ct, "reasoning_tokens": rs, "cad": cad,
                                                     "seconds": 2.0, "retries": 0}, "images": ["x"] * images})

    (sheet / "audit.jsonl").write_text("\n".join([step(1000, 0, 100, 40, 0.001), step(2000, 1000, 200, 0, 0.002),
                                                  json.dumps({"event": "end", "status": "submitted"})]))
    (sheet / "escalate" / "audit.jsonl").write_text(step(3000, 0, 300, 0, 0.01, images=2))
    u = cs.sheet_usage(str(sheet))
    assert u["calls"] == 3 and u["input_tokens"] == 6000 and u["cached_tokens"] == 1000
    assert u["uncached_input_tokens"] == 5000 and u["output_tokens"] == 600 and u["reasoning_tokens"] == 40
    assert u["total_tokens"] == 6600 and u["images"] == 4 and u["status"] == "submitted"
    assert abs(u["cad"] - 0.013) < 1e-9

    df = cs.collect([str(run)], {"UHN-1": {"group": "vector_text", "size_class": "D (24x36)", "org": "uhn"}})
    t = cs.stats_table(df, ["group"], di_cad_per_page=0.042)
    row = t.iloc[0]
    assert row["sheets"] == 1 and row["CA$ total"] == 0.013 and row["DocIntel CA$ (flat)"] == 0.042
    assert row["max sheet"] == "UHN-1"


def test_buildings_pass_pages_counted_or_inferred():
    import pandas as pd

    new = pd.Series({"classification_docintel": "sent", "classification_text_source": "vision+docintel"})
    assert cs.docintel_pages(new) == (1, "counted")
    assert cs.docintel_pages(pd.Series({"classification_docintel": "cache"})) == (0, "counted")
    old = pd.Series({"classification_text_source": "vision+docintel"})              # a run from before the fix
    assert cs.docintel_pages(old) == (1, "inferred")
    assert cs.docintel_pages(pd.Series({"classification_text_source": float("nan")})) == (0, "inferred")
    assert cs.docintel_pages(None) == (0, "")


def test_report_reprices_every_call_at_what_azure_bills(tmp_path):
    """The CA$ an audit logged was the ledger's of the day; the report prices each call again from its tokens at
    Azure's billed rules (config.rates_for with the call's API: on /responses uncached input is a cache write)."""
    import config

    sheet = tmp_path / "S-1_extract"
    (sheet / "escalate").mkdir(parents=True)

    def step(api, pt, cached, ct):
        return json.dumps({"event": "step", "usage": {"prompt_tokens": pt, "cached_tokens": cached,
                                                     "completion_tokens": ct, "reasoning_tokens": 0, "cad": 0.5,
                                                     "seconds": 1.0, "retries": 0, "api": api}})

    (sheet / "audit.jsonl").write_text(step("responses", 1_000_000, 400_000, 100_000))
    (sheet / "escalate" / "audit.jsonl").write_text(step("chat", 1_000_000, 0, 0))
    u = cs.sheet_usage(str(sheet), model="gpt-5.6-luna+responses>gpt-5.6-terra")
    luna = (600_000 * 0.3509 + 400_000 * 0.0281 + 100_000 * 1.6845) / 1e6
    terra = 1_000_000 * 2.8075 / 1e6                    # the escalate pass: the second model, on chat
    assert u["cad"] == pytest.approx(luna + terra)
    assert u["cad_logged"] == pytest.approx(1.0)
    assert cs.sheet_usage(str(sheet))["cad"] == pytest.approx(1.0)  # no model named: the logged CA$
    # Document Intelligence: S0 Custom Pages on Azure's CAD list, what the bill charged (642 pages = CA$27.04)
    assert config.DOCINTEL_CUSTOM_CAD_PER_PAGE == pytest.approx(0.0421125)


def test_a_pass_page_is_priced_at_the_model_that_read_it():
    """Read pages since 2026-11-28 (raw column classification_docintel_model); older runs sent the custom model."""
    import config
    import pandas as pd

    read = pd.Series({"classification_docintel": "sent", "classification_docintel_model": "read"})
    custom = pd.Series({"classification_docintel": "sent", "classification_docintel_model": "custom"})
    old = pd.Series({"classification_text_source": "vision+docintel"})
    assert cs.pass_page_cad(read) == pytest.approx(config.DOCINTEL_READ_CAD_PER_PAGE)
    assert cs.pass_page_cad(custom) == pytest.approx(config.DOCINTEL_CUSTOM_CAD_PER_PAGE)
    assert cs.pass_page_cad(old) == pytest.approx(config.DOCINTEL_CUSTOM_CAD_PER_PAGE)
