"""A wave's documents for baseline-cad-api, queued as edde-api's mongodb_utils queues them (ported), and its
<Folder>_box.xlsx (GET /batches/{id}/download/box). No Azure (the fake reader), no HTTP (the drain is stubbed)."""
import configparser
import glob
import json
import os
from types import SimpleNamespace

import openpyxl
import pytest

from extract import box_workbook, cloud_docs, ocr_lines
from test_vision_server_entry import FOLDER, add, job, run  # noqa: F401  (job is a fixture)


def _cloud_on(environ, tmp_path, token="Bearer test-token"):
    ini = environ["EDDE_CONFIG_INI"]
    cp = configparser.ConfigParser()
    cp.read(ini)
    cp["CLOUD_SYNC_SETTINGS"] = {"enable_cloud_sync": "1", "node_id": "test-node",
                                 "cloud_sync_api_url": "http://127.0.0.1:9", "authorization_header": token,
                                 "sync_queue_dir": str(tmp_path / "queue")}
    with open(ini, "w") as fh:
        cp.write(fh)
    return tmp_path / "queue" / "sync_queue"


@pytest.fixture
def drains(monkeypatch):
    done = []
    monkeypatch.setattr(cloud_docs, "run_sync", lambda cfg: done.append(cfg) or SimpleNamespace(
        total_synced=0, had_errors=False, per_collection=[]))
    return done


def _docs(queue, collection):
    return [json.load(open(p, encoding="utf-8")) for p in sorted(glob.glob(str(queue / collection / "*.json")))]


def _box(work, name=None):
    wb = openpyxl.load_workbook(work / (name or f"{FOLDER}_box.xlsx"), read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    wb.close()
    return list(rows[0]), [dict(zip(rows[0], r)) for r in rows[1:]]


def test_a_wave_queues_edde_apis_documents_for_each_drawing_and_the_folder(job, tmp_path, capsys, drains):
    work, sink, environ = job
    queue = _cloud_on(environ, tmp_path)
    for name in ("A.pdf", "sub/B.tif", "C_FAIL.pdf"):
        add(work, name)
    code, lines = run(environ, [], capsys)
    assert code == 0

    ocr = {os.path.basename(d["image_path"]): d for d in _docs(queue, "ocr_data")}
    assert set(ocr) == {"A.pdf", "B.tif"}
    a = ocr["A.pdf"]
    assert a["processing_stage"] == "ocr_extraction" and a["_id"] == a["document_id"]
    assert a["metadata"]["text_source"] == "pdf_text_layer" and a["metadata"]["run_id"].startswith("server-")
    assert "DRAWING NO. A-101" in [r["Word_Content"] for r in a["ocr_data"]]
    assert a["total_records"] == len(a["ocr_data"]) and a["data_schema"]["columns"] == ocr_lines.COLUMNS
    assert ocr["B.tif"]["metadata"]["text_source"] == "none" and ocr["B.tif"]["ocr_data"] == []

    finals = sorted(_docs(queue, "final_output"), key=lambda d: d["processing_timestamp"])
    assert [d["processing_stage"] for d in finals] == ["directory_processing", "data_cleaning"]
    assert all(d["directory_path"] == str(work) for d in finals)
    cleaned_rows = finals[1]["final_data"]
    assert sorted(r["Unique ID"] for r in cleaned_rows) == ["A", "B"]
    # what baseline-cad-api's lookup links a row to its OCR document by (the file name at the end of image_path).
    # EDDE's cleaning writes the Unique ID + ".pdf" there, so a TIFF's row does not link to its OCR document, in
    # edde-api as here (learning/51)
    assert {r["HC Loc or Orig File Name"] for r in cleaned_rows} == {"A.pdf", "B.pdf"}
    assert sorted(r["Unique ID"] for r in finals[0]["final_data"]) == ["A", "B"]

    errors = _docs(queue, "processing_errors")
    assert [(e["error_type"], os.path.basename(e["context"])) for e in errors] == [("vision_read", "C_FAIL.pdf")]
    assert len(_docs(queue, "config_snapshots")) == 1 and len(_docs(queue, "processing_logs")) == 1
    assert {s["stage"] for s in _docs(queue, "pipeline_states")} == {"vision_read", "post_ocr"}
    assert len(drains) == 1, "drained once at the end, as edde-api's MongoDBManager.close()"
    assert any(line.startswith("cloud sync:") for line in lines)


def test_the_next_wave_sends_only_its_new_drawings_and_every_cleaned_row(job, tmp_path, capsys, drains):
    work, sink, environ = job
    queue = _cloud_on(environ, tmp_path)
    add(work, "A.pdf")
    run(environ, [], capsys)
    add(work, "B.pdf")
    run(environ, [], capsys)
    assert sorted(os.path.basename(d["image_path"]) for d in _docs(queue, "ocr_data")) == ["A.pdf", "B.pdf"]
    finals = sorted(_docs(queue, "final_output"), key=lambda d: d["processing_timestamp"])
    raw = [d for d in finals if d["processing_stage"] == "directory_processing"]
    clean = [d for d in finals if d["processing_stage"] == "data_cleaning"]
    assert [[r["Unique ID"] for r in d["final_data"]] for d in raw] == [["A"], ["B"]]
    assert sorted(r["Unique ID"] for r in clean[-1]["final_data"]) == ["A", "B"]


def test_cloud_sync_off_queues_nothing(job, tmp_path, capsys, drains):
    work, sink, environ = job
    add(work, "A.pdf")
    code, lines = run(environ, [], capsys)
    assert code == 0 and drains == []
    assert not (tmp_path / "queue").exists()
    assert any("Cloud sync is disabled" in line for line in lines)


def test_cloud_sync_without_a_token_warns_and_the_wave_still_ends(job, tmp_path, capsys, drains, monkeypatch):
    work, sink, environ = job
    monkeypatch.delenv("CLOUD_SYNC_API_TOKEN", raising=False)
    monkeypatch.setattr(cloud_docs, "load_dotenv", lambda *a, **k: None, raising=False)
    import cloud_sync.config as csc
    monkeypatch.setattr(csc, "load_dotenv", lambda *a, **k: None)
    _cloud_on(environ, tmp_path, token="")
    add(work, "A.pdf")
    code, lines = run(environ, [], capsys)
    assert code == 0 and drains == []
    assert any(line.startswith("Warning: cloud sync is not configured") for line in lines)


def test_the_box_workbook_has_every_read_drawings_lines(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    run(environ, [], capsys)
    header, rows = _box(work)
    assert header == ocr_lines.COLUMNS
    assert {r["Image_Name"] for r in rows} == {"A.pdf"} and "DRAWING NO. A-101" in [r["Word_Content"] for r in rows]
    add(work, "sub/B.pdf")
    run(environ, [], capsys)
    _, rows = _box(work)
    assert {r["Image_Name"] for r in rows} == {"A.pdf", "B.pdf"}, "earlier drawings' lines stay"


def test_a_scan_gets_its_lines_once_document_intelligence_has_read_it(job, capsys, tmp_path):
    from extract import classification as cls_mod

    work, sink, environ = job
    add(work, "S.tif")
    run(environ, [], capsys)
    assert [r for r in _box(work)[1] if r["Image_Name"] == "S.tif"] == []
    # a later run's pass read it: its text is in the work folder's cache
    cls_mod.configure_docintel(os.path.join(str(work), ".edde_vision", "docintel_cache"), live=False)
    os.makedirs(os.path.join(str(work), ".edde_vision", "docintel_cache"), exist_ok=True)
    with open(cls_mod._docintel_content_file(str(work / "S.tif")), "w", encoding="utf-8") as fh:
        fh.write("M-101\n")
    add(work, "T.pdf")
    run(environ, [], capsys)
    assert [r["Word_Content"] for r in _box(work)[1] if r["Image_Name"] == "S.tif"] == ["M-101"]


def test_a_box_table_over_excels_rows_goes_on_in_a_second_file(tmp_path, monkeypatch):
    monkeypatch.setattr(box_workbook, "MAX_ROWS", 3)
    work = tmp_path / "Job"
    work.mkdir()

    def lines(name, n):
        return [dict(zip(ocr_lines.COLUMNS, (name, f"/x/{name}", "/x", "N/A", i, f"t{i}", 1.0))) for i in range(n)]

    paths = box_workbook.write(str(work), [lines("A.pdf", 2), lines("B.pdf", 2)], str(tmp_path))
    assert [os.path.basename(p) for p in paths] == ["Job_box.xlsx", "Job_part2_box.xlsx"]
    assert [r["Image_Name"] for r in _box(work, "Job_box.xlsx")[1]] == ["A.pdf", "A.pdf"]
    assert [r["Image_Name"] for r in _box(work, "Job_part2_box.xlsx")[1]] == ["B.pdf", "B.pdf"]
    box_workbook.write(str(work), [lines("A.pdf", 1)], str(tmp_path))
    assert not (work / "Job_part2_box.xlsx").exists(), "a part the table no longer needs is removed"
