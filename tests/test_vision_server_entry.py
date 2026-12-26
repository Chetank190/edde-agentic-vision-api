"""edde_server_entry: edde-vision speaking the EDDE server's subprocess contract (learning/20).

No Azure: the reader is tests/fixtures/vision_entry_fake.py. The contract is checked with the EDDE
server's own code (progress.parse_line, rows.source_file_for, and the Worker itself; edde_server/, copied
from edde-api unchanged but its default script), so a change on either side that breaks the other fails here.
"""
import configparser
import importlib.util
import json
import os

import fitz
import openpyxl
import pytest
from PIL import Image

from conftest import make_sheet
from extract.schema import CLEANED_COLUMNS

import edde_server_entry as entry
from edde_server.progress import parse_line
from edde_server.rows import source_file_for

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fixtures", "vision_entry_fake.py")
_spec = importlib.util.spec_from_file_location("vision_entry_fake", FAKE)
fake = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake)

BATCH, FOLDER = "b1", "Holy Angels"


def make_tif(path):
    Image.new("L", (1100, 850), 255).save(path)
    return path


def make_two_pages(path):
    make_sheet(path)
    doc = fitz.open(path)
    doc.new_page(width=612, height=792).insert_text((72, 72), "PAGE TWO", fontsize=10)
    doc.saveIncr()
    doc.close()
    return path


def add(work, rel):
    path = os.path.join(work, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if rel.lower().endswith((".tif", ".tiff")):
        return make_tif(path)
    if "TWO" in rel:
        return make_two_pages(path)
    return make_sheet(path)


@pytest.fixture
def job(tmp_path):
    """A wave as the server lays it out: edde_jobs/<batch>/work/<Folder>/, a run config, rows.jsonl."""
    work = tmp_path / "edde_jobs" / BATCH / "work" / FOLDER
    work.mkdir(parents=True)
    ini = tmp_path / "edde_jobs" / BATCH / "runs" / "1" / "config.ini"
    ini.parent.mkdir(parents=True)
    cp = configparser.ConfigParser()
    cp["TRANSFORMER_EXTRACTION_SETTINGS"] = {"org_db": ""}
    cp["DOCUMENT_TYPE_SETTINGS"] = {"manual_multipage_first_page_only": "1"}
    with open(ini, "w") as fh:
        cp.write(fh)
    sink = tmp_path / "edde_jobs" / BATCH / "rows.jsonl"
    environ = {"EDDE_INPUT_DIR": str(work), "EDDE_CONFIG_INI": str(ini), "EDDE_ROW_SINK": str(sink),
               "EDDE_VISION_CLASSIFY": "0", "EDDE_VISION_DOCINTEL": "0"}
    return work, sink, environ


def run(environ, calls, capsys):
    code = entry.main(environ, reader_factory=lambda *a: fake.fake_reader(calls))
    return code, capsys.readouterr().out.splitlines()


def sink_rows(sink):
    if not sink.exists():
        return []
    return [json.loads(line) for line in sink.read_text(encoding="utf-8").splitlines() if line.strip()]


def batch_of(names):
    return {"batch_id": BATCH, "folder_name": FOLDER, "files": {n: {} for n in names}}


def cleaned(work):
    wb = openpyxl.load_workbook(work / f"{FOLDER}_combined_dataclean.xlsx", read_only=True)
    rows = list(wb.worksheets[0].iter_rows(values_only=True))
    wb.close()
    return list(rows[0]), [dict(zip(rows[0], r)) for r in rows[1:]]


def test_wave_prints_edde_progress_and_sinks_one_row_per_drawing(job, capsys):
    work, sink, environ = job
    names = ["A.pdf", "sub/B.tif", "Plán 01.pdf"]
    for n in names:
        add(work, n)
    calls = []
    code, lines = run(environ, calls, capsys)
    assert code == 0
    kinds = [parse_line(line) for line in lines]
    assert sorted(v for k, v in kinds if k == "processing") == sorted(os.path.basename(n) for n in names)
    assert sum(k == "completed" for k, _ in kinds) == 3
    assert any(k == "model" for k, _ in kinds)
    rows = sink_rows(sink)
    assert {source_file_for(r, batch_of(names)) for r in rows} == set(names)


def test_cleaned_workbook_has_edde_columns_and_every_row(job, capsys):
    work, sink, environ = job
    for n in ["A.pdf", "sub/B.tif"]:
        add(work, n)
    run(environ, [], capsys)
    columns, rows = cleaned(work)
    assert columns == CLEANED_COLUMNS
    assert sorted(r["Unique ID"] for r in rows) == ["A", "B"]
    assert {source_file_for(r, batch_of(["A.pdf", "sub/B.tif"])) for r in rows} == {"A.pdf", "sub/B.tif"}
    assert (work / f"{FOLDER}_combined.xlsx").exists()


def test_next_wave_reads_only_new_drawings(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    add(work, "B.pdf")
    calls = []
    run(environ, calls, capsys)
    assert sorted(calls) == ["A.pdf", "B.pdf"]
    code, lines = run(environ, calls, capsys)
    assert code == 0 and sorted(calls) == ["A.pdf", "B.pdf"], "nothing is sent to Azure twice"
    add(work, "C.pdf")
    run(environ, calls, capsys)
    assert calls.count("C.pdf") == 1 and len(calls) == 3
    assert len(sink_rows(sink)) == 3
    assert sorted(r["Unique ID"] for r in cleaned(work)[1]) == ["A", "B", "C"], "every row so far"


def test_failed_read_gets_an_error_line_and_no_row_then_is_tried_again(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    add(work, "B_FAIL.pdf")
    calls = []
    code, lines = run(environ, calls, capsys)
    assert code == 0
    assert any("Error processing image" in line and "fake refusal" in line for line in lines)
    assert [r["Unique ID"] for r in sink_rows(sink)] == ["A"]
    run(environ, calls, capsys)
    assert calls.count("B_FAIL.pdf") == 2, "a drawing without a row is read again in the next wave"


def test_azure_refusing_the_key_ends_the_run_like_edde(job, capsys):
    work, sink, environ = job
    add(work, "A_AUTH.pdf")
    add(work, "B.pdf")
    calls = []
    code, lines = run(environ, calls, capsys)
    assert code == 1
    assert any(parse_line(line)[0] == "azure_auth" for line in lines)
    assert calls == ["A_AUTH.pdf"], "the run stops at the refused key"
    assert sink_rows(sink) == []


def test_vision_not_configured_ends_the_run_like_an_azure_refusal(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")

    def factory(*a):
        raise entry.VisionNotConfigured("fill edde-vision/.env")

    code = entry.main(environ, reader_factory=factory)
    lines = capsys.readouterr().out.splitlines()
    assert code == 1 and any(parse_line(line)[0] == "azure_auth" for line in lines)


def test_read_drawing_whose_row_was_lost_gets_it_back_without_a_new_read(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    add(work, "B.pdf")
    calls = []
    run(environ, calls, capsys)
    sink.write_text("", encoding="utf-8")  # the run was cut after reading, before the rows reached the sink
    code, _ = run(environ, calls, capsys)
    assert code == 0 and len(calls) == 2
    assert sorted(r["Unique ID"] for r in sink_rows(sink)) == ["A", "B"]


def test_multi_page_pdf_is_a_manual_read_on_its_first_page(job, capsys):
    work, sink, environ = job
    add(work, "SPEC_TWO.pdf")
    run(environ, [], capsys)
    row = cleaned(work)[1][0]
    assert row["Document Type"] == "Manual"
    assert sink_rows(sink)[0]["Document Type"] == "Manual"


def test_state_folder_and_workbooks_are_not_drawings(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    run(environ, [], capsys)
    Image.new("RGB", (10, 10)).save(work / entry.STATE_DIR / "tile.jpg")
    assert entry.drawings(str(work)) == ["A.pdf"]


def test_missing_contract_variables_are_refused(capsys):
    assert entry.main({}, reader_factory=lambda *a: fake.fake_reader()) == 2
    assert "EDDE_INPUT_DIR" in capsys.readouterr().out


def test_edde_server_worker_runs_the_vision_entry_end_to_end(tmp_path):
    """The EDDE server's own Worker (edde_server/, as copied) with the vision entry as its script (no Azure)."""
    from edde_server import cleaned as cleaned_mod
    from edde_server.settings import load_settings
    from edde_server.store import BatchStore, utc_now
    from edde_server.worker import Worker

    root = tmp_path / "app"
    root.mkdir()
    (root / "config.ini").write_text("[DEFAULT]\ncheck_subdirectory = 0\n", encoding="utf-8")
    settings = load_settings(root, environ={"EDDE_SERVER_SCRIPT": FAKE})
    store = BatchStore(settings.jobs_root)
    names = ["A.pdf", "sub/B.tif", "Plán 01.pdf"]
    bid = store.create(FOLDER, names, "", "", sealed=True)["batch_id"]
    for i, rel in enumerate(names):
        add(str(store.incoming_dir(bid)), rel)

        def fn(b, rel=rel, i=i):
            b["files"][rel] = {"state": "received", "attempts": 0, "received_at": utc_now(),
                               "received_ts": 1000.0 + i, "source": "upload", "error": None}

        store.update(bid, fn)
    worker = Worker(settings, store)
    assert worker.pick_next_batch() == bid
    wave = worker.run_wave(bid)
    stdout = (store.runs_dir(bid) / "1" / "stdout.txt").read_text(encoding="utf-8")
    batch = store.get(bid)
    assert wave["exit_code"] == 0, stdout
    assert {f["state"] for f in batch["files"].values()} == {"done"}, stdout
    assert batch["status"] == "completed" and batch["rows_count"] == 3
    assert wave["models_line"]
    snap = cleaned_mod.read(store, bid)
    assert snap["columns"] == CLEANED_COLUMNS
    assert sorted(r["source_file"] for r in snap["rows"]) == sorted(names)


def test_terra_is_the_second_model_unless_switched_off():
    """The user (2026-12-02): "use terra where necessary". The server's waves escalate to gpt-5.6-terra when a
    first pass leaves Document # / title blank or a revision row without its mark (cascade.should_escalate);
    EDDE_VISION_ESCALATE_DEPLOYMENT names another model, or off / none / 0 switches it off (learning/30)."""
    assert entry.escalate_deployment({}) == "gpt-5.6-terra"
    assert entry.escalate_deployment({"EDDE_VISION_ESCALATE_DEPLOYMENT": "gpt-5.6-luna"}) == "gpt-5.6-luna"
    for off in ("off", "none", "0", "OFF"):
        assert entry.escalate_deployment({"EDDE_VISION_ESCALATE_DEPLOYMENT": off}) == ""


def test_a_drawings_own_dwgs_are_listed_with_it(job, capsys):
    # SO-20260396 QC (2026-12-03): Cortnee listed each PDF's DWG in Available Files and HC Loc or Orig File Name,
    # the same name or a range name that covers it (GEN-07280-07282.dwg). Added when the workbooks are written.
    work, sink, environ = job
    for n in ["GEN-07245.pdf", "GEN-07281.pdf", "GEN-07290.pdf"]:
        add(work, n)
    for n in ["GEN-07245.dwg", "GEN-07280-07282.dwg", "GEN-07999.dwg"]:
        (work / n).write_bytes(b"AC1027")
    code, _ = run(environ, [], capsys)
    assert code == 0
    _, rows = cleaned(work)
    by = {r["Unique ID"]: r for r in rows}
    assert by["GEN-07245"]["Available Files"] == "GEN-07245.pdf;GEN-07245.dwg"
    assert by["GEN-07245"]["HC Loc or Orig File Name"] == "GEN-07245.pdf;GEN-07245.dwg"
    assert by["GEN-07281"]["Available Files"] == "GEN-07281.pdf;GEN-07280-07282.dwg"
    assert by["GEN-07290"]["Available Files"] == "GEN-07290.pdf"
    # the rows the server reads stay as they were (the wizard matches on Image Path)
    assert all(".dwg" not in json.dumps(r) for r in sink_rows(sink))


def test_rows_cleaned_by_older_rules_are_built_again_without_a_new_read(job, capsys):
    work, sink, environ = job
    add(work, "A.pdf")
    calls = []
    run(environ, calls, capsys)
    stored = list((work / ".edde_vision" / "rows").rglob("*.json"))
    assert stored and all(json.loads(p.read_text(encoding="utf-8"))["version"] == entry.ROWS_VERSION for p in stored)
    for p in stored:  # rows from before a cleaning change: no version, a stale cleaned value
        e = json.loads(p.read_text(encoding="utf-8"))
        e.pop("version")
        e["clean"]["Markups"] = None
        p.write_text(json.dumps(e), encoding="utf-8")
    run(environ, calls, capsys)
    assert calls == ["A.pdf"], "no new read"
    assert cleaned(work)[1][0]["Markups"] == "No"


# ---------- 2D -> 3D at the end of a wave, when config.ini [MODEL3D] enabled = 1 (2026-12-21) ----------

def _switch_3d_on(environ):
    cp = configparser.ConfigParser()
    cp.read(environ["EDDE_CONFIG_INI"])
    cp["MODEL3D"] = {"enabled": "1", "preview": "0"}
    with open(environ["EDDE_CONFIG_INI"], "w") as fh:
        cp.write(fh)


def test_wave_builds_3d_models_after_its_rows_when_config_ini_says_so(job, capsys):
    from test_vision_model3d_detail import make_detail_sheet
    work, sink, environ = job
    make_detail_sheet(str(work / "detail.pdf"))
    add(work, "A.pdf")
    _switch_3d_on(environ)
    code, lines = run(environ, [], capsys)
    assert code == 0 and len(sink_rows(sink)) == 2  # the rows as without 3D
    out = work / ".edde_vision" / "3d"
    assert (out / "detail_view1_1-50" / "3d" / "viewer.html").exists()
    assert "detail_view1_1-50" in (out / "3d_summary.csv").read_text(encoding="utf-8")
    # 3D lines are not progress the server reads as drawings, and come after the workbooks
    kinds = [parse_line(line)[0] for line in lines if "3D" in line]
    assert kinds and set(kinds) == {"other"}
    assert max(i for i, line in enumerate(lines) if "Processing:" in line) < min(i for i, line in enumerate(lines) if line.startswith("3D:"))
    # its folder is state, not drawings: the next wave reads nothing and builds nothing again
    code, lines = run(environ, [], capsys)
    assert any("0 model(s) built in this run" in line for line in lines)
    assert entry.drawings(str(work)) == ["A.pdf", "detail.pdf"]


def test_wave_builds_no_3d_models_unless_switched_on(job, capsys):
    from test_vision_model3d_detail import make_detail_sheet
    work, sink, environ = job
    make_detail_sheet(str(work / "detail.pdf"))
    code, lines = run(environ, [], capsys)
    assert code == 0 and not (work / ".edde_vision" / "3d").exists()
    assert not any(line.startswith("3D:") for line in lines)



def test_wave_3d_keeps_same_named_drawings_apart_and_reads_every_page(job, capsys):
    from test_vision_model3d_detail import make_detail_sheet
    work, sink, environ = job
    for sub in ("Arch", "Arch-old"):
        (work / sub).mkdir()
        make_detail_sheet(str(work / sub / "detail.pdf"))
    add(work, "TWO pages.pdf")
    _switch_3d_on(environ)
    code, lines = run(environ, [], capsys)
    assert code == 0
    out = work / ".edde_vision" / "3d"
    assert (out / "Arch" / "detail_view1_1-50" / "3d" / "viewer.html").exists()
    assert (out / "Arch-old" / "detail_view1_1-50" / "3d" / "viewer.html").exists()
    summary = (out / "3d_summary.csv").read_text(encoding="utf-8")
    assert "Arch/detail_view1_1-50" in summary and "Arch-old/detail_view1_1-50" in summary
    assert "TWO pages.pdf,1," in summary and "TWO pages.pdf,2," in summary
