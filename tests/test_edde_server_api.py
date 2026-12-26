# Ported from edde-api tests/test_edde_server_api.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.app: HTTP contract (learning/17 Task 8). No EDDE runs here (start_background=False)."""
from __future__ import annotations

import asyncio
import dataclasses
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from edde_server.app import create_app
from edde_server.settings import load_settings

CONFIRMED = {"status": "confirmed", "org_db": "sncdsb", "claim": "sncdsb", "detected": {}}


def stub_checker(result=CONFIRMED):
    calls = []

    def check(folder, files, claim):
        calls.append((folder, list(files), claim))
        return dict(result)

    check.calls = calls
    return check


@pytest.fixture
def settings(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    (root / "config.ini").write_text("[DEFAULT]\nx = 1\n", encoding="utf-8")
    # No disk-space floor: these tests must not depend on the free space of the host.
    return dataclasses.replace(load_settings(root, environ={}), min_free_mb=0)


def make_client(settings, checker=None):
    app = create_app(settings, start_background=False, org_checker=checker or stub_checker())
    return TestClient(app), app


def create(client, files=("A.pdf", "sub/B.tif"), claim="sncdsb", **extra):
    body = {"folder_name": "Holy Angels", "files": list(files), "org_db_claim": claim, "client_ref": "p1", **extra}
    res = client.post("/batches", json=body)
    assert res.status_code == 201, res.text
    return res.json()


def put(client, bid, path, data=b"%PDF-1.7 fake"):
    return client.put(f"/batches/{bid}/files", params={"path": path}, content=data)


def test_create_upload_seal_and_counts(settings):
    client, app = make_client(settings)
    with client:
        created = create(client)
        bid = created["batch_id"]
        assert created["org_check"]["status"] == "confirmed"
        assert created["needs_org_confirmation"] is False
        assert put(client, bid, "A.pdf").status_code == 201
        res = put(client, bid, "sub\\B.tif")
        assert res.status_code == 201 and res.json()["path"] == "sub/B.tif"
        assert client.post(f"/batches/{bid}/seal").status_code == 200
        body = client.get(f"/batches/{bid}").json()
        assert body["status"] == "sealed"
        assert body["counts"]["received"] == 2 and body["counts"]["missing"] == 0
        assert body["org_db"] == "sncdsb"
        store = app.state.store
        assert (store.incoming_dir(bid) / "sub" / "B.tif").read_bytes() == b"%PDF-1.7 fake"
        info = store.get(bid)["files"]["A.pdf"]
        assert info["state"] == "received" and info["source"] == "upload" and info["received_ts"] > 0
        files = client.get(f"/batches/{bid}/files", params={"state": "received"}).json()
        assert files["total"] == 2


def test_upload_rejects_bad_type_and_path(settings):
    client, app = make_client(settings)
    with client:
        bid = create(client)["batch_id"]
        res = put(client, bid, "A.png")
        assert res.status_code == 415 and res.json()["error"]["code"] == "UNSUPPORTED_FILE_TYPE"
        assert put(client, bid, "../x.pdf").status_code == 400
        assert put(client, bid, "C:\\x.pdf").status_code == 400
        assert client.put("/batches/0123456789abcdef0123456789abcdef/files", params={"path": "a.pdf"}, content=b"x").status_code == 404
        assert not any(app.state.store.incoming_dir(bid).rglob("*"))


def test_create_keeps_the_wizard_users_echo_id(settings):
    # learning/24 (echo-data-wizard): the id becomes source_user_id on every MongoDB document.
    echo_id = "6a1b2c3d4e5f60718293a4b5"
    client, app = make_client(settings)
    with client:
        with_user = create(client, user_id=echo_id.upper())["batch_id"]
        bad_user = create(client, user_id="not-an-echo-id")["batch_id"]  # ignored: the batch still goes on
        old_wizard = create(client)["batch_id"]
        store = app.state.store
        assert store.get(with_user)["user_id"] == echo_id
        assert store.get(bad_user)["user_id"] == ""
        assert store.get(old_wizard)["user_id"] == ""


def test_create_rejects_bad_declared_files(settings):
    client, _ = make_client(settings)
    with client:
        res = client.post("/batches", json={"folder_name": "F", "files": ["a.png"], "org_db_claim": ""})
        assert res.status_code == 415
        res = client.post("/batches", json={"folder_name": "../F", "files": []})
        assert res.status_code == 400


def test_oversize_upload_is_413_and_leaves_nothing(settings):
    client, app = make_client(dataclasses.replace(settings, max_file_mb=0))
    with client:
        bid = create(client)["batch_id"]
        res = put(client, bid, "A.pdf", data=b"x" * 10)
        assert res.status_code == 413
        assert not any(app.state.store.incoming_dir(bid).rglob("*"))
        assert app.state.store.get(bid)["files"] == {}


def test_empty_upload_is_400(settings):
    client, _ = make_client(settings)
    with client:
        bid = create(client)["batch_id"]
        assert put(client, bid, "A.pdf", data=b"").status_code == 400


def test_interrupted_upload_leaves_no_part_file(settings):
    app = create_app(settings, start_background=False, org_checker=stub_checker())
    store = app.state.store
    bid = store.create("F", ["A.pdf"], "", "")["batch_id"]
    messages = [
        {"type": "http.request", "body": b"%PDF-partial", "more_body": True},
        {"type": "http.disconnect"},
    ]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "PUT",
        "scheme": "http", "path": f"/batches/{bid}/files", "raw_path": f"/batches/{bid}/files".encode(),
        "query_string": b"path=A.pdf", "root_path": "",
        "headers": [(b"host", b"test"), (b"content-type", b"application/octet-stream")],
        "client": ("127.0.0.1", 5000), "server": ("test", 80),
    }
    asyncio.run(app(scope, receive, send))
    assert not any(store.incoming_dir(bid).rglob("*"))
    assert store.get(bid)["files"] == {}


def test_reupload_of_done_file_is_409_and_failed_file_can_be_replaced(settings):
    client, app = make_client(settings)
    store = app.state.store
    with client:
        bid = create(client)["batch_id"]
        assert put(client, bid, "A.pdf").status_code == 201
        assert put(client, bid, "A.pdf", data=b"%PDF-v2").status_code == 201  # still received: replaced
        assert store.incoming_dir(bid).joinpath("A.pdf").read_bytes() == b"%PDF-v2"
        store.update(bid, lambda b: b["files"]["A.pdf"].update(state="done"))
        res = put(client, bid, "A.pdf")
        assert res.status_code == 409 and res.json()["error"]["code"] == "FILE_ALREADY_TAKEN"
        assert put(client, bid, "sub/B.tif").status_code == 201
        failed = store.failed_dir(bid) / "sub" / "B.tif"
        failed.parent.mkdir(parents=True)
        store.incoming_dir(bid).joinpath("sub", "B.tif").replace(failed)
        store.update(bid, lambda b: b["files"]["sub/B.tif"].update(state="failed", attempts=2))
        assert put(client, bid, "sub/B.tif").status_code == 201
        info = store.get(bid)["files"]["sub/B.tif"]
        assert info["state"] == "received" and info["attempts"] == 0 and not failed.exists()


def test_upload_to_sealed_batch_is_409(settings):
    client, _ = make_client(settings)
    with client:
        bid = create(client, sealed=True)["batch_id"]
        res = put(client, bid, "A.pdf")
        assert res.status_code == 409 and res.json()["error"]["code"] == "BATCH_NOT_OPEN"


def test_auth(settings):
    client, _ = make_client(dataclasses.replace(settings, api_token="secret"))
    with client:
        assert client.get("/").status_code == 200
        assert client.get("/openapi.json").status_code == 200
        res = client.get("/batches")
        assert res.status_code == 401 and res.json()["error"]["code"] == "UNAUTHORIZED"
        assert client.get("/batches", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/batches", headers={"Authorization": "Bearer secret"}).status_code == 200
        assert client.get("/batches", headers={"X-API-Key": "secret"}).status_code == 200


def test_org_mismatch_holds_until_resolved(settings):
    checker = stub_checker({"status": "mismatch", "org_db": None, "claim": "sncdsb", "detected": {}})
    client, app = make_client(settings, checker)
    with client:
        created = create(client, files=["HA-1.pdf"])
        bid = created["batch_id"]
        assert created["needs_org_confirmation"] is True
        assert checker.calls == [("Holy Angels", ["HA-1.pdf"], "sncdsb")]
        res = client.post(f"/batches/{bid}/org", json={"org_db": "uhn"})
        assert res.status_code == 200
        batch = app.state.store.get(bid)
        assert batch["needs_org_confirmation"] is False and batch["org_db"] == "uhn"


def _orientation_job(root, rid, status="completed", name="processed_A.pdf"):
    job = root / rid
    (job / "output").mkdir(parents=True)
    (job / "output" / name).write_bytes(b"%PDF-oriented")
    (job / "job.json").write_text(json.dumps(
        {"request_id": rid, "status": status, "output_file_path": f"/app/job_storage/{rid}/output/{name}"}
    ), encoding="utf-8")


def test_from_orientation(settings, tmp_path):
    orient = tmp_path / "orientation_jobs"
    _orientation_job(orient, "req-done")
    _orientation_job(orient, "req-running", status="running")
    client, app = make_client(dataclasses.replace(settings, orientation_jobs_dir=orient))
    store = app.state.store
    with client:
        assert client.get("/").json()["orientation_share"] is True
        bid = create(client)["batch_id"]
        url = f"/batches/{bid}/files/from-orientation"
        res = client.post(url, json={"path": "A.pdf", "orientation_request_id": "req-done"})
        assert res.status_code == 201
        assert store.incoming_dir(bid).joinpath("A.pdf").read_bytes() == b"%PDF-oriented"
        info = store.get(bid)["files"]["A.pdf"]
        assert info["source"] == "orientation" and info["orientation_request_id"] == "req-done"
        assert client.post(url, json={"path": "sub/B.tif", "orientation_request_id": "req-running"}).status_code == 409
        res = client.post(url, json={"path": "C.tif", "orientation_request_id": "req-done"})  # output is a PDF
        assert res.status_code == 409 and res.json()["error"]["code"] == "EXTENSION_MISMATCH"
        assert client.post(url, json={"path": "sub/B.tif", "orientation_request_id": "nope"}).status_code == 404
        assert client.post(url, json={"path": "sub/B.tif", "orientation_request_id": "../x"}).status_code == 404


def test_from_orientation_share_off(settings):
    client, _ = make_client(settings)
    with client:
        assert client.get("/").json()["orientation_share"] is False
        bid = create(client)["batch_id"]
        res = client.post(f"/batches/{bid}/files/from-orientation", json={"path": "A.pdf", "orientation_request_id": "r"})
        assert res.status_code == 404 and res.json()["error"]["code"] == "ORIENTATION_SHARE_OFF"


def test_rows_paging(settings):
    client, app = make_client(settings)
    store = app.state.store
    with client:
        bid = create(client)["batch_id"]
        lines = [
            {"Resized Image Path": f"edde_jobs/{bid}/work/Holy Angels/A.pdf", "Unique ID": "A"},
            {"Resized Image Path": f"edde_jobs\\{bid}\\work\\Holy Angels\\sub\\B.tif", "Unique ID": "B"},
            {"Resized Image Path": f"edde_jobs/{bid}/work/Holy Angels/A_page_2.pdf", "Unique ID": "A"},
        ]
        store.update(bid, lambda b: b["files"].update({"A.pdf": {"state": "done"}, "sub/B.tif": {"state": "done"}}))
        store.rows_path(bid).write_text("".join(json.dumps(r) + "\n" for r in lines), encoding="utf-8")
        page = client.get(f"/batches/{bid}/rows", params={"after": 0, "limit": 2}).json()
        assert [r["seq"] for r in page["rows"]] == [1, 2]
        assert [r["source_file"] for r in page["rows"]] == ["A.pdf", "sub/B.tif"]
        assert page["rows"][1]["row"]["Unique ID"] == "B"
        assert page["next_after"] == 2 and page["last_seq"] == 3 and page["batch_status"] == "open"
        page = client.get(f"/batches/{bid}/rows", params={"after": page["next_after"]}).json()
        assert [r["source_file"] for r in page["rows"]] == ["A.pdf"] and page["next_after"] == 3
        assert client.get(f"/batches/{bid}/rows", params={"after": 3}).json()["rows"] == []


def test_download(settings):
    client, app = make_client(settings)
    store = app.state.store
    with client:
        bid = create(client)["batch_id"]
        assert client.get(f"/batches/{bid}/download/cleaned").status_code == 404
        assert client.get(f"/batches/{bid}/download/other").status_code == 404
        work = store.work_dir(bid)
        (work / "Holy Angels_combined_dataclean.xlsx").write_bytes(b"cleaned")
        (work / "Holy Angels_combined.xlsx").write_bytes(b"combined")
        (work / "Holy Angels_box.xlsx").write_bytes(b"box-root")
        (work / "sub").mkdir()
        (work / "sub" / "sub_box.xlsx").write_bytes(b"box-sub")
        res = client.get(f"/batches/{bid}/download/cleaned")
        assert res.status_code == 200 and res.content == b"cleaned"
        assert res.headers["X-EDDE-Final"] == "false"
        assert client.get(f"/batches/{bid}/download/combined").content == b"combined"
        store.update(bid, lambda b: b.update(status="completed"))
        res = client.get(f"/batches/{bid}/download/box")
        assert res.headers["X-EDDE-Final"] == "true"
        names = sorted(zipfile.ZipFile(io.BytesIO(res.content)).namelist())
        assert names == ["Holy Angels_box.xlsx", "sub/sub_box.xlsx"]


def test_download_3d_zips_the_models_without_the_drawings(settings):
    client, app = make_client(settings)
    store = app.state.store
    with client:
        bid = create(client)["batch_id"]
        assert client.get(f"/batches/{bid}/download/3d").status_code == 404
        root = store.work_dir(bid) / ".edde_vision" / "3d"
        (root / "A_view1_1-50" / "3d").mkdir(parents=True)
        (root / "A_view1_1-50" / "2d").mkdir(parents=True)
        (root / "A_view1_1-50" / "3d" / "viewer.html").write_bytes(b"<html>")
        (root / "A_view1_1-50" / "2d" / "A.pdf").write_bytes(b"%PDF")  # the client's own drawing: not sent back
        (root / "3d_summary.csv").write_bytes(b"drawing\n")
        res = client.get(f"/batches/{bid}/download/3d")
        assert res.status_code == 200
        names = sorted(zipfile.ZipFile(io.BytesIO(res.content)).namelist())
        assert names == ["3d_summary.csv", "A_view1_1-50/3d/viewer.html"]


def test_process_single_drawing(settings):
    checker = stub_checker()
    client, app = make_client(settings, checker)
    with client:
        res = client.post(
            "/process",
            params={"folder_name": "Project X", "filename": "HA-0059.pdf", "org_db_claim": "sncdsb", "client_ref": "p9"},
            content=b"%PDF-one",
        )
        assert res.status_code == 202, res.text
        batch = app.state.store.get(res.json()["batch_id"])
        assert batch["status"] == "sealed" and batch["files"]["HA-0059.pdf"]["state"] == "received"
        assert batch["client_ref"] == "p9" and checker.calls[0][1] == ["HA-0059.pdf"]
        bad = client.post("/process", params={"folder_name": "P", "filename": "a.png"}, content=b"x")
        assert bad.status_code == 415
        assert len(app.state.store.list()) == 1


def test_list_and_delete(settings):
    client, app = make_client(settings)
    store = app.state.store
    with client:
        bid = create(client)["batch_id"]
        create(client, client_ref="other")
        assert [b["batch_id"] for b in client.get("/batches", params={"client_ref": "p1"}).json()["batches"]] == [bid]
        resized = settings.app_root.resolve() / "resized_images" / "edde_jobs" / bid
        resized.mkdir(parents=True)
        assert client.delete(f"/batches/{bid}").status_code == 200
        assert not store.batch_dir(bid).exists() and not resized.exists()
        assert client.get(f"/batches/{bid}").status_code == 404


def test_api_process_stays_light():
    """Global constraint: the API never imports utils / torch (17 s of imports, learning/16 L3)."""
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; import edde_server.app, edde_server.maintenance; "
        "print(sorted(m for m in ('torch', 'utils', 'azure_analyze', 'field_corrections', 'transformers') "
        "if m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"


def test_root(settings):
    client, _ = make_client(settings)
    with client:
        body = client.get("/").json()
        assert body["status"] == "running" and body["queue_depth"] == 0
        assert body["paused_until"] is None


def test_startup_fails_fast_when_the_edde_script_is_missing(settings):
    app = create_app(dataclasses.replace(settings, script_path=settings.app_root / "missing.py"),
                     start_background=True, org_checker=stub_checker())
    with pytest.raises(RuntimeError, match="EDDE script not found"):
        with TestClient(app):
            pass


def test_get_app_sends_server_logs_to_the_console(monkeypatch):
    # Live run 2026-11-11: "Wave … started/ended" never reached the uvicorn log, because
    # uvicorn configures only its own loggers.
    import logging

    from edde_server import app as app_module

    logger = logging.getLogger("edde_server")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.setenv("EDDE_API_TOKEN", "t" * 32)
    monkeypatch.setattr(app_module, "create_app", lambda settings=None: "app")
    assert app_module.get_app() == "app"
    assert app_module.get_app() == "app"
    assert logger.getEffectiveLevel() == logging.INFO
    assert len(logger.handlers) == 1


def test_root_reports_model_folders_the_runs_need(tmp_path, caplog):
    # learning/16 L10: a missing DiT folder only shows in EDDE's log file, as a silent
    # fall-back to contour analysis. The server checks at startup and says so on GET /.
    import logging

    root = tmp_path / "app"
    root.mkdir()
    (root / "config.ini").write_text(
        "[DIT_DOCUMENT_TYPE]\nuse_dit_for_document_type = 1\ndit_model_path = lib/model_dit_doctype\n"
        "[SUMMARIZATION_SETTINGS]\nsummary_backend = transformer\nsummary_model_path = lib/model_summary_large\n",
        encoding="utf-8",
    )
    (root / "lib" / "model_summary_large").mkdir(parents=True)
    with caplog.at_level(logging.WARNING, logger="edde_server"):
        client, _ = make_client(load_settings(root, environ={}))
    with client:
        models = client.get("/").json()["models"]
    assert models["ok"] is False
    assert models["folders"]["dit_model_path"] == {"path": "lib/model_dit_doctype", "found": False}
    assert models["folders"]["summary_model_path"]["found"] is True
    assert any("dit_model_path" in r.getMessage() for r in caplog.records)


def _incoming_files(app, bid):
    return [p.name for p in app.state.store.incoming_dir(bid).rglob("*") if p.is_file()]


def test_upload_is_refused_when_the_disk_is_nearly_full(settings, monkeypatch):
    import edde_server.app as app_module

    client, app = make_client(dataclasses.replace(settings, min_free_mb=2048))
    with client:
        bid = create(client)["batch_id"]
        monkeypatch.setattr(app_module, "_free_bytes", lambda path: 100 * 1024 * 1024)  # 100 MB < 2048 MB floor
        res = put(client, bid, "A.pdf")
        assert res.status_code == 507
        assert res.json()["error"]["code"] == "INSUFFICIENT_STORAGE"
        assert _incoming_files(app, bid) == [] and app.state.store.get(bid)["files"] == {}
        before = len(app.state.store.list())
        res = client.post("/process", params={"folder_name": "P", "filename": "a.pdf"}, content=b"%PDF")
        assert res.status_code == 507 and len(app.state.store.list()) == before


def test_disk_full_mid_upload_is_507_and_leaves_no_part_file(settings, monkeypatch):
    import errno

    import edde_server.app as app_module

    client, app = make_client(settings)
    with client:
        bid = create(client)["batch_id"]

        def full(src, dst):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(app_module.os, "replace", full)
        res = put(client, bid, "A.pdf")
        monkeypatch.undo()
        assert res.status_code == 507 and res.json()["error"]["code"] == "INSUFFICIENT_STORAGE"
        assert _incoming_files(app, bid) == []


def test_disk_full_anywhere_keeps_the_error_shape(settings, monkeypatch):
    import errno

    from edde_server.store import BatchStore

    client, _ = make_client(settings)
    with client:
        def full(self, batch_id, batch):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(BatchStore, "_write", full)
        res = client.post("/batches", json={"folder_name": "F", "files": ["a.pdf"]})
        assert res.status_code == 507 and res.json()["error"]["code"] == "INSUFFICIENT_STORAGE"


def test_unexpected_error_keeps_the_error_shape(settings, monkeypatch):
    app = create_app(settings, start_background=False, org_checker=stub_checker())
    client = TestClient(app, raise_server_exceptions=False)
    with client:
        monkeypatch.setattr(app.state.store, "get", lambda batch_id: 1 / 0)
        res = client.get("/batches/0123456789abcdef0123456789abcdef")
        assert res.status_code == 500
        assert res.json()["error"]["code"] == "INTERNAL_ERROR"


def _disk_case(monkeypatch, sensitive):
    import edde_server.app as app_module

    monkeypatch.setattr(app_module, "_case_sensitive", lambda settings: sensitive)


def test_declared_paths_that_differ_only_in_case_are_refused(settings, monkeypatch):
    # On a Windows (or macOS) disk A.pdf and a.pdf are one file; Sub/ and SUB/ one folder.
    _disk_case(monkeypatch, False)
    client, app = make_client(settings)
    with client:
        assert client.get("/").json()["case_sensitive_paths"] is False
        before = len(app.state.store.list())
        for files in (["A.pdf", "a.pdf"], ["Sub/A.pdf", "SUB/B.pdf"]):
            res = client.post("/batches", json={"folder_name": "F", "files": files})
            assert res.status_code == 409, res.text
            err = res.json()["error"]
            assert err["code"] == "PATH_CASE_CONFLICT"
            assert err["details"]["conflicts"][0]["path"] == files[1]
        assert len(app.state.store.list()) == before


def test_upload_that_differs_only_in_case_from_a_known_path_is_refused(settings, monkeypatch):
    _disk_case(monkeypatch, False)
    client, app = make_client(settings)
    with client:
        bid = create(client, files=["A.pdf"])["batch_id"]
        assert put(client, bid, "A.pdf", b"%PDF first").status_code == 201
        for path in ("a.pdf", "Sub/X.pdf", "sub/Y.pdf"):
            res = put(client, bid, path, b"%PDF second")
            if path == "Sub/X.pdf":
                assert res.status_code == 201
                continue
            assert res.status_code == 409 and res.json()["error"]["code"] == "PATH_CASE_CONFLICT"
        store = app.state.store
        assert (store.incoming_dir(bid) / "A.pdf").read_bytes() == b"%PDF first"
        assert sorted(store.get(bid)["files"]) == ["A.pdf", "Sub/X.pdf"]


def test_case_variants_are_separate_files_on_a_case_sensitive_disk(settings, monkeypatch):
    # ext4 (the droplet) keeps A.pdf and a.pdf apart, and EDDE compares names exactly
    # (resume list, Unique ID, rows -> source_file), so they are two drawings.
    _disk_case(monkeypatch, True)
    client, app = make_client(settings)
    with client:
        assert client.get("/").json()["case_sensitive_paths"] is True
        files = ["A.pdf", "a.pdf", "Sub/X.pdf", "SUB/Y.pdf"]
        bid = create(client, files=files)["batch_id"]
        for path in files:
            assert put(client, bid, path, path.encode()).status_code == 201, path
        assert sorted(app.state.store.get(bid)["files"]) == sorted(files)


def _get_app_with_token(monkeypatch, token, allow_no_auth=None):
    """get_app() as uvicorn calls it, with settings whose token is `token`."""
    from edde_server import app as app_module

    root = Path(app_module.__file__).resolve().parent.parent
    settings = dataclasses.replace(load_settings(root, environ={}), api_token=token)
    monkeypatch.setattr(app_module, "load_settings", lambda *a, **k: settings)
    monkeypatch.setattr(app_module, "create_app", lambda s=None: ("app", s))
    if allow_no_auth is None:
        monkeypatch.delenv("EDDE_ALLOW_NO_AUTH", raising=False)
    else:
        monkeypatch.setenv("EDDE_ALLOW_NO_AUTH", allow_no_auth)
    return app_module.get_app()


def test_server_refuses_to_start_without_a_token(monkeypatch):
    # Review major #2: a blank token silently turned auth off on a public port.
    with pytest.raises(RuntimeError, match="API token"):
        _get_app_with_token(monkeypatch, None)


@pytest.mark.parametrize("token", ["change-me", "x" * 15])
def test_server_refuses_a_short_token(monkeypatch, token):
    with pytest.raises(RuntimeError, match="at least 16"):
        _get_app_with_token(monkeypatch, token)


def test_no_auth_needs_an_explicit_opt_in_and_warns(monkeypatch, caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="edde_server"):
        app, settings = _get_app_with_token(monkeypatch, None, allow_no_auth="1")
    assert app == "app" and settings.api_token is None
    assert "authentication is OFF" in caplog.text
    app, settings = _get_app_with_token(monkeypatch, "k" * 16)
    assert app == "app" and settings.api_token == "k" * 16


def test_root_shows_only_status_without_the_token(settings):
    # Review minor #15: GET / is public (health check) but showed the running batch and queue.
    token = "s" * 32
    client, _ = make_client(dataclasses.replace(settings, api_token=token))
    with client:
        bare = client.get("/").json()
        assert set(bare) == {"status", "service", "version"} and bare["status"] == "running"
        assert set(client.get("/", headers={"Authorization": "Bearer wrong"}).json()) == {"status", "service", "version"}
        full = client.get("/", headers={"Authorization": f"Bearer {token}"}).json()
        assert {"queue_depth", "running_batch", "models", "case_sensitive_paths"} <= set(full)
        assert "queue_depth" in client.get("/", headers={"X-API-Key": token}).json()


def _cleaned_workbook(app, bid, names):
    import openpyxl

    store = app.state.store
    batch = store.get(bid)
    work = store.work_dir(bid, batch["folder_name"])
    work.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Unique ID", "Available Files", "Image Path"])
    for name in names:
        ws.append([name.rsplit(".", 1)[0], name, str(work / name)])
    wb.save(work / f"{batch['folder_name']}_combined_dataclean.xlsx")
    return work


def test_cleaned_rows_wait_for_the_first_wave(settings):
    client, _ = make_client(settings)
    with client:
        bid = create(client)["batch_id"]
        res = client.get(f"/batches/{bid}/cleaned-rows")
        assert res.status_code == 404 and res.json()["error"]["code"] == "NOT_READY"


def test_cleaned_rows_are_the_cleaned_workbook_with_final_and_etag(settings):
    # learning/16 §18: the booklet is built from EDDE's own cleaned rows (Echo field names),
    # matched to the wizard's files by source_file, never by the cleaned Unique ID.
    client, app = make_client(settings)
    with client:
        bid = create(client, files=["A.pdf"])["batch_id"]
        work = _cleaned_workbook(app, bid, ["A.pdf"])
        res = client.get(f"/batches/{bid}/cleaned-rows")
        body = res.json()
        assert res.status_code == 200 and body["final"] is False and body["batch_status"] == "open"
        assert body["columns"] == ["Unique ID", "Available Files", "Image Path"]
        assert body["rows"] == [{"source_file": "A.pdf", "row": {
            "Unique ID": "A", "Available Files": "A.pdf", "Image Path": str(work / "A.pdf")}}]
        etag = res.headers["etag"]
        assert client.get(f"/batches/{bid}/cleaned-rows", headers={"If-None-Match": etag}).status_code == 304
        app.state.store.update(bid, lambda b: b.update(status="completed"))
        res = client.get(f"/batches/{bid}/cleaned-rows", headers={"If-None-Match": etag})
        assert res.status_code == 200 and res.json()["final"] is True


def test_batch_status_names_the_drawing_being_read(settings, monkeypatch):
    # For the wizard's card: "still reading A.pdf" instead of a bare "Working".
    fake = Path(__file__).parent / "fixtures" / "fake_edde.py"
    client, app = make_client(dataclasses.replace(settings, script_path=fake))
    monkeypatch.setenv("FAKE_EDDE_SLEEP", "0.3")
    with client:
        bid = create(client, files=["A.pdf"])["batch_id"]
        assert put(client, bid, "A.pdf").status_code == 201
        assert client.post(f"/batches/{bid}/seal").status_code == 200
        assert client.get(f"/batches/{bid}").json()["current"] is None  # no run yet
        worker, during = app.state.worker, []
        real_mark = worker._mark

        def spy(batch_id, rel, state):
            real_mark(batch_id, rel, state)
            during.append(client.get(f"/batches/{bid}").json())

        monkeypatch.setattr(worker, "_mark", spy)
        worker.run_wave(bid)
        assert len(during) == 1 and during[0]["running"] is True
        current = during[0]["current"]
        assert current["file"] == "A.pdf" and current["file_started_at"]
        assert current["limit_s"] == 600 and 0 <= current["silent_for_s"] < 5 and current["solo"] is False
        after = client.get(f"/batches/{bid}").json()
        assert after["current"] is None and after["status"] == "completed"
