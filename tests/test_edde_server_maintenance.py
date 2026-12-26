# Ported from edde-api tests/test_edde_server_maintenance.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.maintenance + worker shutdown + app lifespan (learning/17 Task 9)."""
from __future__ import annotations

import configparser
import dataclasses
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import openpyxl
import pytest
from fastapi.testclient import TestClient

from edde_server.app import create_app
from edde_server.maintenance import drain_cloud_sync, expired_batches, recover
from edde_server.settings import load_settings
from edde_server.store import BatchStore
from edde_server.worker import Worker, queue_base_dir

FAKE = Path(__file__).parent / "fixtures" / "fake_edde.py"
CONFIRMED = {"status": "confirmed", "org_db": "sncdsb", "claim": "sncdsb", "detected": {}}


def _app_root(tmp_path, config="[DEFAULT]\nx = 1\n"):
    root = tmp_path / "app"
    root.mkdir(parents=True)
    (root / "config.ini").write_text(config, encoding="utf-8")
    return root


@pytest.fixture
def env(tmp_path):
    settings = load_settings(_app_root(tmp_path), environ={"EDDE_SERVER_SCRIPT": str(FAKE)})
    return settings, BatchStore(settings.jobs_root)


def _workbook(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.active["A1"] = value
    wb.save(path)


def _interrupted_batch(store, rows_before=0):
    """A sealed batch whose wave 1 was cut off: A processing, B queued, both in work/."""
    batch = store.create("Holy Angels", ["A.pdf", "B.pdf"], "", "", sealed=True)
    bid = batch["batch_id"]
    work = store.work_dir(bid)
    for name in ("A.pdf", "B.pdf"):
        (work / name).write_bytes(b"%PDF")
    _workbook(store.runs_dir(bid) / "1" / "backup" / "Holy Angels.xlsx", "good")
    (work / "Holy Angels.xlsx").write_bytes(b"PK\x03\x04broken")

    def fn(b):
        b["files"] = {
            "A.pdf": {"state": "processing", "attempts": 0, "received_ts": 1.0},
            "B.pdf": {"state": "queued", "attempts": 0, "received_ts": 1.0},
        }
        b["waves"] = [{"n": 1, "started_at": "x", "ended_at": None, "files": ["A.pdf", "B.pdf"],
                       "rows_before": rows_before, "interrupted": False}]

    store.update(bid, fn)
    return bid


def test_recover_requeues_restores_and_the_batch_then_completes(env):
    settings, store = env
    bid = _interrupted_batch(store)
    assert recover(store) == [bid]
    batch = store.get(bid)
    assert batch["files"]["A.pdf"]["state"] == "queued"
    assert batch["waves"][0]["interrupted"] is True and batch["waves"][0]["ended_at"]
    work = store.work_dir(bid)
    assert openpyxl.load_workbook(work / "Holy Angels.xlsx")["Sheet"]["A1"].value == "good"
    worker = Worker(settings, store)
    assert worker.pick_next_batch() == bid
    worker.run_wave(bid)
    batch = store.get(bid)
    assert batch["status"] == "completed"
    assert {f["state"] for f in batch["files"].values()} == {"done"}
    assert recover(store) == []


def test_recover_marks_done_the_files_the_cut_wave_already_wrote(env):
    _settings, store = env
    bid = _interrupted_batch(store)
    row = {"Resized Image Path": f"edde_jobs/{bid}/work/Holy Angels/A.pdf"}
    store.rows_path(bid).write_text(json.dumps(row) + "\n", encoding="utf-8")
    recover(store)
    batch = store.get(bid)
    assert batch["files"]["A.pdf"]["state"] == "done"
    assert batch["files"]["B.pdf"]["state"] == "queued"
    assert batch["rows_count"] == 1


def test_expired_batches(env):
    _settings, store = env
    now = datetime(2026, 12, 31, tzinfo=timezone.utc)
    old = store.create("A", [], "", "")["batch_id"]
    fresh = store.create("B", [], "", "")["batch_id"]
    running = store.create("C", [], "", "")["batch_id"]
    store.update(old, lambda b: b.update(status="completed", completed_at=(now - timedelta(days=31)).isoformat()))
    store.update(fresh, lambda b: b.update(status="failed", completed_at=(now - timedelta(days=2)).isoformat()))
    store.update(running, lambda b: b.update(created_at=(now - timedelta(days=90)).isoformat()))
    assert expired_batches(store, 30, now) == [old]


def _cloud_config(enabled: int) -> str:
    return (
        "[CLOUD_SYNC_SETTINGS]\n"
        f"enable_cloud_sync = {enabled}\n"
        "node_id = edde-server-test\n"
        "authorization_header = Bearer t\n"
        "cloud_sync_api_url = https://example.invalid\n"
    )


def test_drain_skipped_when_cloud_sync_disabled(tmp_path):
    settings = load_settings(_app_root(tmp_path, _cloud_config(0)), environ={})
    calls = []
    assert drain_cloud_sync(settings, run=calls.append) is None
    assert calls == []


def test_drain_runs_when_enabled(tmp_path):
    settings = load_settings(_app_root(tmp_path, _cloud_config(1)), environ={})
    calls = []
    drain_cloud_sync(settings, run=lambda cfg: calls.append(cfg) or "ok")
    assert len(calls) == 1 and calls[0].node_id == "edde-server-test"


def test_drain_errors_are_swallowed(tmp_path):
    settings = load_settings(_app_root(tmp_path, _cloud_config(1)), environ={})

    def boom(_cfg):
        raise RuntimeError("network")

    assert drain_cloud_sync(settings, run=boom) is None


def test_queue_base_dir_follows_the_base_config(tmp_path):
    settings = load_settings(_app_root(tmp_path, "[CLOUD_SYNC_SETTINGS]\nsync_queue_dir = q\n"), environ={})
    assert queue_base_dir(settings) == (settings.app_root / "q").resolve()
    plain = load_settings(_app_root(tmp_path / "x"), environ={})
    assert queue_base_dir(plain) == plain.app_root.resolve()


def test_stop_current_requeues_without_counting_attempts(env, monkeypatch):
    settings, store = env
    monkeypatch.setenv("FAKE_EDDE_SLEEP", "3")
    batch = store.create("F", ["A.pdf", "B.pdf"], "", "", sealed=True)
    bid = batch["batch_id"]
    for name in ("A.pdf", "B.pdf"):
        (store.incoming_dir(bid) / name).write_bytes(b"%PDF")
    store.update(bid, lambda b: b["files"].update(
        {n: {"state": "received", "attempts": 0, "received_ts": 1.0} for n in ("A.pdf", "B.pdf")}))
    worker = Worker(settings, store)
    thread = threading.Thread(target=worker.run_wave, args=(bid,))
    thread.start()
    deadline = time.time() + 20
    while worker.busy_batch != bid and time.time() < deadline:
        time.sleep(0.05)
    worker.stop_current()
    thread.join(30)
    batch = store.get(bid)
    assert batch["waves"][-1]["interrupted"] is True
    assert {f["state"] for f in batch["files"].values()} == {"queued"}
    assert {f["attempts"] for f in batch["files"].values()} == {0}
    assert batch["status"] == "sealed"


def test_app_lifespan_recovers_and_runs_batches(env):
    settings, store = env
    settings = dataclasses.replace(settings, wave_max_wait_s=0)
    interrupted = _interrupted_batch(store)
    app = create_app(settings, start_background=True, org_checker=lambda *a: dict(CONFIRMED))
    with TestClient(app) as client:
        bid = client.post("/batches", json={"folder_name": "New", "files": ["N-1.pdf"], "org_db_claim": "sncdsb"}).json()["batch_id"]
        assert client.put(f"/batches/{bid}/files", params={"path": "N-1.pdf"}, content=b"%PDF").status_code == 201
        client.post(f"/batches/{bid}/seal")
        deadline = time.time() + 60
        while time.time() < deadline:
            states = [client.get(f"/batches/{b}").json()["status"] for b in (bid, interrupted)]
            if states == ["completed", "completed"]:
                break
            time.sleep(0.2)
        assert states == ["completed", "completed"]
        rows = client.get(f"/batches/{bid}/rows").json()["rows"]
        assert [r["source_file"] for r in rows] == ["N-1.pdf"]
    cp = configparser.ConfigParser()
    cp.read(store.runs_dir(bid) / "1" / "config.ini")
    assert cp["TRANSFORMER_EXTRACTION_SETTINGS"]["org_db"] == "sncdsb"
