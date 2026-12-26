# Ported from edde-api tests/test_edde_server_worker.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.worker: waves against tests/fixtures/fake_edde.py (learning/17 Task 6)."""
from __future__ import annotations

import configparser
import dataclasses
from pathlib import Path

import openpyxl
import pytest

from edde_server.settings import load_settings
from edde_server.store import BatchStore, utc_now
from edde_server.worker import Worker, restore_broken_workbooks

FAKE = Path(__file__).parent / "fixtures" / "fake_edde.py"


class Clock:
    def __init__(self, t: float = 1000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def env(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    (root / "config.ini").write_text("[DEFAULT]\ncheck_subdirectory = 0\n", encoding="utf-8")
    settings = load_settings(root, environ={"EDDE_SERVER_SCRIPT": str(FAKE)})
    store = BatchStore(settings.jobs_root)
    clock = Clock()
    return settings, store, clock


def receive(store, bid, rel, ts, data=b"%PDF-fake"):
    path = store.incoming_dir(bid) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

    def fn(b):
        b["files"][rel] = {
            "state": "received", "attempts": 0, "received_at": utc_now(),
            "received_ts": ts, "source": "upload", "error": None,
        }

    store.update(bid, fn)


def sealed_batch(store, names, ts=1000.0, folder="Holy Angels"):
    bid = store.create(folder, names, "", "", sealed=True)["batch_id"]
    for name in names:
        receive(store, bid, name, ts)
    return bid


def test_sealed_batch_of_three_runs_in_one_wave(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "sub/B.tif", "Plán 01.pdf"])
    worker = Worker(settings, store, clock=clock)
    assert worker.pick_next_batch() == bid
    wave = worker.run_wave(bid)
    batch = store.get(bid)
    assert {f["state"] for f in batch["files"].values()} == {"done"}
    assert batch["status"] == "completed" and batch["completed_at"]
    assert batch["rows_count"] == 3
    assert wave["exit_code"] == 0 and wave["models_line"].startswith("enabled=True loaded=True")
    cp = configparser.ConfigParser()
    cp.read(store.runs_dir(bid) / "1" / "config.ini")
    assert cp["CLOUD_SYNC_SETTINGS"]["sync_queue_dir"] == settings.app_root.resolve().as_posix()
    assert (store.work_dir(bid) / "sub" / "B.tif").exists()
    assert (store.runs_dir(bid) / "1" / "stdout.txt").read_text(encoding="utf-8").count("Processing:") == 3


def test_wave_passes_the_batch_user_to_the_pipeline(env):
    # learning/24 (echo-data-wizard): the pipeline stamps source_user_id from EDDE_SOURCE_USER_ID.
    settings, store, clock = env
    echo_id = "6a1b2c3d4e5f60718293a4b5"
    with_user = store.create("Holy Angels", ["A.pdf"], "", "", sealed=True, user_id=echo_id)["batch_id"]
    receive(store, with_user, "A.pdf", 1000.0)
    without = sealed_batch(store, ["B.pdf"], folder="Holy Saviour")
    worker = Worker(settings, store, clock=clock)
    worker.run_wave(with_user)
    worker.run_wave(without)
    out_with = (store.runs_dir(with_user) / "1" / "stdout.txt").read_text(encoding="utf-8")
    out_without = (store.runs_dir(without) / "1" / "stdout.txt").read_text(encoding="utf-8")
    assert f"fake: source user wiz-{echo_id}" in out_with
    assert "fake: source user none" in out_without


def test_thirty_files_run_in_three_waves(env):
    settings, store, clock = env
    settings = dataclasses.replace(settings, wave_size=10)
    bid = sealed_batch(store, [f"D-{i:03d}.pdf" for i in range(30)])
    worker = Worker(settings, store, clock=clock)
    for _ in range(3):
        assert worker.pick_next_batch() == bid
        worker.run_wave(bid)
    batch = store.get(bid)
    assert len(batch["waves"]) == 3 and [len(w["files"]) for w in batch["waves"]] == [10, 10, 10]
    assert batch["status"] == "completed" and batch["rows_count"] == 30
    assert worker.pick_next_batch() is None


def test_failing_file_retries_then_moves_to_failed(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B_FAIL.pdf"])
    worker = Worker(settings, store, clock=clock)
    worker.run_wave(bid)
    batch = store.get(bid)
    assert batch["files"]["B_FAIL.pdf"]["state"] == "retrying"
    assert batch["files"]["B_FAIL.pdf"]["attempts"] == 1
    assert batch["status"] == "sealed"
    assert worker.pick_next_batch() == bid
    worker.run_wave(bid)
    batch = store.get(bid)
    info = batch["files"]["B_FAIL.pdf"]
    assert info["state"] == "failed" and info["attempts"] == 2 and "boom" in info["error"]
    assert (store.failed_dir(bid) / "B_FAIL.pdf").exists()
    assert not (store.work_dir(bid) / "B_FAIL.pdf").exists()
    assert batch["status"] == "completed" and batch["files"]["A.pdf"]["state"] == "done"


def test_a_drawing_read_without_a_row_gets_a_readable_error(env, monkeypatch):
    # The real script ends its run on a line of '='; that line was stored as the error of
    # every file without a row (echo-data-wizard load test, 2026-11-18).
    monkeypatch.setenv("FAKE_EDDE_BANNER", "1")
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B_NOROW.pdf"])
    Worker(settings, store, clock=clock).run_wave(bid)
    error = store.get(bid)["files"]["B_NOROW.pdf"]["error"]
    assert "=====" not in error
    assert "no row" in error and "read" in error


def test_a_drawings_own_error_line_wins_over_the_closing_banner(env, monkeypatch):
    monkeypatch.setenv("FAKE_EDDE_BANNER", "1")
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B_FAIL.pdf", "C.pdf"])
    Worker(settings, store, clock=clock).run_wave(bid)
    error = store.get(bid)["files"]["B_FAIL.pdf"]["error"]
    assert "boom B_FAIL.pdf" in error and "=====" not in error


def test_all_failed_batch_is_failed(env):
    settings, store, clock = env
    settings = dataclasses.replace(settings, max_attempts=1)
    bid = sealed_batch(store, ["X_FAIL.pdf"])
    Worker(settings, store, clock=clock).run_wave(bid)
    assert store.get(bid)["status"] == "failed"


def test_azure_auth_pauses_without_counting_attempts(env, monkeypatch):
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_AZURE_AUTH", "1")
    bid = sealed_batch(store, ["A.pdf"])
    worker = Worker(settings, store, clock=clock)
    wave = worker.run_wave(bid)
    assert wave["azure_auth_failed"] is True
    assert worker.paused_until == clock.t + settings.azure_pause_s
    info = store.get(bid)["files"]["A.pdf"]
    assert info["state"] == "queued" and info["attempts"] == 0
    assert worker.pick_next_batch() is None
    clock.t += settings.azure_pause_s + 1
    monkeypatch.delenv("FAKE_EDDE_AZURE_AUTH")
    assert worker.pick_next_batch() == bid
    worker.run_wave(bid)
    assert store.get(bid)["status"] == "completed"


def test_immediate_batch_starts_with_one_file(env):
    settings, store, clock = env
    bid = store.create("F", [], "", "", immediate=True)["batch_id"]
    receive(store, bid, "A.pdf", ts=clock.t)
    assert Worker(settings, store, clock=clock).pick_next_batch() == bid


def test_open_batch_waits_for_wave_max_wait(env):
    settings, store, clock = env
    bid = store.create("F", ["A.pdf"], "", "")["batch_id"]
    receive(store, bid, "A.pdf", ts=clock.t)
    worker = Worker(settings, store, clock=clock)
    clock.t += 10
    assert worker.pick_next_batch() is None
    clock.t += settings.wave_max_wait_s
    assert worker.pick_next_batch() == bid


def test_open_batch_starts_when_a_full_wave_is_waiting(env):
    settings, store, clock = env
    settings = dataclasses.replace(settings, wave_size=2)
    bid = store.create("F", [], "", "")["batch_id"]
    receive(store, bid, "A.pdf", ts=clock.t)
    receive(store, bid, "B.pdf", ts=clock.t)
    assert Worker(settings, store, clock=clock).pick_next_batch() == bid


def test_pick_skips_batches_waiting_for_org_confirmation(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf"])
    store.update(bid, lambda b: b.update(needs_org_confirmation=True))
    assert Worker(settings, store, clock=clock).pick_next_batch() is None


def test_pick_oldest_pending_first(env):
    settings, store, clock = env
    newer = sealed_batch(store, ["A.pdf"], ts=500.0)
    older = sealed_batch(store, ["B.pdf"], ts=300.0)
    assert Worker(settings, store, clock=clock).pick_next_batch() == older
    assert newer != older


def test_sealed_batch_with_no_files_completes_without_a_process(env):
    settings, store, clock = env
    settings = dataclasses.replace(settings, script_path=Path("does-not-exist.py"))
    bid = store.create("F", ["never-sent.pdf"], "", "", sealed=True)["batch_id"]
    worker = Worker(settings, store, clock=clock)
    assert worker.pick_next_batch() == bid
    worker.run_wave(bid)
    batch = store.get(bid)
    assert batch["status"] == "completed" and batch["waves"] == []
    assert store.counts(batch)["missing"] == 1


def test_unverified_org_rechecked_before_first_wave(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["HA-1.pdf"])
    store.update(bid, lambda b: b.update(org_check={"status": "unverified"}, org_db="ldsb", org_db_claim="ldsb"))
    calls = []

    def checker(folder, files, claim):
        calls.append((folder, list(files), claim))
        return {"status": "mismatch", "org_db": None, "claim": claim, "detected": {}}

    worker = Worker(settings, store, clock=clock, org_checker=checker)
    assert worker.run_wave(bid) is None
    batch = store.get(bid)
    assert calls == [("Holy Angels", ["HA-1.pdf"], "ldsb")]
    assert batch["needs_org_confirmation"] is True and batch["waves"] == []
    assert batch["org_db"] is None


def _workbook(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    wb.active["A1"] = value
    wb.save(path)


def test_restore_broken_workbooks(tmp_path):
    backup, work = tmp_path / "backup", tmp_path / "work"
    _workbook(backup / "sub" / "sub.xlsx", "good")
    _workbook(backup / "ok.xlsx", "backup")
    _workbook(work / "ok.xlsx", "current")
    (work / "sub").mkdir(parents=True)
    (work / "sub" / "sub.xlsx").write_bytes(b"PK\x03\x04truncated")
    assert restore_broken_workbooks(backup, work) == ["sub/sub.xlsx"]
    assert openpyxl.load_workbook(work / "sub" / "sub.xlsx")["Sheet"]["A1"].value == "good"
    assert openpyxl.load_workbook(work / "ok.xlsx")["Sheet"]["A1"].value == "current"


def test_missing_upload_copy_fails_that_file_and_the_wave_goes_on(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B.pdf"])
    (store.incoming_dir(bid) / "B.pdf").unlink()  # e.g. a re-upload that lost a race with seal
    worker = Worker(settings, store, clock=clock)
    worker.run_wave(bid)
    batch = store.get(bid)
    assert batch["files"]["A.pdf"]["state"] == "done"
    assert batch["files"]["B.pdf"]["state"] == "failed"
    assert "missing" in batch["files"]["B.pdf"]["error"]
    assert batch["status"] == "completed"


def test_a_batch_whose_wave_raises_is_skipped_for_a_while(env, monkeypatch):
    settings, store, clock = env
    bad = sealed_batch(store, ["A.pdf"], ts=100.0)
    good = sealed_batch(store, ["B.pdf"], ts=200.0)
    worker = Worker(settings, store, clock=clock)
    assert worker.pick_next_batch() == bad
    worker.wave_failed(bad, RuntimeError("disk full"))
    assert worker.pick_next_batch() == good
    assert store.get(bad)["last_error"].startswith("wave error: disk full")
    clock.t += 61
    assert worker.pick_next_batch() == bad


def test_python_that_cannot_start_pauses_without_counting_attempts(env):
    settings, store, clock = env
    settings = dataclasses.replace(settings, python_exe=str(Path(settings.app_root) / "no-such-python.exe"))
    bid = sealed_batch(store, ["A.pdf"])
    worker = Worker(settings, store, clock=clock)
    wave = worker.run_wave(bid)
    assert wave["start_error"]
    assert worker.paused_until == clock.t + settings.azure_pause_s
    info = store.get(bid)["files"]["A.pdf"]
    assert info["state"] == "queued" and info["attempts"] == 0


def test_files_turn_done_as_their_rows_arrive_not_at_wave_end(env, monkeypatch):
    # Live run 2026-11-11: a drawing's row was served while its state still said
    # "processing" until the whole wave ended (up to wave_size drawings later).
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_SLEEP", "0.3")  # paced like EDDE: one row per drawing
    bid = sealed_batch(store, ["A.pdf", "B.pdf", "C.pdf"])
    worker = Worker(settings, store, clock=clock)
    seen = {}
    real_mark = worker._mark

    def spy(batch_id, rel, state):
        batch = store.get(batch_id)
        seen[rel] = {r: f["state"] for r, f in batch["files"].items()}
        seen[rel]["rows_count"] = batch["rows_count"]
        real_mark(batch_id, rel, state)

    monkeypatch.setattr(worker, "_mark", spy)
    worker.run_wave(bid)
    assert seen["B.pdf"]["A.pdf"] == "done"
    assert seen["C.pdf"]["A.pdf"] == "done" and seen["C.pdf"]["B.pdf"] == "done"
    assert seen["B.pdf"]["rows_count"] == 1 and seen["C.pdf"]["rows_count"] == 2
    assert store.counts(store.get(bid))["done"] == 3


def test_wave_end_snapshots_the_cleaned_rows(env):
    from edde_server import cleaned

    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "sub/B.tif"])
    Worker(settings, store, clock=clock).run_wave(bid)
    snap = cleaned.read(store, bid)
    assert snap["wave"] == 1
    assert sorted(r["source_file"] for r in snap["rows"]) == ["A.pdf", "sub/B.tif"]


# -- one stuck or crashing drawing (review 2026-11-15) ----------------------------
# per_drawing_timeout_s is the longest silence a run may have. 2 s here: well above
# the fake script's start-up and its closing workbook write, well below a HANG.
def quick(settings, **changes):
    return dataclasses.replace(settings, per_drawing_timeout_s=2.0, **changes)


def states(batch):
    return {rel: (f["state"], f["attempts"]) for rel, f in batch["files"].items()}


def test_stuck_drawing_is_the_only_one_charged_an_attempt(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B-HANG.pdf", "C.pdf", "D.pdf"])
    wave = Worker(quick(settings), store, clock=clock).run_wave(bid)
    batch = store.get(bid)
    assert wave["interrupted"] is True
    assert states(batch) == {
        "A.pdf": ("done", 0),
        "B-HANG.pdf": ("retrying", 1),
        "C.pdf": ("queued", 0),  # never started: not its fault
        "D.pdf": ("queued", 0),
    }
    assert "no progress" in batch["files"]["B-HANG.pdf"]["error"]
    assert batch["files"]["C.pdf"]["error"] is None


def test_crash_charges_only_the_drawing_it_happened_on(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B-CRASH.pdf", "C.pdf"])
    wave = Worker(settings, store, clock=clock).run_wave(bid)
    batch = store.get(bid)
    assert wave["exit_code"] == 3
    assert states(batch) == {
        "A.pdf": ("done", 0),
        "B-CRASH.pdf": ("retrying", 1),
        "C.pdf": ("queued", 0),
    }
    assert "exit code 3" in batch["files"]["B-CRASH.pdf"]["error"]


def test_drawings_after_a_stuck_one_finish_and_it_runs_alone_last(env):
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B-HANG.pdf", "C.pdf", "D.pdf"])
    worker = Worker(quick(settings, solo_timeout_s=2.0), store, clock=clock)
    worker.run_wave(bid)  # stops on B
    assert not (store.work_dir(bid) / "B-HANG.pdf").exists()  # set aside, out of the next run
    worker.run_wave(bid)
    batch = store.get(bid)
    assert batch["waves"][1]["files"] == ["C.pdf", "D.pdf"]
    assert states(batch)["C.pdf"] == ("done", 0) and states(batch)["D.pdf"] == ("done", 0)
    assert batch["status"] == "sealed"  # B still owes its second try
    assert worker.pick_next_batch() == bid
    worker.run_wave(bid)  # B alone: stuck again
    batch = store.get(bid)
    assert batch["waves"][2]["files"] == ["B-HANG.pdf"] and batch["waves"][2]["solo"] is True
    assert states(batch)["B-HANG.pdf"] == ("failed", 2)
    assert (store.failed_dir(bid) / "B-HANG.pdf").exists()
    assert batch["status"] == "completed" and batch["rows_count"] == 3


def test_slow_drawing_stopped_once_finishes_on_its_longer_run_alone(env, monkeypatch):
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_HANG", "3.5")  # slow, not stuck: longer than the 2 s limit
    bid = sealed_batch(store, ["A.pdf", "B-HANG.pdf"])
    worker = Worker(quick(settings, solo_timeout_s=30.0), store, clock=clock)
    worker.run_wave(bid)
    assert states(store.get(bid))["B-HANG.pdf"] == ("retrying", 1)
    worker.run_wave(bid)
    batch = store.get(bid)
    assert states(batch) == {"A.pdf": ("done", 0), "B-HANG.pdf": ("done", 1)}
    assert batch["files"]["B-HANG.pdf"]["error"] is None
    assert batch["status"] == "completed" and batch["rows_count"] == 2


def test_log_file_growth_counts_as_progress(env, monkeypatch):
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_SLOW", "4")  # twice the limit, logging all the way
    bid = sealed_batch(store, ["A-SLOW.pdf"])
    wave = Worker(quick(settings), store, clock=clock).run_wave(bid)
    assert wave["interrupted"] is False
    assert states(store.get(bid)) == {"A-SLOW.pdf": ("done", 0)}


def test_run_that_dies_before_any_drawing_charges_every_file(env, monkeypatch):
    # Nobody to blame and nothing read: attempts still count, so a server that cannot
    # run EDDE at all ends in "failed" instead of retrying for ever.
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_DIE", "1")
    bid = sealed_batch(store, ["A.pdf", "B.pdf"])
    worker = Worker(settings, store, clock=clock)
    worker.run_wave(bid)
    assert states(store.get(bid)) == {"A.pdf": ("retrying", 1), "B.pdf": ("retrying", 1)}
    worker.run_wave(bid)
    assert store.get(bid)["status"] == "failed"


def test_a_drawing_waiting_to_run_alone_lets_other_batches_go_first(env):
    settings, store, clock = env
    first = sealed_batch(store, ["A.pdf"], ts=100.0)
    store.update(first, lambda b: b["files"]["A.pdf"].update(state="retrying", attempts=1, solo=True))
    second = sealed_batch(store, ["B.pdf"], ts=200.0)
    worker = Worker(settings, store, clock=clock)
    assert worker.pick_next_batch() == second  # though A.pdf has waited longer
    store.update(second, lambda b: b.update(status="completed"))
    assert worker.pick_next_batch() == first


def test_drawing_marked_to_run_alone_is_kept_out_of_a_normal_wave(env):
    # As after a server restart in the middle of B's run alone: B sits in the work folder.
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B.pdf"])
    work = store.work_dir(bid)
    (store.incoming_dir(bid) / "B.pdf").replace(work / "B.pdf")
    store.update(bid, lambda b: b["files"]["B.pdf"].update(state="queued", attempts=1, solo=True))
    worker = Worker(settings, store, clock=clock)
    wave = worker.run_wave(bid)
    assert wave["files"] == ["A.pdf"]
    assert states(store.get(bid)) == {"A.pdf": ("done", 0), "B.pdf": ("queued", 1)}
    assert (store.batch_dir(bid) / "held" / "B.pdf").exists() and not (work / "B.pdf").exists()
    wave = worker.run_wave(bid)
    assert wave["files"] == ["B.pdf"] and wave["solo"] is True
    batch = store.get(bid)
    assert states(batch)["B.pdf"] == ("done", 1) and batch["status"] == "completed"


def test_status_names_the_drawing_being_read(env, monkeypatch):
    settings, store, clock = env
    monkeypatch.setenv("FAKE_EDDE_SLEEP", "0.3")
    bid = sealed_batch(store, ["A.pdf", "B.pdf"])
    worker = Worker(settings, store, clock=clock)
    seen = []
    real_mark = worker._mark

    def spy(batch_id, rel, state):
        real_mark(batch_id, rel, state)
        seen.append(worker.activity(batch_id))

    monkeypatch.setattr(worker, "_mark", spy)
    worker.run_wave(bid)
    assert [s["file"] for s in seen] == ["A.pdf", "B.pdf"]
    assert seen[0]["limit_s"] == 600 and 0 <= seen[0]["silent_for_s"] < 5
    assert seen[0]["solo"] is False
    assert worker.activity(bid) is None  # nothing is running now


def test_crash_while_saving_a_drawing_charges_that_drawing(env):
    # EDDE prints "Completed in" when the read is over and writes the row after it, so a
    # run that dies in between was still on that drawing.
    settings, store, clock = env
    bid = sealed_batch(store, ["A.pdf", "B-BADROW.pdf", "C.pdf"])
    Worker(settings, store, clock=clock).run_wave(bid)
    batch = store.get(bid)
    assert states(batch) == {
        "A.pdf": ("done", 0),
        "B-BADROW.pdf": ("retrying", 1),
        "C.pdf": ("queued", 0),
    }
    assert batch["files"]["B-BADROW.pdf"]["solo"] is True
