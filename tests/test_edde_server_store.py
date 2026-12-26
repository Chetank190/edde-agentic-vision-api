# Ported from edde-api tests/test_edde_server_store.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.settings + edde_server.store (learning/17 Task 3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from edde_server.settings import ACCEPTED_EXTENSIONS, load_settings, resized_dir_for
from edde_server.store import (
    BadPath,
    BatchStore,
    NotFound,
    UnsupportedFileType,
    check_extension,
    safe_folder_name,
    safe_relative_path,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a.pdf", "a.pdf"),
        ("sub/a.pdf", "sub/a.pdf"),
        ("sub\\a.pdf", "sub/a.pdf"),
        ("Plán 01.pdf", "Plán 01.pdf"),
        ("St Martin/HA 0059 #2.pdf", "St Martin/HA 0059 #2.pdf"),
    ],
)
def test_safe_relative_path_accepts(raw, expected):
    assert safe_relative_path(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "../a.pdf", "a/../../b.pdf", "/etc/a.pdf", "C:\\a.pdf", "C:a.pdf", "a//b.pdf", "./a.pdf", "sub/"],
)
def test_safe_relative_path_rejects(raw):
    with pytest.raises(BadPath):
        safe_relative_path(raw)


def test_safe_folder_name():
    assert safe_folder_name("  Holy Angels ") == "Holy Angels"
    for bad in ["", ".", "..", "a/b", "a\\b"]:
        with pytest.raises(BadPath):
            safe_folder_name(bad)


def test_check_extension():
    assert ACCEPTED_EXTENSIONS == (".tif", ".tiff", ".jpg", ".jpeg", ".pdf")
    check_extension("sub/A.PDF")
    for bad in ["a.png", "a.dwg", "a", "a.pdf.zip"]:
        with pytest.raises(UnsupportedFileType):
            check_extension(bad)


def _app_root(tmp_path: Path, server_section: str = "") -> Path:
    (tmp_path / "config.ini").write_text(f"[DEFAULT]\nx = 1\n{server_section}", encoding="utf-8")
    return tmp_path


def test_load_settings_defaults(tmp_path):
    s = load_settings(_app_root(tmp_path), environ={})
    assert s.jobs_root == (tmp_path / "edde_jobs").resolve()
    assert s.script_path == tmp_path / "edde_server_entry.py"
    assert s.base_config == tmp_path / "config.ini"
    assert s.api_token is None
    assert (s.wave_size, s.wave_max_wait_s, s.max_attempts) == (25, 60, 2)
    assert (s.per_drawing_timeout_s, s.ttl_days, s.max_file_mb) == (600, 30, 500)
    assert (s.sync_interval_s, s.azure_pause_s) == (900, 900)
    assert s.orientation_jobs_dir is None


def test_load_settings_reads_section_and_env(tmp_path):
    root = _app_root(tmp_path, "[EDDE_SERVER]\nwave_size = 10\napi_token = from-ini\n")
    s = load_settings(root, environ={"EDDE_API_TOKEN": "from-env", "EDDE_SERVER_SCRIPT": "fake.py"})
    assert s.wave_size == 10
    assert s.api_token == "from-env"
    assert s.script_path == (root / "fake.py").resolve()


@pytest.mark.parametrize("jobs_root", ["edde_jobs/drawings", "Manuals_jobs"])
def test_load_settings_rejects_drawing_or_manual_in_jobs_root(tmp_path, jobs_root):
    with pytest.raises(ValueError):
        load_settings(_app_root(tmp_path), environ={"EDDE_JOBS_ROOT": jobs_root})


def test_load_settings_rejects_jobs_root_outside_app_root(tmp_path):
    root = tmp_path / "app"
    root.mkdir()
    _app_root(root)
    with pytest.raises(ValueError):
        load_settings(root, environ={"EDDE_JOBS_ROOT": str(tmp_path / "elsewhere")})


def test_resized_dir_for(tmp_path):
    s = load_settings(_app_root(tmp_path), environ={})
    assert resized_dir_for(s, "abc") == tmp_path.resolve() / "resized_images" / "edde_jobs" / "abc"


def test_create_get_round_trip(tmp_path):
    store = BatchStore(tmp_path / "edde_jobs")
    b = store.create("Holy Angels", ["HA-1.pdf", "sub/HA-2.pdf"], "ldsb", "proj-1")
    got = store.get(b["batch_id"])
    assert got["folder_name"] == "Holy Angels"
    assert got["status"] == "open"
    assert got["declared_files"] == ["HA-1.pdf", "sub/HA-2.pdf"]
    assert got["files"] == {}
    assert got["org_db_claim"] == "ldsb"
    assert store.work_dir(b["batch_id"]) == tmp_path / "edde_jobs" / b["batch_id"] / "work" / "Holy Angels"
    assert store.rows_path(b["batch_id"]).name == "rows.jsonl"


def test_create_sealed(tmp_path):
    store = BatchStore(tmp_path)
    b = store.create("F", [], "", "", sealed=True)
    assert b["status"] == "sealed" and b["sealed_at"]


def test_get_unknown_raises(tmp_path):
    with pytest.raises(NotFound):
        BatchStore(tmp_path).get("nope")


def test_update_is_atomic(tmp_path):
    store = BatchStore(tmp_path)
    bid = store.create("F", [], "", "")["batch_id"]
    store.update(bid, lambda b: b.update(rows_count=7))
    assert store.get(bid)["rows_count"] == 7
    assert not list(store.batch_dir(bid).glob("*.tmp"))
    assert json.loads((store.batch_dir(bid) / "batch.json").read_text(encoding="utf-8"))["rows_count"] == 7


def test_list_filters_by_client_ref(tmp_path):
    store = BatchStore(tmp_path)
    store.create("A", [], "", "p1")
    store.create("B", [], "", "p2")
    assert [b["folder_name"] for b in store.list("p1")] == ["A"]
    assert len(store.list()) == 2


def test_counts_reports_missing(tmp_path):
    store = BatchStore(tmp_path)
    bid = store.create("F", ["a.pdf", "b.pdf", "c.pdf"], "", "")["batch_id"]

    def receive(b):
        b["files"]["a.pdf"] = {"state": "done", "attempts": 1}
        b["files"]["b.pdf"] = {"state": "received", "attempts": 0}

    store.update(bid, receive)
    counts = store.counts(store.get(bid))
    assert counts["done"] == 1 and counts["received"] == 1 and counts["missing"] == 1
    assert counts["failed"] == 0


def test_delete_removes_batch_and_extra_dirs(tmp_path):
    store = BatchStore(tmp_path / "jobs")
    bid = store.create("F", [], "", "")["batch_id"]
    extra = tmp_path / "resized" / bid
    extra.mkdir(parents=True)
    store.delete(bid, [extra])
    assert not store.batch_dir(bid).exists()
    assert not extra.exists()


@pytest.mark.parametrize("raw", ["x:y.pdf", "sub/a.pdf:stream.pdf", "a\x00.pdf", "a\x07b.pdf"])
def test_safe_relative_path_rejects_colon_and_control_chars(raw):
    # ':' would write an NTFS alternate data stream on a Windows host; NUL made open() raise (500).
    with pytest.raises(BadPath):
        safe_relative_path(raw)


def test_case_conflicts():
    from edde_server.store import case_conflicts

    assert case_conflicts(["A.pdf", "B.pdf", "A.pdf", "sub/A.pdf"]) == []
    assert case_conflicts(["A.pdf", "a.PDF"]) == [("A.pdf", "a.PDF")]
    assert case_conflicts(["Sub/A.pdf", "SUB/B.pdf", "sub/C.pdf"]) == [("Sub", "SUB/B.pdf"), ("Sub", "sub/C.pdf")]


@pytest.mark.skipif(sys.platform not in ("win32", "linux"), reason="host disk case rule known only here")
def test_case_probe_matches_the_host_disk(tmp_path):
    from edde_server.store import case_sensitive_fs

    # NTFS (Windows) folds letter case; ext4 (Linux, the droplet) keeps A.pdf and a.pdf apart.
    assert case_sensitive_fs(tmp_path) is (sys.platform == "linux")
    assert list(tmp_path.iterdir()) == []  # the probe file is gone
