# Ported from edde-api tests/test_edde_server_runconfig.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.runconfig + edde_server.progress (learning/17 Task 4)."""
from __future__ import annotations

import configparser

import pytest

from edde_server.progress import parse_line
from edde_server.runconfig import incremental_every, write_run_config


@pytest.mark.parametrize("rows, expected", [(0, 1), (99, 1), (100, 1), (250, 3), (5000, 25)])
def test_incremental_every(rows, expected):
    assert incremental_every(rows, 25) == expected


def test_write_run_config_sets_values_and_keeps_raw_text(tmp_path):
    base = tmp_path / "config.ini"
    base.write_text(
        "[DEFAULT]\ncheck_subdirectory = 0\n"
        "[PIPELINE_SETTINGS]\nincremental_save_every_n_drawings = 50\nnote = 50% of %(x)s\n"
        "[TRANSFORMER_EXTRACTION_SETTINGS]\norg_db =\norg_auto_detect = 1\n",
        encoding="utf-8",
    )
    out = write_run_config(
        base,
        tmp_path / "runs" / "1" / "config.ini",
        org_db="ckha",
        incremental_every=3,
        sync_queue_dir=tmp_path / "app",
    )
    raw = configparser.ConfigParser(interpolation=None)
    raw.read(out, encoding="utf-8")
    assert raw["PIPELINE_SETTINGS"]["note"] == "50% of %(x)s"
    # Read it the way the EDDE script reads config.ini.
    cp = configparser.ConfigParser()
    cp.read(out, encoding="utf-8")
    assert cp["DEFAULT"]["check_subdirectory"] == "1"
    assert cp["PIPELINE_SETTINGS"]["incremental_save_every_n_drawings"] == "3"
    assert cp["TRANSFORMER_EXTRACTION_SETTINGS"]["org_db"] == "ckha"
    assert cp["TRANSFORMER_EXTRACTION_SETTINGS"]["org_auto_detect"] == "1"
    assert cp["CLOUD_SYNC_SETTINGS"]["sync_queue_dir"] == (tmp_path / "app").resolve().as_posix()


def test_write_run_config_no_org_writes_empty(tmp_path):
    base = tmp_path / "config.ini"
    base.write_text("[DEFAULT]\nx = 1\n", encoding="utf-8")
    out = write_run_config(base, tmp_path / "r.ini", org_db=None, incremental_every=1, sync_queue_dir=tmp_path)
    cp = configparser.ConfigParser()
    cp.read(out, encoding="utf-8")
    assert cp["TRANSFORMER_EXTRACTION_SETTINGS"]["org_db"] == ""


@pytest.mark.parametrize(
    "line, expected",
    [
        ("[3/12] Processing: HA-0059.pdf", ("processing", "HA-0059.pdf")),
        ("\n[1/1] Processing: Plán 01.pdf  ", ("processing", "Plán 01.pdf")),
        ("  Discipline model: enabled=True loaded=True version=x", ("model", "enabled=True loaded=True version=x")),
        ("PROGRAM TERMINATED: Azure Cloud authentication failed.", ("azure_auth", None)),
        ("  Completed in 21.03 seconds", ("completed", None)),
        ("  Completed the upload", ("other", None)),
        ("", ("other", None)),
    ],
)
def test_parse_line(line, expected):
    assert parse_line(line) == expected


BACKSLASH_CONFIG = (
    "[DIT_DOCUMENT_TYPE]\nuse_dit_for_document_type = 1\ndit_model_path = lib\\model_dit_doctype\n"
    "[SUMMARIZATION_SETTINGS]\nsummary_backend = transformer\nsummary_model_path = lib\\model_summary_large\n"
    "[BUILDING_SETTINGS]\nbuilding_bifurcation_dir = data\\clients\n"
    "[FILE_NAME_EXTRACTION_SETTINGS]\nid_pattern = ^[A-Z]+-\\d+$\n"
)


@pytest.mark.parametrize("posix", [True, False])
def test_run_config_writes_forward_slash_paths_on_linux(tmp_path, posix):
    # learning/16 L10: with "\" in a model path on Linux, DiT silently falls back to contours.
    base = tmp_path / "config.ini"
    base.write_text(BACKSLASH_CONFIG, encoding="utf-8")
    out = write_run_config(base, tmp_path / "r.ini", org_db="uhn", incremental_every=1,
                           sync_queue_dir=tmp_path, posix_paths=posix)
    cp = configparser.ConfigParser(interpolation=None)
    cp.read(out, encoding="utf-8")
    sep = "/" if posix else "\\"
    assert cp["DIT_DOCUMENT_TYPE"]["dit_model_path"] == f"lib{sep}model_dit_doctype"
    assert cp["SUMMARIZATION_SETTINGS"]["summary_model_path"] == f"lib{sep}model_summary_large"
    assert cp["BUILDING_SETTINGS"]["building_bifurcation_dir"] == f"data{sep}clients"
    assert cp["FILE_NAME_EXTRACTION_SETTINGS"]["id_pattern"] == "^[A-Z]+-\\d+$"  # not a path: untouched


def test_model_folders_reports_what_the_runs_will_load(tmp_path):
    from edde_server.runconfig import model_folders

    (tmp_path / "config.ini").write_text(BACKSLASH_CONFIG, encoding="utf-8")
    (tmp_path / "lib" / "model_dit_doctype").mkdir(parents=True)
    found = model_folders(tmp_path / "config.ini", tmp_path, posix_paths=True)
    assert found == {
        "dit_model_path": {"path": "lib/model_dit_doctype", "found": True},
        "summary_model_path": {"path": "lib/model_summary_large", "found": False},
    }


def test_model_folders_skips_models_the_config_turns_off(tmp_path):
    from edde_server.runconfig import model_folders

    (tmp_path / "config.ini").write_text(
        "[DIT_DOCUMENT_TYPE]\nuse_dit_for_document_type = 0\ndit_model_path = nowhere\n"
        "[SUMMARIZATION_SETTINGS]\nsummary_backend = none\nsummary_model_path = nowhere\n",
        encoding="utf-8",
    )
    assert model_folders(tmp_path / "config.ini", tmp_path, posix_paths=True) == {}


def test_run_config_keeps_the_model3d_switch(tmp_path):
    # [MODEL3D] in the server's config.ini reaches each wave's own config.ini (edde_server_entry reads it there)
    base = tmp_path / "config.ini"
    base.write_text("[PIPELINE_SETTINGS]\nazure_tier = F0\n\n[MODEL3D]\nenabled = 1\nmax_minutes_per_run = 20\n")
    out = write_run_config(base, tmp_path / "run" / "config.ini", org_db="x", incremental_every=1,
                           sync_queue_dir=tmp_path / "q", posix_paths=False)
    from model3d.pipeline import read_settings
    s = read_settings(str(out))
    assert s.enabled is True and s.max_minutes_per_run == 20
