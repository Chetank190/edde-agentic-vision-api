"""scripts/port_edde.py: the one-time copy of edde-api's server and the EDDE modules vision calls."""
import os
import sys

import pytest

import config

sys.path.insert(0, os.path.join(config.VISION_ROOT, "scripts"))
import port_edde  # noqa: E402


def test_module_imports_of_edde_apis_engine_become_vision_engine():
    src = ("from discipline_engine import edde_authors, org_locations_fetch\n"
           "from discipline_engine.edde_org import org_location_names, plan_subdir_orgs\n"
           "def f():\n"
           "    from discipline_engine.edde_building import _norm, canonical_site\n"
           "    from discipline_engine._paths import resource_path\n"
           "    import discipline_engine.org_metadata_api as api\n")
    assert port_edde.rewrite_module(src) == (
        "from vision_engine import edde_authors, org_locations_fetch\n"
        "from vision_engine.edde_org import org_location_names, plan_subdir_orgs\n"
        "def f():\n"
        "    from vision_engine.edde_building import _norm, canonical_site\n"
        "    from vision_engine._paths import resource_path\n"
        "    import vision_engine.org_metadata_api as api\n")


def test_module_rewrite_leaves_other_imports_alone():
    src = "from document_number_check import phrase_in_text\nimport field_corrections as fc\nfrom .rows import x\n"
    assert port_edde.rewrite_module(src) == src


def test_test_rewrite_also_moves_monkeypatch_targets():
    src = 'monkeypatch.setattr("discipline_engine.edde_org.fetch", fake)\nfrom discipline_engine import x\n'
    assert port_edde.rewrite_test(src) == ('monkeypatch.setattr("vision_engine.edde_org.fetch", fake)\n'
                                           'from vision_engine import x\n')


def test_refuses_to_run_without_an_explicit_source(capsys):
    with pytest.raises(SystemExit):
        port_edde.main([])
    assert "--source" in capsys.readouterr().err


def test_refuses_a_source_that_is_not_edde_api(tmp_path, capsys):
    with pytest.raises(SystemExit):
        port_edde.main(["--source", str(tmp_path), "--dest", str(tmp_path / "out")])
    assert "not edde-api" in capsys.readouterr().err


def test_copy_prints_what_it_copies_and_rewrites(tmp_path, capsys):
    src = tmp_path / "src" / "edde_server" / "org_check.py"
    src.parent.mkdir(parents=True)
    src.write_text("from discipline_engine.edde_org import plan_subdir_orgs\n", encoding="utf-8")
    dst = tmp_path / "dst" / "edde_server" / "org_check.py"
    entry = port_edde.copy_file(str(src), str(dst), port_edde.rewrite_module, dry_run=False)
    assert dst.read_text(encoding="utf-8") == "from vision_engine.edde_org import plan_subdir_orgs\n"
    assert entry["action"] == "copied"
    assert str(src) in capsys.readouterr().out


def test_dry_run_writes_nothing(tmp_path, capsys):
    src = tmp_path / "a.py"
    src.write_text("x = 1\n", encoding="utf-8")
    dst = tmp_path / "out" / "a.py"
    entry = port_edde.copy_file(str(src), str(dst), port_edde.rewrite_module, dry_run=True)
    assert not dst.exists() and entry["action"] == "would copy"
    assert "would copy" in capsys.readouterr().out


def test_a_vision_changed_file_is_never_overwritten(tmp_path, capsys):
    src = tmp_path / "settings.py"
    src.write_text("EDDE = 1\n", encoding="utf-8")
    dst = tmp_path / "out" / "settings.py"
    dst.parent.mkdir()
    dst.write_text("VISION = 1\n", encoding="utf-8")
    entry = port_edde.copy_file(str(src), str(dst), port_edde.rewrite_module, dry_run=False, keep_existing=True)
    assert dst.read_text(encoding="utf-8") == "VISION = 1\n" and entry["action"] == "kept (vision change)"


def test_an_uncommitted_change_is_told_formatting_or_code():
    head = 'def f(a):\n    """Why."""\n    return a and (b or c)\n'
    reformatted = 'def f(a):\n    """Why.\n    """\n\n    return (\n        a and (b or c)\n    )\n'
    changed = 'def f(a):\n    """Why."""\n    return a or (b or c)\n'
    assert port_edde.change_kind(head, reformatted) == "formatting only (same code)"
    assert port_edde.change_kind(head, changed) == "code change"


def test_data_copy_never_overwrites_a_different_local_file(tmp_path, capsys):
    src = tmp_path / "config.ini"
    src.write_text("[A]\nx = 1\n", encoding="utf-8")
    dst = tmp_path / "out" / "config.ini"
    dst.parent.mkdir()
    dst.write_text("[A]\nx = 2\n", encoding="utf-8")
    entry = port_edde.copy_data(str(src), str(dst), dry_run=False)
    assert dst.read_text(encoding="utf-8") == "[A]\nx = 2\n" and entry["action"] == "kept (local file differs)"
