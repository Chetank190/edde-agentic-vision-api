"""edde-agentic-vision-api runs on its own: no edde-api code on the import path, data from this folder.

EDDE's modules that vision calls (field_corrections, document_number_check, pdf_title_block, azure_analyze,
azure_upload), the EDDE server (edde_server/) and its cloud-sync drain (cloud_sync/) were copied once from
edde-api by scripts/port_edde.py (vision_engine/PORTED.md); the models, sealed client files, config.ini and
credentials.json are read from this folder (mounted there in the container).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import config

ROOT = Path(config.VISION_ROOT)

# Everything the service and the command-line runs import, server included.
SERVICE_MODULES = [
    "config", "edde_root", "page_source", "sheet_kind", "edde_server_entry",
    "extract.clean", "extract.classification", "extract.run_extract", "extract.workbooks",
    "field_corrections", "document_number_check", "pdf_title_block", "azure_analyze", "azure_upload",
    "vision_engine.service", "vision_engine.edde_org", "vision_engine.org_metadata_api",
    "edde_server.app", "edde_server.worker", "edde_server.maintenance", "edde_server.org_check",
    "cloud_sync.config", "cloud_sync.sync_runner",
]

_PROBE = r"""
import json, os, sys
root = os.path.normcase(os.path.abspath(sys.argv[1]))
sys.path.insert(0, root)
for name in sys.argv[2:]:
    __import__(name)
env_roots = {os.path.normcase(os.path.abspath(p)) for p in (sys.prefix, sys.base_prefix, sys.exec_prefix)}
outside = []
for name, mod in sorted(sys.modules.items()):
    f = getattr(mod, "__file__", None)
    if not f:
        continue
    f = os.path.normcase(os.path.abspath(f))
    if f.startswith(root + os.sep) or any(f.startswith(r + os.sep) for r in env_roots):
        continue
    outside.append(f"{name}: {f}")
foreign_path = [p for p in sys.path if p and os.path.isfile(os.path.join(p, "field_corrections.py"))
                and os.path.normcase(os.path.abspath(p)) != root]
print(json.dumps({"outside": outside, "foreign_path": foreign_path}))
"""


def test_nothing_is_imported_from_outside_this_folder(tmp_path):
    """Every module the service loads is this folder's own or an installed package's, even when
    EDDE_API_ROOT names an edde-api checkout and the process starts somewhere else."""
    fake_edde = tmp_path / "edde-api"
    fake_edde.mkdir()
    (fake_edde / "field_corrections.py").write_text("raise ImportError('edde-api was imported')\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("AZURE_", "EDDE_"))}
    env["EDDE_API_ROOT"] = str(fake_edde)
    out = subprocess.run([sys.executable, "-c", _PROBE, str(ROOT), *SERVICE_MODULES], cwd=tmp_path, env=env,
                         capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, out.stderr[-3000:]
    found = json.loads(out.stdout.strip().splitlines()[-1])
    assert found == {"outside": [], "foreign_path": []}


def test_config_no_longer_knows_edde_api():
    import edde_root

    assert not hasattr(config, "EDDE_ROOT")
    assert not hasattr(edde_root, "resolve_edde_root")


def test_engine_data_comes_from_this_folder():
    from vision_engine import _paths

    assert Path(_paths.app_root()) == ROOT
    assert Path(_paths.resource_path("config.ini")) == ROOT / "config.ini"
    assert Path(_paths.resource_path("lib", "discipline_model.joblib")) == ROOT / "lib" / "discipline_model.joblib"


def test_cleaning_and_classification_read_this_folders_config_ini():
    from extract import classification, clean

    assert Path(clean.CONFIG_INI) == ROOT / "config.ini"
    assert Path(classification.CONFIG_INI) == ROOT / "config.ini"


def test_docintel_credentials_come_from_this_folder(tmp_path, monkeypatch):
    (tmp_path / "credentials.json").write_text(json.dumps({"ENDPOINT": "https://x", "API_KEY": "k"}))
    monkeypatch.setattr(config, "VISION_ROOT", str(tmp_path))
    assert config.docintel_credentials() == {"ENDPOINT": "https://x", "API_KEY": "k"}


def test_ported_edde_modules_are_this_folders_and_use_vision_engine():
    import azure_analyze
    import document_number_check
    import field_corrections
    import pdf_title_block

    for mod in (field_corrections, document_number_check, pdf_title_block, azure_analyze):
        assert Path(mod.__file__).resolve().parent == ROOT, mod.__file__
    assert field_corrections.edde_authors.__name__ == "vision_engine.edde_authors"
    assert field_corrections.org_locations_fetch.__name__ == "vision_engine.org_locations_fetch"


def test_server_runs_the_vision_entry_by_default(tmp_path):
    """The standalone service has no EDDE pipeline script: with no script configured, a wave runs
    edde_server_entry.py from the app root (the container also sets EDDE_SERVER_SCRIPT to it)."""
    from edde_server.settings import load_settings

    (tmp_path / "config.ini").write_text("[DEFAULT]\nx = 1\n", encoding="utf-8")
    s = load_settings(tmp_path, environ={})
    assert s.script_path == tmp_path / "edde_server_entry.py"


def test_server_app_root_is_this_folder():
    from edde_server.settings import load_settings

    assert load_settings(environ={}).app_root.resolve() == ROOT.resolve()


def test_edde_reference_root_can_be_set_in_dot_env(tmp_path):
    """.env.example lists EDDE_REFERENCE_ROOT: a value from .env (loaded by config) must count, not only the shell's."""
    code = ("import os, sys, dotenv\n"
            f"sys.path.insert(0, {str(ROOT)!r})\n"
            "dotenv.load_dotenv = lambda *a, **k: os.environ.setdefault('EDDE_REFERENCE_ROOT', r'X:\\ref')\n"
            "import config\n"
            "print(config.EDDE_REFERENCE_ROOT)\n")
    env = {k: v for k, v in os.environ.items() if k != "EDDE_REFERENCE_ROOT"}
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().splitlines()[-1] == r"X:\ref"


def test_old_layout_cache_keys_use_the_old_edde_api_path():
    """Runs read while this folder sat in edde-api/edde-vision keyed their Document Intelligence cache on
    that path; the old root is only a name for those keys, nothing is read from it."""
    assert Path(config.LEGACY_EDDE_ROOT) == ROOT.parent / "edde-api"
