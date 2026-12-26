"""GET / reports the model folders the runs will load (edde_server.runconfig.model_folders). edde_server_entry.py
loads neither of edde-api's two (the DiT document-type model, the transformer summary model): vision gives the
document type and the Summary. Their settings were deleted from config.ini on 2026-12-24, and a config without
them must not report a missing folder (it did: edde-api's script defaulted to the transformer summary)."""
from pathlib import Path

from edde_server.runconfig import model_folders

ROOT = Path(__file__).resolve().parents[1]


def test_a_config_without_the_two_settings_asks_for_no_model_folder(tmp_path):
    (tmp_path / "config.ini").write_text("[TRANSFORMER_EXTRACTION_SETTINGS]\norg_db =\n", encoding="utf-8")
    assert model_folders(tmp_path / "config.ini", tmp_path, posix_paths=True) == {}


def test_the_shipped_configs_ask_for_no_model_folder():
    names = ["config.example.ini"] + (["config.ini"] if (ROOT / "config.ini").is_file() else [])
    for name in names:
        assert model_folders(ROOT / name, ROOT) == {}, name
