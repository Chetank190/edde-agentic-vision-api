# Ported from edde-api tests/test_cloud_sync_config.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Unit tests for cloud_sync config resolution and queue base paths."""
from __future__ import annotations

from pathlib import Path

import pytest

from cloud_sync.config import (
    CloudSyncConfigError,
    load_cloud_sync_config,
    resolve_config_ini,
    resolved_queue_root,
)


def _write_ini(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


def test_resolve_config_ini_prefers_explicit_path(tmp_path: Path) -> None:
    explicit = tmp_path / "custom.ini"
    explicit.write_text("[CLOUD_SYNC_SETTINGS]\nenable_cloud_sync = 0\n", encoding="utf-8")
    assert resolve_config_ini(explicit) == explicit.resolve()


def test_resolve_config_ini_prefers_cwd_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    cwd_ini = tmp_path / "config.ini"
    cwd_ini.write_text("[DEFAULT]\nx=1\n", encoding="utf-8")
    assert resolve_config_ini() == cwd_ini.resolve()


def test_load_enabled_when_path_passed(tmp_path: Path) -> None:
    ini = _write_ini(
        tmp_path / "config.ini",
        """
[CLOUD_SYNC_SETTINGS]
enable_cloud_sync = 1
node_id = server-04
authorization_header = Bearer test-token-abc
cloud_sync_api_url = https://example.invalid
collections_to_sync = ocr_data,final_output
""",
    )
    cfg = load_cloud_sync_config(ini)
    assert cfg.enabled is True
    assert cfg.node_id == "server-04"
    assert cfg.api_token == "test-token-abc"
    assert cfg.config_dir == str(ini.parent.resolve())
    assert resolved_queue_root(cfg) == (ini.parent / "sync_queue").resolve()


def test_load_disabled_when_section_missing(tmp_path: Path) -> None:
    ini = _write_ini(tmp_path / "config.ini", "[DEFAULT]\ncheck_subdirectory = 1\n")
    cfg = load_cloud_sync_config(ini)
    assert cfg.enabled is False


def test_load_disabled_when_enable_off(tmp_path: Path) -> None:
    ini = _write_ini(
        tmp_path / "config.ini",
        """
[CLOUD_SYNC_SETTINGS]
enable_cloud_sync = 0
node_id = server-04
authorization_header = Bearer test-token
""",
    )
    cfg = load_cloud_sync_config(ini)
    assert cfg.enabled is False


def test_load_raises_when_enabled_without_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("cloud_sync.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("CLOUD_SYNC_API_TOKEN", raising=False)
    ini = _write_ini(
        tmp_path / "config.ini",
        """
[CLOUD_SYNC_SETTINGS]
enable_cloud_sync = 1
node_id = server-04
authorization_header =
""",
    )
    with pytest.raises(CloudSyncConfigError, match="token"):
        load_cloud_sync_config(ini)


def test_relative_sync_queue_dir_resolves_under_config_dir(tmp_path: Path) -> None:
    ini = _write_ini(
        tmp_path / "config.ini",
        """
[CLOUD_SYNC_SETTINGS]
enable_cloud_sync = 1
node_id = server-04
authorization_header = Bearer test-token
sync_queue_dir = data
""",
    )
    cfg = load_cloud_sync_config(ini)
    assert resolved_queue_root(cfg) == (tmp_path / "data" / "sync_queue").resolve()


LIVE_API_HOST = "https://baseline-cad-api-ii66z.ondigitalocean.app"


def test_default_cloud_sync_url_is_live_host() -> None:
    from cloud_sync.config import DEFAULT_CLOUD_SYNC_API_URL

    assert DEFAULT_CLOUD_SYNC_API_URL == LIVE_API_HOST


def test_example_ini_uses_live_host_only() -> None:
    text = (Path(__file__).resolve().parents[1] / "config.example.ini").read_text(
        encoding="utf-8"
    )
    assert "2p9kd" not in text
    assert f"base_url = {LIVE_API_HOST}/" in text
    assert f"cloud_sync_api_url = {LIVE_API_HOST}" in text
