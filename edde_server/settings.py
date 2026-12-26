"""Server settings: [EDDE_SERVER] in config.ini, overridden by environment variables."""
from __future__ import annotations

import configparser
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

ACCEPTED_EXTENSIONS = (".tif", ".tiff", ".jpg", ".jpeg", ".pdf")
SECTION = "EDDE_SERVER"
SCRIPT_NAME = "edde_server_entry.py"
# EDDE's Drawing/Manual path rule searches the path below the app root for these
# words (utils.doc_type_path_text), so the server's own folders must not hold them.
FORBIDDEN_PATH_WORDS = ("drawing", "manual")


@dataclass(frozen=True)
class ServerSettings:
    app_root: Path
    jobs_root: Path
    python_exe: str
    script_path: Path
    base_config: Path
    api_token: Optional[str] = None
    orientation_jobs_dir: Optional[Path] = None
    wave_size: int = 25
    wave_max_wait_s: float = 60
    max_attempts: int = 2
    # Longest silence a run may have (no output line, no new row, no new log line)
    # before it is stopped. A run's total limit is this times the files in its wave,
    # and never less than solo_timeout_s.
    per_drawing_timeout_s: float = 600
    # Silence limit and total limit for a drawing that stopped a run and is tried once
    # more, alone.
    solo_timeout_s: float = 1800
    ttl_days: int = 30
    max_file_mb: int = 500
    min_free_mb: int = 2048
    sync_interval_s: float = 900
    azure_pause_s: float = 900


_INT_FIELDS = ("wave_size", "max_attempts", "ttl_days", "max_file_mb", "min_free_mb")
_FLOAT_FIELDS = (
    "wave_max_wait_s", "per_drawing_timeout_s", "solo_timeout_s", "sync_interval_s", "azure_pause_s",
)


def _section(app_root: Path) -> Mapping[str, str]:
    cp = configparser.ConfigParser(interpolation=None)
    try:
        cp.read(app_root / "config.ini", encoding="utf-8")
    except (configparser.Error, OSError):
        return {}
    return dict(cp[SECTION]) if cp.has_section(SECTION) else {}


def _under(app_root: Path, raw: str) -> Path:
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else app_root / path).resolve()


def _check_jobs_root(app_root: Path, jobs_root: Path) -> None:
    root = app_root.resolve()
    try:
        rel = jobs_root.relative_to(root)
    except ValueError:
        raise ValueError(f"jobs_root {jobs_root} must be inside the app root {root}") from None
    if not rel.parts:
        raise ValueError("jobs_root must be a folder below the app root, not the app root")
    for part in rel.parts:
        if any(word in part.lower() for word in FORBIDDEN_PATH_WORDS):
            raise ValueError(
                f"jobs_root folder {part!r} contains 'drawing' or 'manual'; EDDE's "
                "path keyword rule would read it as the document type"
            )


def load_settings(
    app_root: Optional[Path] = None, environ: Mapping[str, str] = os.environ
) -> ServerSettings:
    app_root = Path(app_root) if app_root else Path(__file__).resolve().parent.parent
    ini = _section(app_root)

    def pick(key: str, env: Optional[str] = None) -> str:
        if env and str(environ.get(env, "")).strip():
            return str(environ[env]).strip()
        return str(ini.get(key, "") or "").strip()

    jobs_root = _under(app_root, pick("jobs_root", "EDDE_JOBS_ROOT") or "edde_jobs")
    _check_jobs_root(app_root, jobs_root)
    script = pick("script_path", "EDDE_SERVER_SCRIPT")
    orientation = pick("orientation_jobs_dir", "EDDE_ORIENTATION_JOBS_DIR")
    numbers = {}
    for key in _INT_FIELDS + _FLOAT_FIELDS:
        raw = pick(key)
        if raw:
            numbers[key] = int(raw) if key in _INT_FIELDS else float(raw)
    return ServerSettings(
        app_root=app_root,
        jobs_root=jobs_root,
        python_exe=pick("python_exe", "EDDE_SERVER_PYTHON") or sys.executable,
        script_path=_under(app_root, script) if script else app_root / SCRIPT_NAME,
        base_config=app_root / "config.ini",
        api_token=pick("api_token", "EDDE_API_TOKEN") or None,
        orientation_jobs_dir=Path(orientation) if orientation else None,
        **numbers,
    )


def resized_dir_for(settings: ServerSettings, batch_id: str) -> Path:
    """Where EDDE keeps a batch's working copies (utils.resized_path_for, relative input)."""
    root = settings.app_root.resolve()
    return root / "resized_images" / settings.jobs_root.relative_to(root) / batch_id
