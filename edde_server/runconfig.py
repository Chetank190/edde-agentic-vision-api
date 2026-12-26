"""Per-run config.ini for one EDDE wave (learning/16 §5.4)."""
from __future__ import annotations

import configparser
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

# Below this many rows the combined workbook is small, so saving after every
# drawing costs well under a second (measured: 20 drawings 0.5 s, 200 -> 10 s,
# 500 -> 28 s per save, learning/16 L5).
ROWS_PER_SAVE_STEP = 100


def incremental_every(rows_done: int, wave_size: int) -> int:
    """incremental_save_every_n_drawings for a wave: 1 while small, then grows."""
    if rows_done < ROWS_PER_SAVE_STEP:
        return 1
    return max(1, min(int(wave_size), math.ceil(rows_done / ROWS_PER_SAVE_STEP)))


def _read_like_the_script(path: Path) -> configparser.ConfigParser:
    # Raw values (no interpolation) and original key case, so the copy reads back
    # exactly as the base file does in the EDDE script's own ConfigParser().
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # type: ignore[assignment]
    try:
        with open(path) as fh:  # the script reads config.ini in the default encoding
            cp.read_file(fh)
    except UnicodeDecodeError:
        cp = configparser.ConfigParser(interpolation=None)
        cp.optionxform = str  # type: ignore[assignment]
        cp.read(path, encoding="utf-8")
    return cp


# Keys whose values are file-system paths. Only these get "\" -> "/" on Linux; other
# values (regex patterns, for one) keep their backslashes.
PATH_KEY_SUFFIXES = ("_path", "_dir")
# The models EDDE loads only when the config asks, and only reports in its log file:
# a missing folder silently changes results (DiT -> contour analysis). Key -> (section,
# switch key, values that switch it on, the script's default switch, the script's
# default path) — defaults as in Engineering-Drawing-Data-Extraction.py, but for the summary's switch: this app's
# script (edde_server_entry.py) loads no summary model (vision writes the Summary), so a config without
# summary_backend asks for none. edde-api's script defaulted to "transformer". The two settings were deleted from
# config.ini on 2026-12-24.
_MODEL_FOLDERS = {
    "dit_model_path": ("DIT_DOCUMENT_TYPE", "use_dit_for_document_type", ("1",), "0", "lib/model_dit_doctype"),
    "summary_model_path": ("SUMMARIZATION_SETTINGS", "summary_backend", ("transformer",), "none",
                           "lib\\model_summary_large"),
}


def _is_posix(posix_paths: Optional[bool]) -> bool:
    return os.sep == "/" if posix_paths is None else bool(posix_paths)


def posix_path_values(cp: configparser.ConfigParser) -> List[str]:
    """Rewrite "\\" to "/" in path values (keys ending _path / _dir); return what changed."""
    changed = []
    defaults = cp.defaults()
    for section in [cp.default_section, *cp.sections()]:
        items = defaults.items() if section == cp.default_section else cp.items(section, raw=True)
        for key, value in list(items):
            if section != cp.default_section and key in defaults and defaults[key] == value:
                continue  # inherited from DEFAULT; rewritten there
            if key.lower().endswith(PATH_KEY_SUFFIXES) and "\\" in (value or ""):
                cp[section][key] = value.replace("\\", "/")
                changed.append(f"{section}.{key}")
    return changed


def model_folders(
    base_config: Path, app_root: Path, *, posix_paths: Optional[bool] = None
) -> Dict[str, dict]:
    """The model folders an EDDE run with this config will load: {key: {"path", "found"}}.

    Paths are read as the run config will hold them (forward slashes on Linux) and
    resolved against the app root, the runs' working directory.
    """
    cp = _read_like_the_script(Path(base_config))
    if _is_posix(posix_paths):
        posix_path_values(cp)
    out: Dict[str, dict] = {}
    for key, (section, switch, on_values, switch_default, path_default) in _MODEL_FOLDERS.items():
        values = cp[section] if cp.has_section(section) else {}
        if str(values.get(switch, switch_default) or "").strip().lower() not in on_values:
            continue
        raw = str(values.get(key, path_default) or path_default).strip()
        if _is_posix(posix_paths):
            raw = raw.replace("\\", "/")
        path = Path(raw)
        found = (path if path.is_absolute() else Path(app_root) / path).is_dir()
        out[key] = {"path": raw, "found": found}
    return out


def write_run_config(
    base_config: Path,
    out_path: Path,
    *,
    org_db: Optional[str],
    incremental_every: int,
    sync_queue_dir: Path,
    posix_paths: Optional[bool] = None,
) -> Path:
    """posix_paths: rewrite "\\" path values to "/" (default: when running on Linux)."""
    cp = _read_like_the_script(Path(base_config))
    if _is_posix(posix_paths):
        posix_path_values(cp)
    overrides = {
        "DEFAULT": {"check_subdirectory": "1"},
        "PIPELINE_SETTINGS": {"incremental_save_every_n_drawings": str(int(incremental_every))},
        "TRANSFORMER_EXTRACTION_SETTINGS": {"org_db": org_db or ""},
        # Cloud sync puts its queue beside the config file it read unless this is
        # set (learning/16 L13): keep it in the app root, where the drain looks.
        "CLOUD_SYNC_SETTINGS": {"sync_queue_dir": Path(sync_queue_dir).resolve().as_posix()},
    }
    for section, values in overrides.items():
        if section != "DEFAULT" and not cp.has_section(section):
            cp.add_section(section)
        for key, value in values.items():
            cp[section][key] = value
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as fh:  # same default encoding the script reads with
        cp.write(fh)
    return out_path
