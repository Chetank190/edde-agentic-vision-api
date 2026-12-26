"""
EDDE glue: read the settings the ported engine needs from EDDE's config.ini.

EDDE builds the engine's config dict from explicit settings in
``utils.process_drawing_text``. The keys below arrived with the standalone
engine sync and are passed through ``config_overrides`` instead, so a future
key needs one line here rather than a new keyword argument.

Every function here returns what it could read and never raises: a missing
or unreadable file means "use the engine defaults".
"""
from __future__ import annotations

import configparser
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

_logger = logging.getLogger(__name__)

DISCIPLINE_SECTION = "TRANSFORMER_EXTRACTION_SETTINGS"
FALLBACK_SECTION = "SUBDISCIPLINE_FALLBACKS"
BUILDING_SECTION = "BUILDING_SETTINGS"
SEAL_KEY_OPTION = "bifurcation_seal_key"
SEAL_KEY_ENV = "BUILDING_BIFURCATION_SEAL_KEY"

_INT_KEYS = (
    "discipline_no_ocr_priority_last_resort",
    "discipline_ocr_only_subs_max",
    "discipline_tbd_tie_break_secondary",
)
_FLOAT_KEYS = ("discipline_ocr_min_informative_ratio",)


def _read(config_path) -> configparser.ConfigParser | None:
    # No interpolation: a '%' in a value (25%, %LOCALAPPDATA%) must not raise.
    parser = configparser.ConfigParser(interpolation=None)
    try:
        if not parser.read(Path(config_path), encoding="utf-8"):
            return None
    except (OSError, configparser.Error) as exc:
        _logger.warning("config.ini unreadable at %s (%s)", config_path, exc)
        return None
    return parser


def _fallbacks(parser: configparser.ConfigParser) -> Dict[str, Tuple[str, ...]]:
    out: Dict[str, Tuple[str, ...]] = {}
    for name, raw in parser.items(FALLBACK_SECTION, raw=True):
        if name in parser.defaults():
            continue
        targets = tuple(part.strip().lower() for part in str(raw).split(",") if part.strip())
        if name.strip() and targets:
            out[name.strip().lower()] = targets
    return out


def load_classifier_overrides(config_path) -> dict:
    """
    Return the engine settings EDDE threads through ``config_overrides``.

    Only keys present (and parseable) in config.ini are returned, typed.
    ``discipline_subdiscipline_fallbacks`` is ``{sub: (fallback, ...)}``,
    lower-cased, from the ``[SUBDISCIPLINE_FALLBACKS]`` section.
    """
    parser = _read(config_path)
    if parser is None:
        return {}
    overrides: dict = {}
    if parser.has_section(DISCIPLINE_SECTION):
        section = parser[DISCIPLINE_SECTION]
        for key in _INT_KEYS:
            if key in section:
                try:
                    overrides[key] = int(str(section.get(key)).strip())
                except (ValueError, configparser.Error):
                    _logger.warning("config.ini %s = %r is not an integer; ignored", key, section.get(key))
        for key in _FLOAT_KEYS:
            if key in section:
                try:
                    overrides[key] = float(str(section.get(key)).strip())
                except (ValueError, configparser.Error):
                    _logger.warning("config.ini %s = %r is not a number; ignored", key, section.get(key))
    if parser.has_section(FALLBACK_SECTION):
        overrides["discipline_subdiscipline_fallbacks"] = _fallbacks(parser)
    return overrides


@dataclass(frozen=True)
class BifurcationSettings:
    """Where client short-name documents live and the key that opens them."""

    directory: Path
    seal_key: Optional[str]


def _env_file_value(name: str) -> Optional[str]:
    """Read ``name`` from the app's .env without changing os.environ."""
    try:
        from dotenv import dotenv_values
    except ImportError:
        return None
    from ._paths import app_root

    try:
        value = dotenv_values(app_root() / ".env").get(name)
    except OSError:
        return None
    return str(value).strip() if value else None


def load_bifurcation_settings(config_path) -> BifurcationSettings:
    """
    Folder: ``building_bifurcation_dir`` (blank = ``<app_root>/building_bifurcation``).
    Key: ``[BUILDING_SETTINGS] bifurcation_seal_key``, else the
    ``BUILDING_BIFURCATION_SEAL_KEY`` environment variable, else the same name
    in ``.env``, else None (client documents are then skipped).
    """
    from ._paths import app_root

    parser = _read(config_path)
    raw_dir = ""
    key = ""
    if parser is not None:
        raw_dir = parser.get(DISCIPLINE_SECTION, "building_bifurcation_dir", fallback="").strip()
        key = parser.get(BUILDING_SECTION, SEAL_KEY_OPTION, fallback="").strip()
    directory = Path(os.path.expandvars(raw_dir)) if raw_dir else app_root() / "building_bifurcation"
    if not key:
        key = (os.environ.get(SEAL_KEY_ENV) or "").strip()
    if not key:
        key = _env_file_value(SEAL_KEY_ENV) or ""
    return BifurcationSettings(directory=directory, seal_key=key or None)


def _safe_settings(loader, config_path) -> dict:
    """Run a model_config loader; on a config it cannot parse, use its defaults."""
    try:
        return loader(config_path)
    except Exception as exc:  # noqa: BLE001 - settings must never stop a run
        _logger.warning(
            "config.ini unreadable for %s (%s); using defaults", loader.__name__, exc
        )
        return loader(Path(os.devnull))


def safe_model_settings(config_path) -> dict:
    """``model_config.load_model_settings`` that never raises."""
    from .model_config import load_model_settings

    return _safe_settings(load_model_settings, config_path)


def safe_building_settings(config_path) -> dict:
    """``model_config.load_building_settings`` that never raises."""
    from .model_config import load_building_settings

    return _safe_settings(load_building_settings, config_path)
