"""Read model-classification settings from config.ini."""
from __future__ import annotations

import configparser
import logging
from pathlib import Path
from typing import Optional

from ._paths import resource_path

logger = logging.getLogger(__name__)

SECTION = "TRANSFORMER_EXTRACTION_SETTINGS"
LLM_SECTION = "LLM_API"
# Keys an older config.ini may still carry. Read and ignored: buildings and
# zones are written only on text evidence since 2026-09-16, so neither a
# rescue nor a corroboration switch has anything left to decide.
RETIRED_BUILDING_KEYS = (
    "building_bifurcation_rescue_trained",
    "building_zone_require_corroboration",
)
DEFAULT_THRESHOLD = 0.60
# Benchmark winner goes here. Qwen3-4B-Instruct-2507 is the first choice on a
# CPU box; Qwen2.5-7B-Instruct is the model it is measured against. The service
# owns the actual file path -- this is the name the client asks for.
DEFAULT_LLM_MODEL = "qwen3-4b-instruct-2507-q4_k_m"
DEFAULT_LLM_TIMEOUT_SECONDS = 20.0
# Building is gated harder than discipline on purpose: at 0.60 the building
# head is right about 65% of the time, at 0.80 about 74%. See
# building_classify for the full measurement.
DEFAULT_BUILDING_THRESHOLD = 0.80


def _read_parser(config_path: Optional[Path]) -> Optional[configparser.ConfigParser]:
    """Return a parser positioned on config.ini, or None when unreadable."""
    path = Path(config_path) if config_path else Path(resource_path("config.ini"))
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return None
    if not parser.has_section(SECTION):
        return None
    return parser


def _read_section(
    config_path: Optional[Path], section: str
) -> Optional[configparser.ConfigParser]:
    """Like _read_parser, but for any section name."""
    path = Path(config_path) if config_path else Path(resource_path("config.ini"))
    parser = configparser.ConfigParser()
    try:
        parser.read(path, encoding="utf-8")
    except (OSError, configparser.Error):
        return None
    return parser if parser.has_section(section) else None


def _flag(parser: configparser.ConfigParser, key: str, default: bool) -> bool:
    raw = parser.get(SECTION, key, fallback="").strip().lower()
    return raw not in {"0", "false", "no"} if raw else default


def _section_flag(
    parser: configparser.ConfigParser, section: str, key: str, default: bool
) -> bool:
    raw = parser.get(section, key, fallback="").strip().lower()
    return raw not in {"0", "false", "no"} if raw else default


def _threshold(
    parser: configparser.ConfigParser, key: str, default: float
) -> float:
    raw = parser.get(SECTION, key, fallback="").strip()
    if not raw:
        return default
    try:
        return min(1.0, max(0.0, float(raw)))
    except ValueError:
        logger.warning("Invalid %s=%r; using %.2f", key, raw, default)
        return default


def _optional_threshold(
    parser: configparser.ConfigParser, key: str
) -> Optional[float]:
    """Return the configured threshold, or None for ``auto``/blank/invalid."""
    raw = parser.get(SECTION, key, fallback="").strip()
    if not raw or raw.lower() == "auto":
        return None
    try:
        return min(1.0, max(0.0, float(raw)))
    except ValueError:
        logger.warning("Invalid %s=%r; using the per-organization thresholds", key, raw)
        return None


def _int_setting(parser, key: str, default: int, minimum: int = 0) -> int:
    raw = parser.get(SECTION, key, fallback="").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        logger.warning("Invalid %s=%r; using %d", key, raw, default)
        return default


def _float_setting(parser, key: str, default: float) -> float:
    """Unclamped float, unlike _threshold: a margin is not a probability."""
    raw = parser.get(SECTION, key, fallback="").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using %.2f", key, raw, default)
        return default


def _optional_float_setting(parser, key: str) -> Optional[float]:
    """
    Unclamped float, or None for blank/``auto``.

    Mirrors _optional_threshold. The distinction matters: 0.0 is a meaningful
    value here ("no floor"), so it cannot double as "nothing configured".
    """
    raw = parser.get(SECTION, key, fallback="").strip()
    if not raw or raw.lower() == "auto":
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("Invalid %s=%r; using the per-organization value", key, raw)
        return None


def _list_setting(parser, key: str) -> list:
    """Comma-separated values, blanks dropped."""
    raw = parser.get(SECTION, key, fallback="")
    return [part.strip() for part in raw.split(",") if part.strip()]


def load_model_settings(config_path: Optional[Path] = None) -> dict:
    """Return {enabled, threshold}, defaulting safely."""
    settings = {"enabled": True, "threshold": DEFAULT_THRESHOLD}
    parser = _read_parser(config_path)
    if parser is None:
        return settings
    settings["enabled"] = _flag(parser, "model_classification_enabled", True)
    settings["threshold"] = _threshold(
        parser, "model_confidence_threshold", DEFAULT_THRESHOLD
    )
    return settings


def load_building_settings(config_path: Optional[Path] = None) -> dict:
    """
    Return {enabled, threshold} for building/zone classification.

    ``threshold`` is None when the setting is ``auto`` (the default), meaning
    each organization uses the threshold measured for it during training. A
    number overrides that for every organization.

    ``zero_shot`` allows the taxonomy fallback for organizations that have no
    trained head at all.

    ``bifurcation`` reads the client's own building document, which adds
    aliases the API taxonomy does not carry. Buildings and zones are written
    only when the row's text names them, so the retired rescue and
    corroboration switches (``RETIRED_BUILDING_KEYS``) are ignored.
    """
    settings = {
        "enabled": True,
        "threshold": None,
        "zero_shot": True,
        "bifurcation": True,
        "bifurcation_capture": False,
        "ranker": True,
        "ranker_threshold": 0.5,
        "extra_placeholders": [],
        "match_min_chars": 8,
        "alias_min_chars": 2,
        "zone_min_chars": 4,
        "max_zones": 6,
        # None = "use whatever the artifact measured for this org". A number
        # is a real override, including 0.0 meaning "no floor at all".
        "zone_min_margin": None,
        "ocr_match_min_chars": 10,
        "key_plan_enabled": False,
        "key_plan_dir": "",
    }
    parser = _read_parser(config_path)
    if parser is None:
        return settings
    settings["enabled"] = _flag(parser, "building_classification_enabled", True)
    settings["threshold"] = _optional_threshold(
        parser, "building_confidence_threshold"
    )
    settings["zero_shot"] = _flag(parser, "building_zero_shot_enabled", True)
    settings["bifurcation"] = _flag(parser, "building_bifurcation_enabled", True)
    for key in RETIRED_BUILDING_KEYS:
        if parser.has_option(SECTION, key):
            logger.info(
                "config.ini key %s is retired and ignored: buildings and zones "
                "are written only on text evidence",
                key,
            )
    # Off by default: it appends to the training corpus on the strength of an
    # unverified match, so turning it on should follow reviewing a run.
    settings["bifurcation_capture"] = _flag(
        parser, "building_bifurcation_capture", False
    )
    # Seed the Building Bifurcation form from the organization's own /taxonomy
    # so a client edits their real structure instead of typing it from nothing.
    # On by default; the only reason to turn it off is a site with no route to
    # the API, where the fetch would just fail quietly on every open.
    settings["bifurcation_prefill"] = _flag(
        parser, "building_bifurcation_prefill", True
    )
    # The learned candidate ranker. Only ever consulted for an organization with
    # no trained head, and only when lib/building_ranker.joblib exists -- so the
    # default is harmless on an install that has no ranker artifact.
    settings["ranker"] = _flag(parser, "building_ranker_enabled", True)
    settings["ranker_threshold"] = _threshold(
        parser, "building_ranker_threshold", 0.5
    )
    # Organization-specific values filed in the building field that are not
    # buildings. The built-in list cannot cover these -- they are whatever a
    # given client happens to use.
    settings["extra_placeholders"] = _list_setting(
        parser, "building_placeholder_values"
    )
    # Matching sensitivity for the cold-start path.
    settings["match_min_chars"] = _int_setting(
        parser, "building_match_min_chars", 8, minimum=1
    )
    settings["alias_min_chars"] = _int_setting(
        parser, "building_alias_min_chars", 2, minimum=1
    )
    settings["zone_min_chars"] = _int_setting(
        parser, "building_zone_min_chars", 4, minimum=1
    )
    settings["max_zones"] = _int_setting(
        parser, "building_max_zones", 6, minimum=1
    )
    # Minimum one-vs-rest margin a zone must clear. 0.0 is the bare decision
    # boundary and exactly what shipped before this key existed, so an upgrade
    # changes nothing until somebody sets it. A float, and legitimately
    # negative if an operator wants to widen coverage.
    settings["zone_min_margin"] = _optional_float_setting(
        parser, "building_zone_min_margin"
    )
    # Floor for names matched inside OCR text. Stricter than the base floor
    # because OCR is a far bigger haystack, but not by as much as it was: 14
    # excluded real buildings ("Mount Sinai", "Foundation") that the sheets name.
    settings["ocr_match_min_chars"] = _int_setting(
        parser, "building_ocr_match_min_chars", 10, minimum=1
    )
    # Read the Zone off the drawing's key plan when the PDF can be found.
    # Off by default: it needs PyMuPDF and a folder of drawings, and neither
    # is guaranteed on a client machine.
    settings["key_plan_enabled"] = _flag(parser, "building_key_plan_enabled", False)
    settings["key_plan_dir"] = parser.get(
        SECTION, "building_key_plan_dir", fallback=""
    ).strip()
    return settings


def load_llm_settings(config_path: Optional[Path] = None) -> dict:
    """
    Return the ``[LLM_API]`` settings, defaulting to fully off.

    Every field has a default that means "behave exactly as the app did before
    the LLM existed", so a missing section, an unreadable file and an
    explicitly disabled one all produce the same dict.

    ``enabled`` is the master switch AND folds in whether the service is
    configured at all: a blank ``base_url`` disables it. That is deliberate --
    it makes "nobody set this up" indistinguishable from "somebody turned it
    off", so there is exactly one disabled path to reason about and test.

    The three feature flags are each additionally gated by ``enabled``, so
    turning the master switch off cannot leave a feature half-live.
    """
    settings = {
        "enabled": False,
        "base_url": "",
        "authorization_header": "",
        "timeout_seconds": DEFAULT_LLM_TIMEOUT_SECONDS,
        "model": DEFAULT_LLM_MODEL,
        "normalize_enabled": False,
        "summary_enabled": False,
        "extract_enabled": False,
    }
    parser = _read_section(config_path, LLM_SECTION)
    if parser is None:
        return settings

    base_url = parser.get(LLM_SECTION, "base_url", fallback="").strip().rstrip("/")
    # A placeholder left in the example config is not a configured service.
    if base_url.startswith("<") or base_url.endswith(">"):
        base_url = ""
    settings["base_url"] = base_url

    auth = parser.get(LLM_SECTION, "authorization_header", fallback="").strip()
    if "<" not in auth:
        settings["authorization_header"] = auth

    raw_timeout = parser.get(LLM_SECTION, "timeout_seconds", fallback="").strip()
    if raw_timeout:
        try:
            # Floored at 1s and capped at 120s: this timeout is the only thing
            # bounding how long a run can stall on a wedged service.
            settings["timeout_seconds"] = min(120.0, max(1.0, float(raw_timeout)))
        except ValueError:
            logger.warning(
                "Invalid LLM_API.timeout_seconds=%r; using %.1fs",
                raw_timeout,
                DEFAULT_LLM_TIMEOUT_SECONDS,
            )

    model = parser.get(LLM_SECTION, "model", fallback="").strip()
    if model:
        settings["model"] = model

    enabled = _section_flag(parser, LLM_SECTION, "enabled", False) and bool(base_url)
    settings["enabled"] = enabled
    for key, option in (
        ("normalize_enabled", "llm_normalize_enabled"),
        ("summary_enabled", "llm_summary_enabled"),
        ("extract_enabled", "llm_extract_enabled"),
    ):
        settings[key] = enabled and _section_flag(
            parser, LLM_SECTION, option, False
        )
    return settings
