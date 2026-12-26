"""
Configuration loading for cloud_sync.

Reads the [CLOUD_SYNC_SETTINGS] section of config.ini. The sync token is
sourced from authorization_header in that section (preferred; config.ini is
gitignored), falling back to CLOUD_SYNC_API_TOKEN in the environment.
"""
from __future__ import annotations

import configparser
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from vision_engine._paths import resource_path

from .collections import DEFAULT_COLLECTIONS_TO_SYNC, SYNCABLE_COLLECTIONS

_logger = logging.getLogger(__name__)

CLOUD_SYNC_SECTION = "CLOUD_SYNC_SETTINGS"
QUEUE_DIRNAME = "sync_queue"

DEFAULT_CLOUD_SYNC_API_URL = "https://baseline-cad-api-ii66z.ondigitalocean.app"
DEFAULT_SYNC_BATCH_SIZE = 1
DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_ATTEMPTS_PER_RUN = 3
DEFAULT_RETRY_BACKOFF_SECONDS = (2.0, 5.0)
DEFAULT_DRAIN_TIME_BUDGET_SECONDS = 120.0


class CloudSyncConfigError(RuntimeError):
    """Raised when enable_cloud_sync=1 but node_id or CLOUD_SYNC_API_TOKEN is missing/blank."""


@dataclass(frozen=True)
class CloudSyncConfig:
    enabled: bool
    node_id: str
    cloud_sync_api_url: str
    collections_to_sync: list[str]
    sync_batch_size: int
    api_token: str
    request_timeout_seconds: float
    config_dir: str
    sync_queue_dir: str
    max_attempts_per_run: int = DEFAULT_MAX_ATTEMPTS_PER_RUN
    retry_backoff_seconds: tuple[float, ...] = DEFAULT_RETRY_BACKOFF_SECONDS
    drain_time_budget_seconds: float = DEFAULT_DRAIN_TIME_BUDGET_SECONDS


def resolve_config_ini(config_path: str | Path | None = None) -> Path:
    """
    Resolve which config.ini cloud sync (and EDDE) should use.

    Preference: explicit path → EDDE_CONFIG_INI (set by EDDE server runs) →
    cwd/config.ini if it exists → resource_path (repo root / next to frozen exe).
    """
    if config_path is not None:
        return Path(config_path).expanduser().resolve()
    env_path = os.environ.get("EDDE_CONFIG_INI", "").strip()
    if env_path:
        return Path(env_path).expanduser().resolve()
    cwd_candidate = Path.cwd() / "config.ini"
    if cwd_candidate.is_file():
        return cwd_candidate.resolve()
    return Path(resource_path("config.ini")).resolve()


def _config_path(config_path: str | Path | None = None) -> Path:
    return resolve_config_ini(config_path)


def _parse_bool(raw: str, default: bool = False) -> bool:
    raw = raw.strip()
    if not raw:
        return default
    try:
        return bool(int(raw))
    except ValueError:
        return raw.lower() in {"true", "yes", "on"}


def _parse_collections_to_sync(raw: str) -> list[str]:
    names = [item.strip() for item in raw.split(",") if item.strip()]
    valid: list[str] = []
    for name in names:
        if name in SYNCABLE_COLLECTIONS:
            valid.append(name)
        else:
            _logger.warning(
                "cloud_sync | ignoring unknown collection in collections_to_sync: %r", name
            )
    return valid


def resolved_queue_root(cfg: CloudSyncConfig) -> Path:
    """Directory that will contain collection subfolders (…/sync_queue)."""
    if cfg.sync_queue_dir:
        base = Path(cfg.sync_queue_dir)
        if not base.is_absolute():
            base = Path(cfg.config_dir) / base
        base = base.resolve()
    else:
        base = Path(cfg.config_dir).resolve()
    return base / QUEUE_DIRNAME


def _disabled(config_dir: str) -> CloudSyncConfig:
    return CloudSyncConfig(
        enabled=False,
        node_id="",
        cloud_sync_api_url=DEFAULT_CLOUD_SYNC_API_URL,
        collections_to_sync=list(DEFAULT_COLLECTIONS_TO_SYNC),
        sync_batch_size=DEFAULT_SYNC_BATCH_SIZE,
        api_token="",
        request_timeout_seconds=DEFAULT_REQUEST_TIMEOUT_SECONDS,
        config_dir=config_dir,
        sync_queue_dir="",
        max_attempts_per_run=DEFAULT_MAX_ATTEMPTS_PER_RUN,
        retry_backoff_seconds=DEFAULT_RETRY_BACKOFF_SECONDS,
        drain_time_budget_seconds=DEFAULT_DRAIN_TIME_BUDGET_SECONDS,
    )


def load_cloud_sync_config(config_path: str | Path | None = None) -> CloudSyncConfig:
    path = _config_path(config_path)
    config_dir = str(path.parent)
    path_exists = path.is_file()
    _logger.info(
        "cloud_sync | loading config | path=%s exists=%s",
        path,
        path_exists,
    )

    cp = configparser.ConfigParser()
    if path_exists:
        cp.read(path, encoding="utf-8")
    else:
        _logger.warning(
            "cloud_sync | config file missing | path=%s | reason=config_file_missing",
            path,
        )
        return _disabled(config_dir)

    load_dotenv(override=False)

    section = CLOUD_SYNC_SECTION
    if not cp.has_section(section):
        _logger.info(
            "cloud_sync | disabled | config=%s | reason=section_missing | section=%s",
            path,
            section,
        )
        return _disabled(config_dir)

    raw_enable = cp.get(section, "enable_cloud_sync", fallback="0").strip()
    enabled = _parse_bool(raw_enable, default=False)
    if not enabled:
        _logger.info(
            "cloud_sync | disabled | config=%s | reason=enable_cloud_sync_off | raw=%r",
            path,
            raw_enable,
        )
        return _disabled(config_dir)

    node_id = cp.get(section, "node_id", fallback="").strip()
    cloud_sync_api_url = (
        cp.get(section, "cloud_sync_api_url", fallback=DEFAULT_CLOUD_SYNC_API_URL).strip().rstrip("/")
        or DEFAULT_CLOUD_SYNC_API_URL
    )

    raw_collections = cp.get(section, "collections_to_sync", fallback="").strip()
    if raw_collections:
        collections_to_sync = _parse_collections_to_sync(raw_collections)
    else:
        collections_to_sync = list(DEFAULT_COLLECTIONS_TO_SYNC)

    raw_batch_size = cp.get(section, "sync_batch_size", fallback="").strip()
    sync_batch_size = DEFAULT_SYNC_BATCH_SIZE
    if raw_batch_size:
        try:
            parsed_batch_size = int(raw_batch_size)
            if parsed_batch_size > 0:
                sync_batch_size = parsed_batch_size
            else:
                _logger.warning(
                    "cloud_sync | sync_batch_size must be positive, got %r; using %d",
                    raw_batch_size,
                    sync_batch_size,
                )
        except ValueError:
            _logger.warning(
                "cloud_sync | invalid sync_batch_size=%r; using %d", raw_batch_size, sync_batch_size
            )

    raw_timeout = cp.get(section, "cloud_sync_request_timeout_seconds", fallback="").strip()
    request_timeout_seconds = DEFAULT_REQUEST_TIMEOUT_SECONDS
    if raw_timeout:
        try:
            request_timeout_seconds = max(1.0, float(raw_timeout))
        except ValueError:
            _logger.warning(
                "cloud_sync | invalid cloud_sync_request_timeout_seconds=%r; using %.1fs",
                raw_timeout,
                request_timeout_seconds,
            )

    sync_queue_dir = cp.get(section, "sync_queue_dir", fallback="").strip()

    raw_max_attempts = cp.get(
        section, "cloud_sync_max_attempts_per_run", fallback=""
    ).strip()
    max_attempts_per_run = DEFAULT_MAX_ATTEMPTS_PER_RUN
    if raw_max_attempts:
        try:
            max_attempts_per_run = max(1, int(raw_max_attempts))
        except ValueError:
            _logger.warning(
                "cloud_sync | invalid cloud_sync_max_attempts_per_run=%r; using %d",
                raw_max_attempts,
                max_attempts_per_run,
            )

    raw_backoff = cp.get(
        section, "cloud_sync_retry_backoff_seconds", fallback=""
    ).strip()
    retry_backoff_seconds = DEFAULT_RETRY_BACKOFF_SECONDS
    if raw_backoff:
        try:
            parsed_backoff = tuple(
                max(0.0, float(part.strip()))
                for part in raw_backoff.split(",")
                if part.strip()
            )
            if parsed_backoff:
                retry_backoff_seconds = parsed_backoff
        except ValueError:
            _logger.warning(
                "cloud_sync | invalid cloud_sync_retry_backoff_seconds=%r; using %s",
                raw_backoff,
                retry_backoff_seconds,
            )

    raw_budget = cp.get(
        section, "cloud_sync_drain_time_budget_seconds", fallback=""
    ).strip()
    drain_time_budget_seconds = DEFAULT_DRAIN_TIME_BUDGET_SECONDS
    if raw_budget:
        try:
            drain_time_budget_seconds = max(1.0, float(raw_budget))
        except ValueError:
            _logger.warning(
                "cloud_sync | invalid cloud_sync_drain_time_budget_seconds=%r; using %.1f",
                raw_budget,
                drain_time_budget_seconds,
            )

    raw_auth_header = cp.get(section, "authorization_header", fallback="").strip()
    if raw_auth_header:
        api_token = raw_auth_header
        if api_token.lower().startswith("bearer "):
            api_token = api_token[len("bearer "):].strip()
    else:
        api_token = os.environ.get("CLOUD_SYNC_API_TOKEN", "").strip()

    if not node_id:
        raise CloudSyncConfigError(
            "CLOUD_SYNC_SETTINGS.node_id must be set when enable_cloud_sync = 1"
        )
    if not api_token:
        raise CloudSyncConfigError(
            "A sync token must be set when enable_cloud_sync = 1 — either "
            "[CLOUD_SYNC_SETTINGS] authorization_header in config.ini or "
            "CLOUD_SYNC_API_TOKEN in .env"
        )

    cfg = CloudSyncConfig(
        enabled=True,
        node_id=node_id,
        cloud_sync_api_url=cloud_sync_api_url,
        collections_to_sync=collections_to_sync,
        sync_batch_size=sync_batch_size,
        api_token=api_token,
        request_timeout_seconds=request_timeout_seconds,
        config_dir=config_dir,
        sync_queue_dir=sync_queue_dir,
        max_attempts_per_run=max_attempts_per_run,
        retry_backoff_seconds=retry_backoff_seconds,
        drain_time_budget_seconds=drain_time_budget_seconds,
    )
    _logger.info(
        "cloud_sync | enabled | config=%s | node_id=%s | api_url=%s | "
        "token_present=yes | queue_root=%s | collections=%s",
        path,
        cfg.node_id,
        cfg.cloud_sync_api_url,
        resolved_queue_root(cfg),
        ",".join(cfg.collections_to_sync),
    )
    return cfg
