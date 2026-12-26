from __future__ import annotations

import atexit
import configparser
import json
import logging
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._paths import app_root, is_frozen, resource_path

_logger = logging.getLogger(__name__)

PROJECT_ROOT = app_root()
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_STARTUP_TIMEOUT_SECONDS = 20.0
ORG_METADATA_API_SECTION = "ORG_METADATA_API"
_AUTO_STARTED_PROCESS: subprocess.Popen | None = None


class OrgMetadataApiError(RuntimeError):
    """Raised when the local Org Metadata API cannot return usable data."""


class OrgMetadataApiUnavailable(OrgMetadataApiError):
    """Raised when the configured Org Metadata API cannot be reached."""


@dataclass(frozen=True)
class OrgMetadataApiConfig:
    base_url: str = DEFAULT_BASE_URL
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    auto_start_local: bool = True
    startup_timeout_seconds: float = DEFAULT_STARTUP_TIMEOUT_SECONDS
    # Full Authorization header value (e.g. "Bearer <token>"); empty = omit header.
    authorization_header: str | None = None


def _config_path(config_path: str | Path | None = None) -> Path:
    return Path(config_path) if config_path else resource_path("config.ini")


def org_metadata_api_configured(config_path: str | Path | None = None) -> bool:
    """
    Return True iff the [ORG_METADATA_API] section is present in config.ini.

    EDDE uses this to gate org auto-detect. Org data comes only from the
    Org Metadata API (baseline-cad-api); there is no in-process fallback, and
    without this section no local API is auto-started.
    """
    path = _config_path(config_path)
    if not path.exists():
        return False
    cp = configparser.ConfigParser()
    try:
        cp.read(path)
    except (configparser.Error, OSError):
        return False
    return cp.has_section(ORG_METADATA_API_SECTION)


def load_org_metadata_api_config(
    config_path: str | Path | None = None,
) -> OrgMetadataApiConfig:
    path = _config_path(config_path)
    cp = configparser.ConfigParser()
    cp.read(path)

    section = ORG_METADATA_API_SECTION
    base_url = DEFAULT_BASE_URL
    timeout_seconds = DEFAULT_TIMEOUT_SECONDS
    # Without an [ORG_METADATA_API] section EDDE must not spawn a local API
    # (it would read org data straight from MongoDB); org data comes only from
    # baseline-cad-api. A present section keeps its own auto_start_local value.
    auto_start_local = cp.has_section(section)
    startup_timeout_seconds = DEFAULT_STARTUP_TIMEOUT_SECONDS
    authorization_header: str | None = None

    if cp.has_section(section):
        base_url = cp.get(section, "base_url", fallback=base_url).strip() or base_url
        raw_timeout = cp.get(section, "timeout_seconds", fallback="").strip()
        if raw_timeout:
            try:
                timeout_seconds = max(1.0, float(raw_timeout))
            except ValueError:
                _logger.warning(
                    "Invalid ORG_METADATA_API.timeout_seconds=%r; using %.1fs",
                    raw_timeout,
                    timeout_seconds,
                )

        raw_auto_start = cp.get(section, "auto_start_local", fallback="1").strip()
        try:
            auto_start_local = bool(int(raw_auto_start))
        except ValueError:
            auto_start_local = raw_auto_start.lower() in {"true", "yes", "on"}

        raw_startup_timeout = cp.get(
            section,
            "startup_timeout_seconds",
            fallback="",
        ).strip()
        if raw_startup_timeout:
            try:
                startup_timeout_seconds = max(1.0, float(raw_startup_timeout))
            except ValueError:
                _logger.warning(
                    "Invalid ORG_METADATA_API.startup_timeout_seconds=%r; using %.1fs",
                    raw_startup_timeout,
                    startup_timeout_seconds,
                )

        raw_auth = cp.get(section, "authorization_header", fallback="").strip()
        if raw_auth:
            authorization_header = raw_auth

    return OrgMetadataApiConfig(
        base_url=base_url.rstrip("/"),
        timeout_seconds=timeout_seconds,
        auto_start_local=auto_start_local,
        startup_timeout_seconds=startup_timeout_seconds,
        authorization_header=authorization_header,
    )


def list_organizations(config: OrgMetadataApiConfig | None = None) -> list[str]:
    cfg = config or load_org_metadata_api_config()
    payload = _get_json_with_local_start(
        "/api/org-metadata/organizations",
        cfg,
        action="list_organizations",
    )
    raw_orgs = payload.get("organizations") if isinstance(payload, dict) else payload
    if not isinstance(raw_orgs, list):
        raise OrgMetadataApiError("Organization API response did not include a list.")

    orgs = sorted(
        {str(value).strip() for value in raw_orgs if str(value).strip()},
        key=str.casefold,
    )
    _logger.info(
        "Org Metadata API organizations loaded | base_url=%r count=%d orgs=%r",
        cfg.base_url,
        len(orgs),
        orgs,
    )
    return orgs


def fetch_org_taxonomy(
    org_db: str,
    config: OrgMetadataApiConfig | None = None,
) -> dict[str, Any]:
    cfg = config or load_org_metadata_api_config()
    org_path = urllib.parse.quote(org_db, safe="")
    payload = _get_json_with_local_start(
        f"/api/org-metadata/{org_path}/discipline-taxonomy",
        cfg,
        action="fetch_org_taxonomy",
    )
    if not isinstance(payload, dict):
        raise OrgMetadataApiError("Taxonomy API response was not a JSON object.")
    if "discipline_pairs" not in payload:
        raise OrgMetadataApiError("Taxonomy API response is missing discipline_pairs.")
    return payload


def detect_organization(
    unique_ids: list[str],
    config: OrgMetadataApiConfig | None = None,
) -> dict[str, Any]:
    """
    Ask the API which organization a batch of Unique IDs belongs to.

    Returns the raw detection payload (organization, confidence, match_ratio,
    ambiguous, candidates, ...). Raises OrgMetadataApiError on empty input or
    malformed responses, OrgMetadataApiUnavailable when the API is down.
    """
    cfg = config or load_org_metadata_api_config()
    ids = [str(value).strip() for value in unique_ids if str(value or "").strip()]
    if not ids:
        raise OrgMetadataApiError("detect_organization requires at least one unique id.")
    payload = _post_json_with_local_start(
        "/api/org-metadata/detect-organization",
        {"unique_ids": ids},
        cfg,
        action="detect_organization",
    )
    if not isinstance(payload, dict) or "organization" not in payload:
        raise OrgMetadataApiError("Detect API response did not include organization.")
    _logger.info(
        "Org detection response | organization=%r confidence=%s match_ratio=%s ambiguous=%s",
        payload.get("organization"),
        payload.get("confidence"),
        payload.get("match_ratio"),
        payload.get("ambiguous"),
    )
    return payload


def ensure_local_org_metadata_api(config: OrgMetadataApiConfig) -> str:
    """
    Start the local FastAPI service if the configured base URL is loopback.

    Returns "already_running" or "started".
    """
    if _api_ready(config, timeout_seconds=1.0):
        return "already_running"
    if not config.auto_start_local or not _is_loopback_http_url(config.base_url):
        raise OrgMetadataApiUnavailable(
            f"Org Metadata API is unavailable at {config.base_url}."
        )

    global _AUTO_STARTED_PROCESS
    if _AUTO_STARTED_PROCESS is None or _AUTO_STARTED_PROCESS.poll() is not None:
        host, port = _host_port(config.base_url)
        if is_frozen():
            command = [
                sys.executable,
                "--serve-org-metadata-api",
                "--host",
                host,
                "--port",
                str(port),
            ]
        else:
            command = [
                sys.executable,
                "-B",
                "-m",
                "uvicorn",
                "app:app",
                "--host",
                host,
                "--port",
                str(port),
            ]
        creationflags = 0
        if sys.platform.startswith("win"):
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        _logger.info(
            "Org Metadata API local server starting | command=%r cwd=%s",
            command,
            PROJECT_ROOT,
        )
        try:
            _AUTO_STARTED_PROCESS = subprocess.Popen(
                command,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except OSError as exc:
            raise OrgMetadataApiUnavailable(
                f"Could not start Org Metadata API with {command!r}: {exc}"
            ) from exc
        atexit.register(_stop_auto_started_api)
    else:
        _logger.info(
            "Org Metadata API local server already starting | pid=%s base_url=%r",
            _AUTO_STARTED_PROCESS.pid,
            config.base_url,
        )

    deadline = time.monotonic() + config.startup_timeout_seconds
    while time.monotonic() < deadline:
        if _AUTO_STARTED_PROCESS is not None and _AUTO_STARTED_PROCESS.poll() is not None:
            raise OrgMetadataApiUnavailable(
                "Org Metadata API process exited during startup. "
                f"Run {_manual_api_start_hint()} to see the server error."
            )
        if _api_ready(config, timeout_seconds=1.0):
            _logger.info(
                "Org Metadata API local server ready | pid=%s base_url=%r",
                getattr(_AUTO_STARTED_PROCESS, "pid", None),
                config.base_url,
            )
            return "started"
        time.sleep(0.4)

    raise OrgMetadataApiUnavailable(
        "Org Metadata API did not become ready at "
        f"{config.base_url} within {config.startup_timeout_seconds:.1f}s."
    )


def _get_json_with_local_start(
    path: str,
    config: OrgMetadataApiConfig,
    action: str,
) -> Any:
    try:
        return _get_json(path, config)
    except OrgMetadataApiUnavailable:
        status = ensure_local_org_metadata_api(config)
        _logger.info(
            "Org Metadata API local server ensured | action=%s status=%s base_url=%r",
            action,
            status,
            config.base_url,
        )
        return _get_json(path, config)


def _post_json_with_local_start(
    path: str,
    body: dict[str, Any],
    config: OrgMetadataApiConfig,
    action: str,
) -> Any:
    try:
        return _post_json(path, body, config)
    except OrgMetadataApiUnavailable:
        status = ensure_local_org_metadata_api(config)
        _logger.info(
            "Org Metadata API local server ensured | action=%s status=%s base_url=%r",
            action,
            status,
            config.base_url,
        )
        return _post_json(path, body, config)


def _connection_error_detail(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.URLError) and exc.reason is not None:
        return str(exc.reason)
    return str(exc)


def _get_json(path: str, config: OrgMetadataApiConfig) -> Any:
    url = f"{config.base_url}/{path.lstrip('/')}"
    headers: dict[str, str] = {"Accept": "application/json"}
    if config.authorization_header:
        headers["Authorization"] = config.authorization_header
    request = urllib.request.Request(url, headers=headers)
    _logger.info(
        "Org Metadata API request | method=GET url=%r timeout_seconds=%.1f has_authorization=%s",
        url,
        config.timeout_seconds,
        bool(config.authorization_header),
    )

    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            status = getattr(response, "status", response.getcode())
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = _read_error_detail(exc)
        raise OrgMetadataApiError(
            f"Org Metadata API returned HTTP {exc.code} for {url}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        reason = _connection_error_detail(exc)
        raise OrgMetadataApiUnavailable(
            "Org Metadata API is unavailable at "
            f"{config.base_url} ({reason}). Start the API from the project root, e.g.: "
            f"{_manual_api_start_hint()}"
        ) from exc

    try:
        payload = json.loads(body)
    except json.JSONDecodeError as exc:
        raise OrgMetadataApiError(
            f"Org Metadata API returned invalid JSON from {url}: {exc}"
        ) from exc

    _logger.info("Org Metadata API response | url=%r status=%s", url, status)
    return payload


def _post_json(path: str, body: dict[str, Any], config: OrgMetadataApiConfig) -> Any:
    url = f"{config.base_url}/{path.lstrip('/')}"
    headers: dict[str, str] = {
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if config.authorization_header:
        headers["Authorization"] = config.authorization_header
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    _logger.info(
        "Org Metadata API request | method=POST url=%r timeout_seconds=%.1f has_authorization=%s",
        url,
        config.timeout_seconds,
        bool(config.authorization_header),
    )

    try:
        with urllib.request.urlopen(request, timeout=config.timeout_seconds) as response:
            status = getattr(response, "status", response.getcode())
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = _read_error_detail(exc)
        raise OrgMetadataApiError(
            f"Org Metadata API returned HTTP {exc.code} for {url}: {detail}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, socket.timeout) as exc:
        reason = _connection_error_detail(exc)
        raise OrgMetadataApiUnavailable(
            "Org Metadata API is unavailable at "
            f"{config.base_url} ({reason}). Start the API from the project root, e.g.: "
            f"{_manual_api_start_hint()}"
        ) from exc

    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError as exc:
        raise OrgMetadataApiError(
            f"Org Metadata API returned invalid JSON from {url}: {exc}"
        ) from exc

    _logger.info("Org Metadata API response | url=%r status=%s", url, status)
    return payload


def check_org_metadata_api_ready(
    config: OrgMetadataApiConfig | None = None,
    *,
    timeout_seconds: float = 1.5,
    ensure_local: bool = True,
) -> bool:
    """Return True when the Org Metadata API health endpoint responds."""
    cfg = config or load_org_metadata_api_config()
    started = time.perf_counter()
    timeout_seconds = max(0.25, float(timeout_seconds or 1.5))
    try:
        if _api_ready(cfg, timeout_seconds=timeout_seconds):
            ready = True
            status = "ready"
        elif ensure_local and cfg.auto_start_local and _is_loopback_http_url(cfg.base_url):
            status = ensure_local_org_metadata_api(cfg)
            ready = True
        else:
            ready = False
            status = "unavailable"
    except Exception as exc:
        ready = False
        status = f"error: {exc}"

    elapsed = time.perf_counter() - started
    log = _logger.info if ready else _logger.warning
    log(
        "Org Metadata API health check | base_url=%r ready=%s status=%r elapsed_seconds=%.2f timeout_seconds=%.1f",
        cfg.base_url,
        ready,
        status,
        elapsed,
        timeout_seconds,
    )
    return ready


def _api_ready(config: OrgMetadataApiConfig, timeout_seconds: float) -> bool:
    try:
        health_url = f"{config.base_url}/health"
        headers: dict[str, str] = {"Accept": "application/json"}
        if config.authorization_header:
            headers["Authorization"] = config.authorization_header
        request = urllib.request.Request(health_url, headers=headers)
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return getattr(response, "status", response.getcode()) == 200
    except Exception:
        return False


def _is_loopback_http_url(base_url: str) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    return parsed.scheme in {"http", ""} and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
    }


def _host_port(base_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    if host == "localhost":
        host = "127.0.0.1"
    return host, int(parsed.port or 8000)


def _manual_api_start_hint() -> str:
    if is_frozen():
        return f'"{Path(sys.executable).name}" --serve-org-metadata-api'
    return "vedde\\Scripts\\python.exe app.py"


def _stop_auto_started_api() -> None:
    global _AUTO_STARTED_PROCESS
    proc = _AUTO_STARTED_PROCESS
    if proc is None or proc.poll() is not None:
        return
    _logger.info("Org Metadata API local server stopping | pid=%s", proc.pid)
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    _AUTO_STARTED_PROCESS = None


def _read_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8")
    except Exception:
        return str(exc.reason)
    if not body:
        return str(exc.reason)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        return body[:500]
    detail = payload.get("detail") if isinstance(payload, dict) else None
    return str(detail or payload)
