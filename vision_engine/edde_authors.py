"""
EDDE glue: the organization's author names from baseline-cad-api.

``GET /api/org-metadata/{org_db}/authors`` returns every author name the org
already uses in Echo, with a document count and per-site counts. EDDE matches
the title-block authors against it (``field_corrections.match_authors``).

Cached in-process for the run, like ``org_locations_fetch``. Raises on API
errors so the caller can fall back to Azure's values; never caches a failure.
"""
from __future__ import annotations

import logging
import urllib.parse
from typing import Dict, List

from .org_metadata_api import _get_json, load_org_metadata_api_config

_logger = logging.getLogger(__name__)

AUTHORS_FIELD = "Authors"
_cache: Dict[str, List[dict]] = {}  # keyed by normalized org_db (+ field for other fields)


def _cache_key(org_db: str, field_name: str = AUTHORS_FIELD) -> str:
    org = str(org_db or "").strip().casefold()
    field = str(field_name or AUTHORS_FIELD).strip()
    return org if field == AUTHORS_FIELD else f"{org}|{field.casefold()}"


def is_cached(org_db: str, field_name: str = AUTHORS_FIELD) -> bool:
    return _cache_key(org_db, field_name) in _cache


def _entry(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    name = " ".join(str(raw.get("name") or "").split())
    if not name:
        return None
    try:
        count = int(raw.get("document_count") or 0)
    except (TypeError, ValueError):
        count = 0
    sites = raw.get("sites") if isinstance(raw.get("sites"), dict) else {}
    clean_sites = {}
    for site, n in sites.items():
        try:
            clean_sites[str(site)] = int(n)
        except (TypeError, ValueError):
            continue
    return {"name": name, "document_count": count, "sites": clean_sites}


def get_org_field_values(org_db: str, field_name: str) -> List[dict]:
    """
    ``[{"name", "document_count", "sites"}, ...]`` for any field of the org.

    The /authors endpoint reads any field by name (``field_name``), so the same
    call serves Revision Status and the project Name field.
    """
    if not str(org_db or "").strip():
        return []
    field = str(field_name or AUTHORS_FIELD).strip()
    key = _cache_key(org_db, field)
    if key in _cache:
        return _cache[key]
    org_path = urllib.parse.quote(str(org_db).strip(), safe="")
    path = f"/api/org-metadata/{org_path}/authors"
    if field != AUTHORS_FIELD:
        path += "?field_name=" + urllib.parse.quote(field, safe="")
    payload = _get_json(path, load_org_metadata_api_config())
    raw = payload.get("authors") if isinstance(payload, dict) else None
    entries = [e for e in (_entry(r) for r in (raw if isinstance(raw, list) else [])) if e]
    _cache[key] = entries
    _logger.info("Org field values fetched | org_db=%r field=%r values=%d", org_db, field, len(entries))
    return entries


def get_org_authors(org_db: str) -> List[dict]:
    """``[{"name", "document_count", "sites"}, ...]`` for the organization."""
    return get_org_field_values(org_db, AUTHORS_FIELD)
