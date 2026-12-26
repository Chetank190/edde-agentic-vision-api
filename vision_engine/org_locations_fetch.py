"""
Fetch an organization's building/zone hierarchy through the Org Metadata API.

Separate from ``org_taxonomy_fetch`` on purpose. That module calls
``/discipline-taxonomy``, which is deliberately the *narrow* endpoint -- it
skips site and location metadata precisely because the discipline path does not
need it. Locations come from the fuller ``/taxonomy`` response, which is more
work for the server, so it is only fetched when something will actually use it:
an organization with no trained building head, falling back to zero-shot
matching.

Results are cached in-process for the lifetime of the run, like the discipline
taxonomy cache.
"""
from __future__ import annotations

import logging
import urllib.parse
from typing import Dict, List

_logger = logging.getLogger(__name__)
_cache: Dict[str, Dict[str, List[dict]]] = {}  # keyed by normalized org_db


def _cache_key(org_db: str) -> str:
    return str(org_db or "").strip().casefold()


def is_cached(org_db: str) -> bool:
    return _cache_key(org_db) in _cache


def get_org_locations(org_db: str) -> Dict[str, List[dict]]:
    """
    Return ``{site_name: [location node, ...]}`` for the organization.

    Each node carries ``value``, ``recursive_value``, ``depth`` and
    ``parent_value``; ``depth == 0`` is a building and deeper nodes are its
    zones. Raises on API errors -- callers fall back to leaving Building blank.
    """
    key = _cache_key(org_db)
    if not key:
        return {}
    if key in _cache:
        _logger.info("Org locations cache hit | org_db=%r", org_db)
        return _cache[key]

    from .org_metadata_api import (
        load_org_metadata_api_config,
        _get_json,
    )

    org_path = urllib.parse.quote(str(org_db).strip(), safe="")
    payload = _get_json(
        f"/api/org-metadata/{org_path}/taxonomy", load_org_metadata_api_config()
    )
    by_site = {}
    if isinstance(payload, dict):
        raw = payload.get("locations_by_site")
        if isinstance(raw, dict):
            by_site = {
                str(site): [n for n in nodes or [] if isinstance(n, dict)]
                for site, nodes in raw.items()
            }

    buildings = sum(
        1 for nodes in by_site.values() for n in nodes if n.get("depth") == 0
    )
    _logger.info(
        "Org locations fetched | org_db=%r sites=%d nodes=%d buildings=%d",
        org_db,
        len(by_site),
        sum(len(v) for v in by_site.values()),
        buildings,
    )
    _cache[key] = by_site
    return by_site
