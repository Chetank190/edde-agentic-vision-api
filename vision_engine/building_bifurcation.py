"""
The client's own building bifurcation: sites -> buildings -> zones, with aliases.

Why this exists. Building names do not generalise across organizations -- a
generic cross-org head scores 0.9% leave-one-org-out -- so every organization
needs its own vocabulary, and the only one we have today is whatever sits in
their Mongo ``tieredvalues`` collection, served through ``/taxonomy``. That
source is thin in two ways this module fixes:

* **No aliases.** ``building_zeroshot`` is exact containment after
  ``normalize()``, so a drawing reading ``EN-4-L-26`` or ``Eaton Wing`` never
  reaches the taxonomy's ``Eaton Building``. Nothing in the building path has an
  alias table; this is it.
* **Placeholders instead of names.** Real labelled rows carry
  ``"buildings": ["TBD", "TBD>Floor 04"]`` because the organization never filled
  the field in. A client can tell us what the buildings are actually called.

The document is per organization, JSON, and stored beside the app. It is read
on every run and merged over the API taxonomy, so it takes effect the moment it
is saved -- no retrain, no deploy, no network.

Nothing here may raise into a classification run. Every read path returns
``None`` or an empty structure on bad input, exactly like
``building_artifact.bundle_from_dict``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ._paths import app_root

from .building_artifact import ZONE_PATH_SEPARATOR
from .building_zeroshot import is_placeholder, normalize
from .document_seal import seal, unseal

logger = logging.getLogger(__name__)

BIFURCATION_SCHEMA_VERSION = 1
BIFURCATION_DIRNAME = "building_bifurcation"
# Documents are sealed on disk (see document_seal) so a user cannot open one in
# Notepad. The team reads and edits them with scripts/bifurcation_tool.py.
BIFURCATION_SUFFIX = ".dat"
# What documents were saved as before they were sealed. Still read, and
# converted on first read, so nobody's typing is lost in the upgrade.
_LEGACY_SUFFIX = ".json"

# Marks a node as client-authored. ``building_classify`` uses this to tell a
# human-asserted name from a raw taxonomy value: the two have different error
# profiles and only the former is trusted to rescue a trained organization.
CLIENT_SOURCE = "client_bifurcation"

# Marks a node the form PREFILLED from the organization's own /taxonomy rather
# than one a human typed. It exists to keep those two apart after they land in
# the same document.
#
# The distinction is load-bearing, not cosmetic. ``client_nodes_only`` is what
# lets a client-authored name answer a row a trained head gated out, and raw
# taxonomy names are deliberately not allowed to do that -- measured, the
# matcher fired on 4 of 433 gated-out rows and got all 4 wrong. Prefilling the
# form with taxonomy names and stamping them CLIENT_SOURCE would hand every one
# of them that privilege, silently reversing a measured decision. So a prefilled
# entry enriches the vocabulary and can name a building on its own, but it
# cannot rescue until a human touches it -- see ``ORIGIN_CLIENT``.
TAXONOMY_PREFILL_SOURCE = "taxonomy_prefill"

# Per-entry provenance inside the document.
#
# ORIGIN_CLIENT is the DEFAULT for an entry that does not say, which is what
# makes this backwards compatible: every document written before this field
# existed was typed by a human, so reading a missing value as "client" is not a
# guess, it is the truth about those files. That in turn is why
# BIFURCATION_SCHEMA_VERSION stays 1 -- ``load_bifurcation`` discards a document
# whose version it does not recognise, so bumping it would throw away every
# bifurcation already on disk to add an optional key.
ORIGIN_CLIENT = "client"
ORIGIN_TAXONOMY = "taxonomy"

# Aliases are deliberately short -- "EN", "MB", "CCB" are exactly the strings a
# title block uses. They are safe below the matcher's 10-character floor only
# because they are matched on token boundaries rather than by containment; see
# ``building_zeroshot.alias_candidates``. Two characters is the floor: a
# one-character alias is a token in half of all drawing numbers.
ALIAS_MIN_CHARS = 2

_APP_NAME = "CADMetadataClassifier"
_SAFE_ORG = re.compile(r"[^a-z0-9_-]+")


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


def bifurcation_dir() -> Path:
    """
    Where client documents live.

    App-root first, matching ``logs/`` and ``resource_path``'s rule that a file
    beside the exe beats a bundled one -- a document can then be shipped with
    the app, and edited with ``scripts/bifurcation_tool.py``. Falls back to
    LOCALAPPDATA only when app_root is not writable, which is what happens
    under Program Files.
    """
    primary = app_root() / BIFURCATION_DIRNAME
    try:
        primary.mkdir(parents=True, exist_ok=True)
        probe = primary / ".write_test"
        probe.touch()
        probe.unlink()
        return primary
    except OSError:
        pass

    base = os.getenv("LOCALAPPDATA") or os.getenv("APPDATA") or tempfile.gettempdir()
    fallback = Path(base) / _APP_NAME / BIFURCATION_DIRNAME
    try:
        fallback.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("No writable bifurcation directory; client vocabulary is off")
    logger.info("Bifurcation directory falling back to %s", fallback)
    return fallback


def _org_filename(org_db: str) -> str:
    """
    Filename for an org, with separators and traversal stripped.

    ``org_db`` reaches us from a combobox an operator can type into, so it is
    not trusted to be a bare name.
    """
    key = _SAFE_ORG.sub("_", str(org_db or "").strip().casefold()).strip("_")
    return f"{key or 'unknown'}{BIFURCATION_SUFFIX}"


def bifurcation_path(org_db: str, directory: Optional[Path] = None) -> Path:
    base = Path(directory) if directory is not None else bifurcation_dir()
    return base / _org_filename(org_db)


def saved_organizations(directory: Optional[Path] = None) -> List[str]:
    """
    Every organization with a document in ``directory``, sealed or not yet.

    For anything that walks the folder -- training, the team's tool -- rather
    than asking for one organization, so neither has to know the file suffixes.
    A file set aside as unreadable is not listed.
    """
    base = Path(directory) if directory is not None else bifurcation_dir()
    if not base.is_dir():
        return []
    return sorted(
        {
            path.stem
            for path in base.iterdir()
            if path.is_file() and path.suffix in (BIFURCATION_SUFFIX, _LEGACY_SUFFIX)
        }
    )


def encode_document(payload: Dict) -> bytes:
    """A document as the sealed bytes written to disk."""
    return seal(json.dumps(payload, ensure_ascii=False).encode("utf-8"))


def decode_document(blob: bytes) -> Dict:
    """
    The document inside sealed bytes.

    Raises ``ValueError`` when the bytes are not an intact sealed document or do
    not hold a JSON object -- including when the file was edited by hand.
    """
    payload = json.loads(unseal(blob).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("sealed document does not hold an object")
    return payload


def _supported(payload: Dict, path: Path) -> Optional[Dict]:
    """The payload when this version of the app can use it, else None."""
    if payload.get("schema_version") != BIFURCATION_SCHEMA_VERSION:
        logger.warning(
            "Building bifurcation at %s has schema_version=%r, expected %d; ignoring it",
            path,
            payload.get("schema_version"),
            BIFURCATION_SCHEMA_VERSION,
        )
        return None
    return payload


def _read_legacy(path: Path) -> Optional[Dict]:
    """A document saved as plain JSON before documents were sealed."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning(
            "Building bifurcation unreadable at %s (%s); ignoring it",
            path,
            type(exc).__name__,
        )
        return None
    if not isinstance(payload, dict):
        logger.warning("Building bifurcation at %s is not an object; ignoring it", path)
        return None
    return _supported(payload, path)


def _write_sealed(path: Path, payload: Dict) -> None:
    """
    Write atomically. A half-written file would be refused on the next load and
    the client's typing would be gone with no error anywhere.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encode_document(payload))
    os.replace(tmp, path)


def _convert_legacy(legacy: Path, path: Path, payload: Dict) -> None:
    """
    Seal a plain JSON document and remove the plaintext.

    The plaintext goes only once the sealed copy has been read back and matches
    -- deleting first and failing second would lose the document outright.
    Failure leaves the JSON exactly as it was, and the next load tries again.
    """
    try:
        _write_sealed(path, payload)
        if decode_document(path.read_bytes()) != payload:
            raise ValueError("sealed copy did not read back identically")
        legacy.unlink()
    except (OSError, ValueError) as exc:
        if legacy.exists():
            try:
                path.unlink()
            except OSError:
                pass
        logger.warning(
            "Could not convert %s to a sealed document (%s); left it as it was",
            legacy,
            exc,
        )
        return
    logger.info("Building bifurcation converted to a sealed document | path=%s", path)


def _set_aside_if_unusable(path: Path, *, legacy: bool = False) -> None:
    """
    Move a document this app cannot use out of the way before a save replaces it.

    It may still be real work -- sealed with a key a later release no longer
    knows, or written by a newer schema -- and saving over it would lose that
    for good. Kept beside the original, where a support person can find it.
    """
    if not path.exists():
        return
    try:
        if legacy:
            usable = _read_legacy(path) is not None
        else:
            usable = _supported(decode_document(path.read_bytes()), path) is not None
    except (OSError, ValueError):
        usable = False
    if usable:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    aside = path.with_name(f"{path.name}.unreadable-{stamp}")
    os.replace(path, aside)
    logger.warning(
        "Building bifurcation at %s could not be read; kept it as %s before saving",
        path,
        aside,
    )


def empty_document(org_db: str) -> Dict:
    return {
        "schema_version": BIFURCATION_SCHEMA_VERSION,
        "org_db": str(org_db or "").strip(),
        "captured_at": "",
        "captured_by": "",
        "sites": [],
    }


def load_bifurcation(org_db: str, directory: Optional[Path] = None) -> Optional[Dict]:
    """Return the org's document, or None when absent or unreadable."""
    if not str(org_db or "").strip():
        return None
    path = bifurcation_path(org_db, directory)
    if path.exists():
        try:
            payload = decode_document(path.read_bytes())
        except (OSError, ValueError) as exc:
            # An edited file lands here too: the seal's HMAC refuses it rather
            # than decoding a changed building list into the Building column.
            logger.warning(
                "Building bifurcation unreadable at %s (%s); ignoring it", path, exc
            )
            return None
        return _supported(payload, path)

    legacy = path.with_suffix(_LEGACY_SUFFIX)
    if not legacy.exists():
        return None
    payload = _read_legacy(legacy)
    if payload is not None:
        _convert_legacy(legacy, path, payload)
    return payload


def save_bifurcation(
    org_db: str, doc: Dict, directory: Optional[Path] = None
) -> Optional[Path]:
    """
    Seal and write the document atomically, stamping schema, org and capture time.

    A document this app cannot read is set aside rather than overwritten, and a
    plain JSON copy left from before documents were sealed is removed, so the
    readable version never outlives the sealed one.
    """
    path = bifurcation_path(org_db, directory)
    legacy = path.with_suffix(_LEGACY_SUFFIX)
    payload = dict(doc or {})
    payload["schema_version"] = BIFURCATION_SCHEMA_VERSION
    payload["org_db"] = str(org_db or "").strip()
    payload["captured_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload.setdefault("captured_by", "")
    payload.setdefault("sites", [])

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _set_aside_if_unusable(path)
        _write_sealed(path, payload)
    except OSError as exc:
        logger.warning("Could not save building bifurcation to %s (%s)", path, exc)
        return None
    try:
        _set_aside_if_unusable(legacy, legacy=True)
        legacy.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Could not remove the plain copy %s (%s)", legacy, exc)
    logger.info(
        "Building bifurcation saved | org_db=%r path=%s %s",
        org_db,
        path,
        document_stats(payload),
    )
    return path


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def _clean_list(values) -> List[str]:
    if isinstance(values, str):
        values = [values]
    out = []
    for value in values or []:
        text = str(value or "").strip()
        if text:
            out.append(text)
    return out


def _dedupe(values: List[str]) -> List[str]:
    """First spelling wins, comparison is normalized."""
    seen = set()
    out = []
    for value in values:
        key = normalize(value)
        if key and key not in seen:
            seen.add(key)
            out.append(value)
    return out


def _read_origin(entry) -> str:
    """
    An entry's provenance, defaulting to client-authored.

    Anything unrecognised also reads as ``client``. A document hand-edited into
    a state we cannot interpret should lose the *privilege* nowhere -- the
    conservative failure here is to treat an entry as human work, because the
    alternative silently strips rescue rights from a vocabulary someone typed.
    """
    if not isinstance(entry, dict):
        return ORIGIN_CLIENT
    return (
        ORIGIN_TAXONOMY
        if str(entry.get("origin") or "").strip().casefold() == ORIGIN_TAXONOMY
        else ORIGIN_CLIENT
    )


def _merge_origin(left: str, right: str) -> str:
    """Client beats taxonomy -- a human's entry is never demoted by a prefill."""
    return ORIGIN_CLIENT if ORIGIN_CLIENT in (left, right) else ORIGIN_TAXONOMY


def _source_for(origin: str) -> str:
    """The node ``source`` an origin earns."""
    return CLIENT_SOURCE if origin == ORIGIN_CLIENT else TAXONOMY_PREFILL_SOURCE


def validate_bifurcation(doc) -> Tuple[Dict, List[str]]:
    """
    Return a cleaned copy plus human-readable warnings.

    Warnings are shown in the dialog, never used to block a save -- a partly
    messy document still carries real vocabulary, and refusing it would just
    lose the client's typing.
    """
    warnings: List[str] = []
    org_db = ""
    raw_sites = []
    if isinstance(doc, dict):
        org_db = str(doc.get("org_db") or "").strip()
        raw = doc.get("sites")
        raw_sites = raw if isinstance(raw, list) else []

    clean = empty_document(org_db)
    if isinstance(doc, dict):
        clean["captured_at"] = str(doc.get("captured_at") or "")
        clean["captured_by"] = str(doc.get("captured_by") or "")

    for raw_site in raw_sites:
        if not isinstance(raw_site, dict):
            continue
        site_name = str(raw_site.get("site") or "").strip()
        raw_buildings = raw_site.get("buildings")
        raw_buildings = raw_buildings if isinstance(raw_buildings, list) else []

        merged: Dict[str, Dict] = {}
        order: List[str] = []
        for raw_building in raw_buildings:
            if not isinstance(raw_building, dict):
                continue
            name = str(raw_building.get("name") or "").strip()
            if not name:
                continue
            key = normalize(name)
            # This function rebuilds a clean document rather than editing the
            # one it was given, so anything not copied across here is dropped --
            # origin included.
            origin = _read_origin(raw_building)
            if key not in merged:
                merged[key] = {
                    "name": name,
                    "aliases": [],
                    "zones": [],
                    # Seeded from the entry itself, never from a default:
                    # seeding ORIGIN_CLIENT here would make _merge_origin
                    # promote every prefilled building on its first pass.
                    "origin": origin,
                }
                order.append(key)
            entry = merged[key]
            # ``client`` wins when two spellings of the same building merge: a
            # human's entry must never be demoted to unconfirmed by a later
            # prefill naming the same building.
            entry["origin"] = _merge_origin(entry["origin"], origin)
            entry["aliases"].extend(_clean_list(raw_building.get("aliases")))

            raw_zones = raw_building.get("zones")
            for raw_zone in raw_zones if isinstance(raw_zones, list) else []:
                if isinstance(raw_zone, str):
                    raw_zone = {"path": raw_zone}
                if not isinstance(raw_zone, dict):
                    continue
                parts = [
                    p.strip()
                    for p in str(raw_zone.get("path") or "").split(ZONE_PATH_SEPARATOR)
                    if p.strip()
                ]
                if not parts:
                    continue
                entry["zones"].append(
                    {
                        "path": ZONE_PATH_SEPARATOR.join(parts),
                        "aliases": _clean_list(raw_zone.get("aliases")),
                        "origin": _read_origin(raw_zone),
                    }
                )

        # An alias that spells another building's name would make every one of
        # that building's drawings claim this one instead.
        building_names = {k for k in merged}

        buildings = []
        for key in order:
            entry = merged[key]
            aliases = []
            for alias in _dedupe(entry["aliases"]):
                alias_key = normalize(alias)
                if not alias_key or alias_key == key:
                    continue
                if is_placeholder(alias_key):
                    continue
                if len(alias_key) < ALIAS_MIN_CHARS:
                    warnings.append(
                        f"{entry['name']}: alias {alias!r} is too short to match safely"
                    )
                    continue
                if alias_key in building_names:
                    warnings.append(
                        f"{entry['name']}: alias {alias!r} is another building's name"
                    )
                    continue
                aliases.append(alias)

            zones = []
            zone_paths = set()
            for zone in entry["zones"]:
                if zone["path"] in zone_paths:
                    continue
                zone_paths.add(zone["path"])
                zones.append(
                    {
                        "path": zone["path"],
                        "aliases": _dedupe(zone["aliases"]),
                        "origin": zone["origin"],
                    }
                )

            for zone in zones:
                parts = zone["path"].split(ZONE_PATH_SEPARATOR)
                for depth in range(1, len(parts)):
                    ancestor = ZONE_PATH_SEPARATOR.join(parts[:depth])
                    if ancestor not in zone_paths:
                        warnings.append(
                            f"{entry['name']}: zone {zone['path']!r} has no "
                            f"{ancestor!r} above it"
                        )

            buildings.append(
                {
                    "name": entry["name"],
                    "aliases": aliases,
                    "zones": zones,
                    "origin": entry["origin"],
                }
            )

        if site_name or buildings:
            clean["sites"].append({"site": site_name, "buildings": buildings})

    return clean, warnings


# --------------------------------------------------------------------------
# Conversion to the taxonomy node shape
# --------------------------------------------------------------------------


def to_location_nodes(doc) -> Dict[str, List[dict]]:
    """
    Render the document as ``{site: [location node, ...]}``.

    Nodes carry exactly the API's fields -- ``value``, ``recursive_value``,
    ``depth``, ``parent_value``, ``site_name`` -- plus ``aliases`` and
    ``source``. Every ancestor is emitted as its own node, which is both how
    the API stores them and what ``zone_candidates`` needs to see.

    ``source`` follows the entry's ``origin``: a human's entry gets
    ``CLIENT_SOURCE`` and with it the right to rescue a row a trained head gated
    out, while one merely prefilled from ``/taxonomy`` gets
    ``TAXONOMY_PREFILL_SOURCE`` and does not. Both still name buildings and
    zones; only the rescue differs. See ``TAXONOMY_PREFILL_SOURCE``.
    """
    if not isinstance(doc, dict):
        return {}

    by_site: Dict[str, List[dict]] = {}
    for site in doc.get("sites") or []:
        if not isinstance(site, dict):
            continue
        site_name = str(site.get("site") or "").strip()
        nodes: List[dict] = []
        emitted = set()

        for building in site.get("buildings") or []:
            if not isinstance(building, dict):
                continue
            name = str(building.get("name") or "").strip()
            if not name:
                continue
            building_source = _source_for(_read_origin(building))
            if name not in emitted:
                emitted.add(name)
                nodes.append(
                    {
                        "value": name,
                        "recursive_value": name,
                        "depth": 0,
                        "parent_value": None,
                        "site_name": site_name,
                        "aliases": _clean_list(building.get("aliases")),
                        "source": building_source,
                    }
                )

            zone_aliases = {}
            zone_sources = {}
            paths = []
            for zone in building.get("zones") or []:
                if isinstance(zone, str):
                    zone = {"path": zone}
                if not isinstance(zone, dict):
                    continue
                path = str(zone.get("path") or "").strip()
                if not path:
                    continue
                paths.append(path)
                zone_aliases[path] = _clean_list(zone.get("aliases"))
                zone_sources[path] = _source_for(_read_origin(zone))

            for path in paths:
                parts = [
                    p.strip() for p in path.split(ZONE_PATH_SEPARATOR) if p.strip()
                ]
                for depth in range(1, len(parts) + 1):
                    relative = ZONE_PATH_SEPARATOR.join(parts[:depth])
                    recursive = f"{name}{ZONE_PATH_SEPARATOR}{relative}"
                    if recursive in emitted:
                        continue
                    emitted.add(recursive)
                    nodes.append(
                        {
                            "value": parts[depth - 1],
                            "recursive_value": recursive,
                            "depth": depth,
                            "parent_value": parts[depth - 2] if depth > 1 else name,
                            "site_name": site_name,
                            "aliases": zone_aliases.get(relative, []),
                            # An ancestor level nobody typed inherits the
                            # building's standing -- it exists only because a
                            # deeper zone implied it, so it cannot be more
                            # confirmed than the entry it hangs from.
                            "source": zone_sources.get(relative, building_source),
                        }
                    )

        if nodes:
            by_site.setdefault(site_name, []).extend(nodes)
    return by_site


def document_from_locations(
    org_db: str, locations_by_site: Optional[Dict[str, Sequence[dict]]]
) -> Dict:
    """
    Build a document from the organization's own ``/taxonomy`` locations.

    The exact inverse of ``to_location_nodes``: ``depth == 0`` nodes become
    buildings, deeper ones become zones whose ``path`` is ``recursive_value``
    with the leading building segment removed, because the API prefixes the
    building and the document's zone paths are building-relative.

    ``aliases`` is always empty. That is not an oversight -- aliases are the one
    thing the taxonomy cannot supply and the whole reason the form exists, so
    the prefill deliberately stops where the human's work starts.

    Every entry is stamped ``origin: taxonomy``. It is a real vocabulary the
    matcher can use, but it has not been confirmed by anyone, so it does not get
    the trained-head rescue until someone edits it. See
    ``TAXONOMY_PREFILL_SOURCE``.

    Placeholders are skipped. For a site the organization never filled in, the
    taxonomy labels are literally ``TBD`` / ``TBD>Floor 04`` -- prefilling those
    would be worse than prefilling nothing, because a reviewer would then have
    to recognise and delete them rather than simply type.

    Site names are copied exactly as the API spells them. ``merge_locations``
    keys its outer dict on the raw site string, so a re-spelled site would open
    a second bucket instead of overlaying the API's own nodes.
    """
    doc = empty_document(org_db)
    for site_name, nodes in (locations_by_site or {}).items():
        buildings: List[Dict] = []
        by_name: Dict[str, Dict] = {}

        def entry_for(name: str) -> Optional[Dict]:
            """The building entry for ``name``, creating it on first sight."""
            key = normalize(name)
            if not key or is_placeholder(key):
                return None
            existing = by_name.get(key)
            if existing is None:
                existing = {
                    "name": name,
                    "aliases": [],
                    "zones": [],
                    "origin": ORIGIN_TAXONOMY,
                }
                by_name[key] = existing
                buildings.append(existing)
            return existing

        for node in nodes or []:
            if not isinstance(node, dict):
                continue
            recursive = str(node.get("recursive_value") or node.get("value") or "")
            parts = [p.strip() for p in recursive.split(ZONE_PATH_SEPARATOR) if p.strip()]
            if not parts:
                continue
            building = entry_for(parts[0])
            if building is None:
                continue
            relative = ZONE_PATH_SEPARATOR.join(parts[1:])
            if not relative:
                continue
            # to_location_nodes emits every ancestor as its own node, so the API
            # sends the same path repeatedly at increasing depth.
            if any(z["path"] == relative for z in building["zones"]):
                continue
            building["zones"].append(
                {"path": relative, "aliases": [], "origin": ORIGIN_TAXONOMY}
            )

        if buildings:
            doc["sites"].append({"site": str(site_name or ""), "buildings": buildings})
    return doc


def merge_locations(
    api_locations: Optional[Dict[str, List[dict]]],
    client_locations: Optional[Dict[str, List[dict]]],
) -> Dict[str, List[dict]]:
    """
    Overlay the client document on the API taxonomy.

    Keyed on (site, recursive_value) normalized, so a client entry for a
    building the taxonomy already knows **replaces** it rather than appearing
    twice. Replacement rather than field-merging is deliberate: the client node
    carries the same fields plus aliases, and it inherits ``source`` so the
    rescue path in ``building_classify`` can find it. A human asserting a
    building we already knew about is still a human assertion.
    """
    merged: Dict[str, List[dict]] = {
        site: list(nodes or []) for site, nodes in (api_locations or {}).items()
    }

    for site, nodes in (client_locations or {}).items():
        existing = merged.setdefault(site, [])
        index = {
            (normalize(n.get("site_name") or site), normalize(n.get("recursive_value"))): i
            for i, n in enumerate(existing)
        }
        for node in nodes or []:
            key = (
                normalize(node.get("site_name") or site),
                normalize(node.get("recursive_value")),
            )
            position = index.get(key)
            if position is None:
                index[key] = len(existing)
                existing.append(node)
            else:
                existing[position] = node
    return merged


def client_nodes_only(
    locations_by_site: Optional[Dict[str, List[dict]]],
) -> Dict[str, List[dict]]:
    """
    Keep only client-authored nodes, dropping sites left empty.

    This is what the trained-org rescue matches against: raw taxonomy names
    were measured rescuing 4 of 433 gated-out rows and getting all 4 wrong, so
    only the human-asserted subset is eligible there.
    """
    out: Dict[str, List[dict]] = {}
    for site, nodes in (locations_by_site or {}).items():
        kept = [n for n in nodes or [] if n.get("source") == CLIENT_SOURCE]
        if kept:
            out[site] = kept
    return out


def alias_map(doc) -> Dict[str, str]:
    """
    ``{normalized alias or name: canonical building name}``, for training.

    ``train_building_model`` runs a row's label through this so ``Eaton``,
    ``EN`` and ``Eaton Building`` collapse into one class instead of three.
    """
    if not isinstance(doc, dict):
        return {}
    mapping: Dict[str, str] = {}
    for site in doc.get("sites") or []:
        if not isinstance(site, dict):
            continue
        for building in site.get("buildings") or []:
            if not isinstance(building, dict):
                continue
            name = str(building.get("name") or "").strip()
            if not name:
                continue
            mapping.setdefault(normalize(name), name)
            for alias in _clean_list(building.get("aliases")):
                mapping.setdefault(normalize(alias), name)
    return mapping


def document_stats(doc) -> Dict:
    """Counts for the run log and the dialog's status line."""
    stats = {
        "sites": 0,
        "buildings": 0,
        "aliases": 0,
        "zones": 0,
        # Buildings still carrying the prefill's provenance, i.e. names the
        # organization supplied that nobody has confirmed yet. The dialog shows
        # this so "how much of this is really mine" is answerable at a glance.
        "from_taxonomy": 0,
        "captured_at": "",
    }
    if not isinstance(doc, dict):
        return stats
    stats["captured_at"] = str(doc.get("captured_at") or "")
    for site in doc.get("sites") or []:
        if not isinstance(site, dict):
            continue
        stats["sites"] += 1
        for building in site.get("buildings") or []:
            if not isinstance(building, dict):
                continue
            stats["buildings"] += 1
            if _read_origin(building) == ORIGIN_TAXONOMY:
                stats["from_taxonomy"] += 1
            stats["aliases"] += len(_clean_list(building.get("aliases")))
            zones = building.get("zones") or []
            stats["zones"] += len([z for z in zones if z])
            for zone in zones:
                if isinstance(zone, dict):
                    stats["aliases"] += len(_clean_list(zone.get("aliases")))
    return stats


# --------------------------------------------------------------------------
# Free-form parsing (the dictation / bulk-paste path)
# --------------------------------------------------------------------------

# Names starting with one of these are zones under the current building.
# Everything else at the same level is a building -- so "Tower A", "Crockford
# Wing" and "Block 3" stay buildings while "Floor 07" and "Basement" do not.
_ZONE_PREFIXES = (
    "floor",
    "level",
    "storey",
    "story",
    "basement",
    "sub basement",
    "subbasement",
    "roof",
    "penthouse",
    "mezzanine",
    "zone",
    "area",
    "room",
    "suite",
    "ward",
    "unit",
    "pod",
    "wing floor",
)
_ZONE_CODE = re.compile(r"^(?:l|lvl|b|fl|f)\s?\d{1,3}$")

_SITE_PREFIX = re.compile(r"^(?:site|campus)\b[:\-\s]+(.+)$", re.IGNORECASE)
_BUILDING_PREFIX = re.compile(r"^(?:building|bldg)\b[:\-\s]+(.+)$", re.IGNORECASE)
_ZONE_PREFIX_WORD = re.compile(r"^(?:zone)\b[:\-\s]+(.+)$", re.IGNORECASE)

_ALIAS_PHRASE = re.compile(
    r"[,;]?\s*(?:also\s+known\s+as|also\s+called|known\s+as|aka|a\.k\.a\.?|alias(?:es)?)\b[:\s]*(.+)$",
    re.IGNORECASE,
)
_PARENTHETICAL = re.compile(r"\(([^)]*)\)")
_ALIAS_SPLIT = re.compile(r"\s*(?:,|;|/|\bor\b|\band\b)\s*", re.IGNORECASE)
_BULLET = re.compile(r"^[\-\*•·–—]+\s*")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _looks_like_zone(name: str) -> bool:
    key = normalize(name)
    if not key:
        return False
    if _ZONE_CODE.match(key):
        return True
    return any(key == p or key.startswith(p + " ") for p in _ZONE_PREFIXES)


def _split_aliases(text: str) -> Tuple[str, List[str]]:
    """Pull ``(Eaton, EN)`` and ``also known as Eaton or EN`` off a name."""
    aliases: List[str] = []

    def _take(blob: str) -> None:
        for piece in _ALIAS_SPLIT.split(blob or ""):
            piece = piece.strip().strip("\"'.")
            if piece:
                aliases.append(piece)

    def _grab(match):
        _take(match.group(1))
        return " "

    text = _PARENTHETICAL.sub(_grab, text or "")
    match = _ALIAS_PHRASE.search(text)
    if match:
        _take(match.group(1))
        text = text[: match.start()]
    return re.sub(r"\s+", " ", text).strip(" ,;:-"), aliases


def _next_looks_like_zone(raw_lines: List[Tuple[int, str]], position: int) -> bool:
    """Whether the line after ``position`` names a zone."""
    if position + 1 >= len(raw_lines):
        return False
    following = raw_lines[position + 1][1].rstrip(". ")
    if ZONE_PATH_SEPARATOR in following or _SITE_PREFIX.match(following):
        return False
    if _BUILDING_PREFIX.match(following):
        return False
    if _ZONE_PREFIX_WORD.match(following):
        return True
    name, _aliases = _split_aliases(following)
    return _looks_like_zone(name)


def _indent_of(raw_line: str) -> int:
    width = 0
    for char in raw_line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4
        else:
            break
    return width


# ── spoken phrasing ────────────────────────────────────────────────────────
#
# What a person dictating actually says, as opposed to the keyword script the
# form teaches. Measured against the parser before this existed, EVERY natural
# phrasing failed: "Site is Colchester" produced a site literally named "is
# Colchester", because _SITE_PREFIX takes everything after the keyword, and
# "The site is Riverside Campus" produced one site named after the whole
# sentence, because the keyword was not at the start of the line.
#
# This is a closed grammar -- six keywords and a handful of linking words -- so
# it is patterns rather than a parser. Measured against a spaCy dependency
# parse on nineteen cases the two tied at 12/19: spaCy won two novel phrasings
# and lost two it should not have, including turning a bare "Floor 07" into a
# zone called "07". The hard part here was never English syntax, it is knowing
# that a proper noun after "building" is a building name, and that is a rule
# either way.
_SPOKEN_KEYWORDS = {
    "site": "Site", "campus": "Site", "location": "Site",
    "building": "Building", "bldg": "Building", "block": "Building",
    "zone": "Zone",
}
_SPOKEN_WORDS = "|".join(sorted(_SPOKEN_KEYWORDS, key=len, reverse=True))
# Plural-tolerant: people say "zones A and B" and "the buildings are".
# A bare ``zone\b`` does not match "zones", which is how a spoken zone
# list slipped past the rewriter and landed in the tree as a building.
# ``campus`` needs the bare-word branch, since it already ends in s.
_SPOKEN_WORD_GROUP = r"(" + _SPOKEN_WORDS + r")(?:s\b|\b)"

# Words a speaker puts in front of the keyword, and the ones between the
# keyword and the name. Both optional: "Site: X" and "Site X" still work, which
# is what keeps this backwards compatible with every shape the form teaches.
_SPOKEN_FILLER = r"(?:and|so|ok|okay|now|then|next|also|alright|um|uh|with)?\s*"
_SPOKEN_ARTICLE = r"(?:the|a|an|our|this|that|its|another)?\s*"
# "us" is Voice Typing mishearing "is" -- "building us Northgate". Lowercase
# only, because that is how a mishearing arrives and an acronym does not:
# "building US Bank Tower" must keep the US.
_SPOKEN_LINK = (
    r"(?:\s+(?:is|are|was|were|will\s+be|would\s+be|should\s+be|(?-i:us)))?"
    r"(?:\s+(?:called|named|labelled|labeled))?\s*[:\-,]?\s+"
)

_SPOKEN_LEADING = re.compile(
    r"^\s*" + _SPOKEN_FILLER + _SPOKEN_ARTICLE
    + _SPOKEN_WORD_GROUP + _SPOKEN_LINK + r"(.+)$",
    re.IGNORECASE,
)
# "there is a building called X" / "we have a site named X"
_SPOKEN_INVERTED = re.compile(
    r"^\s*" + _SPOKEN_FILLER
    + r"(?:there\s+is|there's|we\s+have|i\s+have|add|include)\s+"
    + _SPOKEN_ARTICLE + _SPOKEN_WORD_GROUP + r"\s+(?:called|named|is)\s+(.+)$",
    re.IGNORECASE,
)
# "the name of the building is X"
_SPOKEN_NAME_OF = re.compile(
    r"^\s*" + _SPOKEN_FILLER + r"(?:the\s+)?name\s+of\s+" + _SPOKEN_ARTICLE
    + _SPOKEN_WORD_GROUP + r"\s+is\s+(.+)$",
    re.IGNORECASE,
)
# A statement plainly starting mid-sentence: a keyword and then its linking
# verb -- "building is", "zones are", "site:". Where nothing else marks the
# boundary, the verb is demanded, because a bare keyword mid-sentence is part
# of a name: "Site Services Building", "Block A Annex".
_SPOKEN_STATEMENT_AHEAD = (
    r"(?:(?:the|a|an|our|this|that|its|another)\s+)?"
    r"(?:" + _SPOKEN_WORDS + r")s?"
    r"(?:\s+(?:is|are|was|were|(?-i:us))\b|\s*:)"
)
# ...but never straight after a word that belongs to that statement, or "The
# site is X" splits into "The" and "site is X". One fixed-width lookbehind per
# word, since the re module will not take an alternation of mixed lengths.
_SPOKEN_LEAD_IN = "".join(
    r"(?<!\b%s)" % word
    for word in (
        "the", "a", "an", "our", "this", "that", "its", "another", "of",
        "and", "so", "ok", "okay", "now", "then", "next", "also", "alright",
        "um", "uh", "with",
    )
)
# Where one spoken statement ends and the next begins. Dictation arrives
# unpunctuated, so "and" has to serve -- but ONLY before another statement.
# "zones A and B" is a list, and the lookahead is what keeps it one.
#
# Reported: "site is abc, building is xyz and zones are A, B" was one site
# named after the whole sentence. A comma did not end a statement, nor did
# nothing at all -- which is how Voice Typing often types -- and "and zones"
# slipped past a lookahead that only knew the singular.
_SPOKEN_CLAUSE = re.compile(
    r"(?:[,;]?\s+and\s+(?=" + _SPOKEN_ARTICLE + r"(?:" + _SPOKEN_WORDS + r")(?:s\b|\b)"
    r"|(?:there\s+is|there's|we\s+have|i\s+have))"
    r"|(?:\s*[,;]\s*|(?<=\S)" + _SPOKEN_LEAD_IN + r"\s+)(?=" + _SPOKEN_STATEMENT_AHEAD + r")"
    r"|\s+(?=with\s+zones?\b))",
    re.IGNORECASE,
)
# "zones are A, B, etc" -- a list trailing off is not a zone called "etc".
_SPOKEN_ETC = re.compile(
    r"[,;\s]*\b(?:etc|et\s*cetera|etcetera|and\s+so\s+on)\b\.?\s*$", re.IGNORECASE
)
_SPOKEN_ZONE_LIST = re.compile(
    r"^\s*(?:with\s+)?zones?" + _SPOKEN_LINK + r"(.+)$", re.IGNORECASE
)
_SPOKEN_LIST_SPLIT = re.compile(r"\s*(?:,|;|\band\b)\s*", re.IGNORECASE)


def speech_to_outline(text) -> Tuple[str, List[str]]:
    """
    Rewrite spoken phrasing into the outline ``parse_freeform`` already reads.

    A pre-pass, not a second parser. Anything it does not recognise is passed
    through byte for byte, so every shape that worked before still works: the
    seven the form supports -- keyword, colon, ``A > B > C`` paths, indented
    pastes, bullets, flat lists and the shipped example -- were measured
    parsing to identical documents through this function.

    Returns ``(outline, notes)``. The notes say what it heard, in the client's
    own words, because a rewrite the user cannot see is a rewrite they cannot
    correct.

    What was heard is shown as the structure, not the keywords -- indented,
    with no "Site:" labels -- whenever that reads back into exactly the same
    tree. See ``_indented_outline``.
    """
    notes: List[str] = []
    out: List[str] = []
    # The same lines again, as (level, name) for a statement it recognised and
    # (None, line) for one passed through, so they can be laid out as a tree.
    heard: List[Tuple[Optional[str], str]] = []
    for raw_line in str(text or "").splitlines():
        if not raw_line.strip():
            out.append(raw_line)
            heard.append((None, raw_line))
            continue
        # Indentation is meaningful to the parser, so a rewritten line keeps
        # the indent of the line it came from.
        indent = raw_line[: len(raw_line) - len(raw_line.lstrip())]
        for sentence in _SENTENCE_SPLIT.split(raw_line.strip()):
            for clause in _SPOKEN_CLAUSE.split(sentence):
                clause = clause.strip().rstrip(". ")
                if not clause:
                    continue
                kind = name = None
                for pattern in (
                    _SPOKEN_LEADING, _SPOKEN_INVERTED, _SPOKEN_NAME_OF
                ):
                    match = pattern.match(clause)
                    if match:
                        kind = _SPOKEN_KEYWORDS[match.group(1).lower()]
                        name = _SPOKEN_ETC.sub("", match.group(2)).strip().rstrip(",;: ")
                        break
                if kind is None or not name:
                    out.append(indent + clause)
                    heard.append((None, indent + clause))
                    continue
                # "with zones A and B" is two zones. Only ever split after an
                # explicit zone keyword, so a building called "Smith and Jones
                # Wing" keeps its name.
                if kind == "Zone" and _SPOKEN_ZONE_LIST.match(clause):
                    parts = [
                        piece.strip()
                        for piece in _SPOKEN_LIST_SPLIT.split(name)
                        if piece.strip()
                    ]
                    if len(parts) > 1:
                        for piece in parts:
                            out.append("%sZone: %s" % (indent, piece))
                            heard.append(("Zone", piece))
                        notes.append(
                            'Heard %d zones in "%s"' % (len(parts), clause)
                        )
                        continue
                out.append("%s%s: %s" % (indent, kind, name))
                heard.append((kind, name))
                notes.append('Heard "%s" as %s: %s' % (clause, kind, name))
    outline = "\n".join(out)
    # A line it did not recognise gets its level from the parser's reading of
    # the name -- "Floor 07" is a zone -- which an indented layout cannot show:
    # flat beside an outline, it would sit at the site's level. Only in text
    # that is indented already (a second dictation under the outline the last
    # parse produced) do those lines carry their level with them.
    unplaced = any(level is None and value.strip() for level, value in heard)
    indented_already = any(
        line[:1] in (" ", "\t") and line.strip() for line in str(text or "").splitlines()
    )
    # Typed labels are left as typed: whoever wrote "Site: X" chose that form.
    if (
        notes
        and outline.strip() != str(text or "").strip()
        and (not unplaced or indented_already)
    ):
        indented = _indented_outline(heard)
        if _labels_can_go(outline, indented):
            outline = indented
    return outline, notes


_OUTLINE_INDENT = "    "
_OUTLINE_DEPTH = {"Site": 0, "Building": 1, "Zone": 2}


def _indented_outline(heard: List[Tuple[Optional[str], str]]) -> str:
    """
    The statements laid out as the tree they describe, keywords dropped.

    Each level gets a fixed indent however it was spoken, so a second dictation
    lines up under what is already in the box. Short names go in brackets --
    "Northgate (NG)" -- the shape the parser reads them from anyway.
    """
    lines = []
    for level, value in heard:
        if level is None:
            lines.append(value)
            continue
        name, aliases = _split_aliases(value)
        shown = "%s (%s)" % (name, ", ".join(aliases)) if name and aliases else name or value
        lines.append(_OUTLINE_INDENT * _OUTLINE_DEPTH[level] + shown)
    return "\n".join(lines)


def _labels_can_go(labelled: str, indented: str) -> bool:
    """
    Whether the outline can be shown without its "Site:" labels.

    Without its label, indentation is all a line has to say what it is, and a
    bare line gets a guess: one that looks like a zone ("Level 2 Annex", "B1")
    is read as one, and a building with no site above it is read as a site. So
    the labels only go when the tree comes out identical -- parsed stripped,
    because that is how the dialog hands the box to the parser -- and when the
    parser had nothing to warn about: a line it could not place keeps the label
    that says what it was heard as, since that is the clue for fixing it.
    """
    first, first_warnings = parse_freeform(labelled.strip())
    if first_warnings:
        return False
    second, second_warnings = parse_freeform(indented.strip())
    return not second_warnings and first["sites"] == second["sites"]


def parse_freeform(text) -> Tuple[Dict, List[str]]:
    """
    Turn dictated or pasted text into a bifurcation document.

    This is a guess and it is meant to be. Dictation arrives as a paragraph and
    nobody tabs through forty fields by voice, so the parser gets the client
    most of the way there and the dialog's tree is where the guess gets
    corrected. Warnings name every line it was unsure about.

    Understood shapes:

    * indentation or bullets -- site, then building, then nested zones
    * ``Site X`` / ``Building Y`` / ``Zone Z`` keyword prefixes
    * ``A > B > C`` paths
    * ``(Eaton, EN)`` and ``also known as Eaton or EN`` aliases
    * sentences, so a single dictated paragraph works
    """
    warnings: List[str] = []
    sites: List[Dict] = []
    by_site: Dict[str, Dict] = {}
    current_site: Optional[Dict] = None
    current_building: Optional[Dict] = None
    # Indent width of the line that introduced the current building, so a
    # deeper line is one of its zones and an equal one is its sibling.
    building_indent: Optional[int] = None
    zone_stack: List[Tuple[int, str]] = []

    def _site(name: str) -> Dict:
        key = normalize(name)
        if key not in by_site:
            entry = {"site": name.strip(), "buildings": []}
            by_site[key] = entry
            sites.append(entry)
        return by_site[key]

    def _add_building(name: str, aliases: List[str]) -> Dict:
        nonlocal current_site
        if current_site is None:
            current_site = _site("")
            warnings.append(
                f"{name!r} has no site above it; filed under a blank site"
            )
        for existing in current_site["buildings"]:
            if normalize(existing["name"]) == normalize(name):
                existing["aliases"].extend(aliases)
                return existing
        entry = {"name": name, "aliases": list(aliases), "zones": []}
        current_site["buildings"].append(entry)
        return entry

    def _add_zone(name: str, aliases: List[str], indent: int) -> None:
        if current_building is None:
            warnings.append(f"{name!r} looks like a zone but no building was named yet")
            return
        while zone_stack and zone_stack[-1][0] >= indent:
            zone_stack.pop()
        parts = [p for _i, p in zone_stack] + [name]
        path = ZONE_PATH_SEPARATOR.join(parts)
        if path not in [z["path"] for z in current_building["zones"]]:
            current_building["zones"].append({"path": path, "aliases": list(aliases)})
        zone_stack.append((indent, name))

    raw_lines: List[Tuple[int, str]] = []
    for raw_line in str(text or "").splitlines():
        if not raw_line.strip():
            continue
        indent = _indent_of(raw_line)
        body = _BULLET.sub("", raw_line.strip())
        if not body:
            continue
        pieces = [p for p in _SENTENCE_SPLIT.split(body) if p.strip()]
        for offset, piece in enumerate(pieces):
            # Sentences on one physical line share its indent; only the first
            # can be the one that set it.
            raw_lines.append((indent if offset == 0 else indent, piece.strip()))

    # Does this text use indentation at all?
    #
    # It decides what a bare line at column 0 means. In an indented paste,
    # column 0 is the SITE level, so a second one starts a new site -- without
    # this, "Princess Margaret" after an indented Toronto General block became a
    # *building* under Toronto General. In a flat list with no indentation
    # anywhere, the first line is the site and the rest are its buildings.
    uses_indent = any(indent > 0 for indent, _ in raw_lines)

    for position, (indent, line) in enumerate(raw_lines):
        line = line.rstrip(". ")
        if not line:
            continue

        # A full path is unambiguous, so it resets the context outright.
        if ZONE_PATH_SEPARATOR in line:
            segments = [s.strip() for s in line.split(ZONE_PATH_SEPARATOR) if s.strip()]
            if not segments:
                warnings.append(f"could not read {line!r}")
                continue
            if len(segments) >= 3 or normalize(segments[0]) in by_site:
                site_name, segments = segments[0], segments[1:]
                current_site = _site(site_name)
            if not segments:
                current_building, building_indent = None, None
                zone_stack = []
                continue
            name, aliases = _split_aliases(segments[0])
            current_building = _add_building(name, aliases)
            building_indent = indent
            zone_stack = []
            for depth, segment in enumerate(segments[1:]):
                zone_name, zone_aliases = _split_aliases(segment)
                if zone_name:
                    _add_zone(zone_name, zone_aliases, indent + depth + 1)
            continue

        site_match = _SITE_PREFIX.match(line)
        if site_match:
            name, _aliases = _split_aliases(site_match.group(1))
            current_site = _site(name)
            current_building, building_indent = None, None
            zone_stack = []
            continue

        building_match = _BUILDING_PREFIX.match(line)
        if building_match:
            name, aliases = _split_aliases(building_match.group(1))
            if name:
                current_building = _add_building(name, aliases)
                building_indent = indent
                zone_stack = []
            continue

        zone_match = _ZONE_PREFIX_WORD.match(line)
        if zone_match:
            name, aliases = _split_aliases(zone_match.group(1))
            if name:
                _add_zone(name, aliases, max(indent, (building_indent or 0) + 1))
            continue

        name, aliases = _split_aliases(line)
        if not name:
            warnings.append(f"could not read {line!r}")
            continue

        deeper = building_indent is not None and indent > building_indent

        # A second column-0 name in an indented document is another site.
        if (
            uses_indent
            and indent == 0
            and current_site is not None
            and not _looks_like_zone(name)
        ):
            current_site = _site(name)
            current_building, building_indent = None, None
            zone_stack = []
            continue

        if current_site is None and not deeper and not _looks_like_zone(name):
            # The first bare line is normally the site -- that is the shape of
            # an indented paste. But if a zone follows it directly, it was a
            # building all along ("Eaton Building / Floor 07"), and reading it
            # as a site would throw away both lines.
            if not _next_looks_like_zone(raw_lines, position):
                current_site = _site(name)
                current_building, building_indent = None, None
                zone_stack = []
                continue

        if _looks_like_zone(name) or (deeper and current_building is not None):
            if current_building is None:
                warnings.append(
                    f"{name!r} looks like a zone but no building was named yet"
                )
                continue
            _add_zone(name, aliases, indent if deeper else (building_indent or 0) + 1)
            continue

        current_building = _add_building(name, aliases)
        building_indent = indent
        zone_stack = []

    doc = empty_document("")
    doc["sites"] = sites
    return doc, warnings
