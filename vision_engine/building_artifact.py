"""
Shared building/zone artifact schema and feature construction.

Imported by BOTH ``scripts/train_building_model.py`` and the inference path so
the feature string can never drift between them -- a drift there degrades
predictions silently, with no error to notice. This mirrors
``model_artifact.build_feature_text`` for the discipline model.

Two things differ from the discipline artifact, both forced by the data:

* Building names are organization-specific ("Mercedes-Benz Stadium",
  "Kingston General Buildings"), so heads are stored **per org** rather than as
  one generic cross-org model.
* The artifact carries its own ``features`` tuple and inference builds the input
  string from exactly that list. When OCR text later joins the training corpus,
  a retrained artifact declares the longer tuple and inference starts feeding
  OCR with no code change -- while an older artifact keeps working unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

BUILDING_ARTIFACT_SCHEMA_VERSION = 1

# Field order is part of the contract. Anything appended here (e.g. "ocr_text")
# must be appended at the END so old artifacts keep the same prefix.
#
# "project" is the org export's Projects cell -- "21-031 - Victoria Hospital
# Emergency Department Renovation". Project names very often name the building
# outright ("Shaver Site Information Systems Centre 2002" -> "Information
# Systems Centre"), which is worth +12.8 points of accuracy, the largest single
# gain measured on this model.
BUILDING_FEATURE_FIELDS: Tuple[str, ...] = (
    "description",
    "drawing_number",
    "site",
    "project",
)

# The API returns location labels as ancestor paths: "Eaton>Floor 07>Central".
ZONE_PATH_SEPARATOR = ">"
# Excel exports flatten the hierarchy into one cell: "Eaton;Floor 07;Central".
EXPORT_SEPARATOR = ";"

DEFAULT_BUILDING_THRESHOLD = 0.80
MAX_ZONES = 6


def build_building_feature_text(
    fields: Dict[str, Any],
    feature_order: Sequence[str] = BUILDING_FEATURE_FIELDS,
) -> str:
    """
    Return the model input string for one row.

    ``fields`` is a plain dict keyed by the names in ``feature_order``; a name
    the caller did not supply contributes an empty slot rather than shifting
    every later field left, which would silently misalign the whole string.
    """
    parts = []
    for name in feature_order or BUILDING_FEATURE_FIELDS:
        value = fields.get(name)
        parts.append("" if value is None else str(value))
    return " | ".join(parts)


def zone_leaf_names(zone_paths: Iterable[str]) -> List[str]:
    """
    Flatten building-relative zone paths to the leaf names, hierarchy order.

    ``["Floor 07", "Floor 07>Central", "Floor 07>South"]`` becomes
    ``["Floor 07", "Central", "South"]`` -- shallowest first, duplicates
    dropped. That ordering is what reproduces the ``Eaton;Floor 07;Central;South``
    shape of the existing ``Buildings`` column in org Excel exports.
    """
    ordered = sorted(
        (str(path or "").strip() for path in zone_paths or []),
        key=lambda path: path.count(ZONE_PATH_SEPARATOR),
    )
    leaves: List[str] = []
    seen = set()
    for path in ordered:
        if not path:
            continue
        leaf = path.split(ZONE_PATH_SEPARATOR)[-1].strip()
        key = leaf.casefold()
        if leaf and key not in seen:
            seen.add(key)
            leaves.append(leaf)
    return leaves


def combine_building_and_zones(building: str, zone_paths: Iterable[str]) -> str:
    """Render one export cell: ``"Eaton;Floor 07;Central;South"``."""
    building = str(building or "").strip()
    if not building:
        return ""
    return EXPORT_SEPARATOR.join([building, *zone_leaf_names(zone_paths)])


@dataclass
class OrgBuildingHeads:
    """The trained heads for a single organization."""

    org_db: str
    building_pipeline: Any
    zone_pipeline: Any
    zone_labels: List[str]
    rows_trained: int
    metrics: Dict[str, float]
    # Lowest confidence that still met the training run's target precision for
    # this org, measured on project-grouped CV. One flat threshold cannot serve
    # organizations whose accuracy ranges from 42% to 93%: it throws away most
    # of a good org's rows while still letting a weak org's guesses through.
    # None means "no reliable estimate" — fall back to the caller's threshold.
    threshold: Optional[float] = None
    # Lowest one-vs-rest margin at which this org's zone SET met the training
    # run's target precision. The zone head shipped with no gate at all until
    # BENZ-004355 showed what that costs: five zones written on margins as low
    # as +0.0004, none of them anywhere in the row's text.
    #
    # Defaults to None so an artifact trained before this existed still loads
    # and simply falls back to the config floor.
    zone_threshold: Optional[float] = None


@dataclass
class BuildingBundle:
    schema_version: int
    model_version: str
    trained_at: str
    features: Tuple[str, ...]
    recommended_threshold: float
    orgs: Dict[str, OrgBuildingHeads]  # keyed by casefolded org_db

    def for_org(self, org_db: str) -> Optional[OrgBuildingHeads]:
        """Return the heads trained for this org, or None when untrained."""
        key = str(org_db or "").strip().casefold()
        if not key:
            return None
        return self.orgs.get(key)

    def trained_orgs(self) -> List[str]:
        return sorted(head.org_db for head in self.orgs.values())


def bundle_from_dict(payload: Any) -> Optional[BuildingBundle]:
    """
    Build a BuildingBundle from a loaded artifact, or None when unreadable.

    Returning None rather than raising is deliberate: an unreadable artifact
    must leave the Building column blank, never crash a classification run.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != BUILDING_ARTIFACT_SCHEMA_VERSION:
        return None

    raw_orgs = payload.get("orgs")
    if not isinstance(raw_orgs, dict):
        return None

    heads: Dict[str, OrgBuildingHeads] = {}
    for org_db, entry in raw_orgs.items():
        if not isinstance(entry, dict) or entry.get("building_pipeline") is None:
            continue
        key = str(org_db or "").strip().casefold()
        if not key:
            continue
        raw_threshold = entry.get("threshold")
        try:
            threshold = None if raw_threshold is None else float(raw_threshold)
        except (TypeError, ValueError):
            threshold = None
        raw_zone = entry.get("zone_threshold")
        try:
            zone_threshold = None if raw_zone is None else float(raw_zone)
        except (TypeError, ValueError):
            zone_threshold = None
        heads[key] = OrgBuildingHeads(
            org_db=str(org_db).strip(),
            building_pipeline=entry["building_pipeline"],
            zone_pipeline=entry.get("zone_pipeline"),
            zone_labels=list(entry.get("zone_labels") or []),
            rows_trained=int(entry.get("rows_trained", 0) or 0),
            metrics=dict(entry.get("metrics") or {}),
            threshold=threshold,
            zone_threshold=zone_threshold,
        )
    if not heads:
        return None

    try:
        return BuildingBundle(
            schema_version=payload["schema_version"],
            model_version=str(payload["model_version"]),
            trained_at=str(payload.get("trained_at", "")),
            features=tuple(payload.get("features") or BUILDING_FEATURE_FIELDS),
            recommended_threshold=float(
                payload.get("recommended_threshold", DEFAULT_BUILDING_THRESHOLD)
            ),
            orgs=heads,
        )
    except (KeyError, TypeError, ValueError):
        return None
