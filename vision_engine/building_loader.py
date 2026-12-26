"""
Load the trained building/zone artifact bundled offline with the app.

The artifact ships in ``lib/`` alongside ``discipline_model.joblib``, and is
packaged into the exe by ``build.py`` (which bundles the whole ``lib`` folder).
There is no download, no API call, and no network dependency of any kind.

Every failure here returns None, which leaves the Building column blank.
Nothing in this module may raise into a classification run.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib

from ._paths import resource_path

from .building_artifact import BuildingBundle, bundle_from_dict

logger = logging.getLogger(__name__)

BUILDING_MODEL_FILENAME = "building_model.joblib"


def bundled_building_model_path() -> Path:
    """
    Location of the bundled artifact.

    ``resource_path`` prefers a file beside the exe over the PyInstaller
    extraction folder, so an operator can drop in a newer model without
    rebuilding.
    """
    return Path(resource_path("lib", BUILDING_MODEL_FILENAME))


def load_bundled_building_model(
    path: Optional[Path] = None,
) -> Optional[BuildingBundle]:
    """Load and validate the bundled artifact, or None when unusable."""
    target = Path(path) if path is not None else bundled_building_model_path()
    if not target.exists():
        logger.info("No bundled building model at %s; Building stays blank", target)
        return None
    try:
        payload = joblib.load(target)
    except Exception as exc:
        logger.warning(
            "Building artifact unreadable at %s (%s); Building stays blank",
            target,
            type(exc).__name__,
        )
        return None
    bundle = bundle_from_dict(payload)
    if bundle is None:
        logger.warning(
            "Building artifact at %s has an unsupported schema; Building stays blank",
            target,
        )
    return bundle


RANKER_FILENAME = "building_ranker.joblib"


def bundled_ranker_path() -> Path:
    return Path(resource_path("lib", RANKER_FILENAME))


def load_bundled_ranker(path: Optional[Path] = None):
    """
    Load the cross-org candidate ranker, or None when it is not there.

    Absent is the normal case, not an error: the ranker only ships if it beat
    the rules matcher on leave-one-org-out, and an install without it simply
    keeps using building_zeroshot.
    """
    target = Path(path) if path is not None else bundled_ranker_path()
    if not target.exists():
        logger.info("No building ranker at %s; the rules matcher stays in use", target)
        return None
    try:
        payload = joblib.load(target)
    except Exception as exc:
        logger.warning(
            "Building ranker unreadable at %s (%s); the rules matcher stays in use",
            target,
            type(exc).__name__,
        )
        return None
    if not isinstance(payload, dict) or payload.get("model") is None:
        logger.warning("Building ranker at %s has no model; ignoring it", target)
        return None
    logger.info(
        "Building ranker loaded | version=%r loo_coverage=%.3f loo_precision=%.3f",
        payload.get("model_version", ""),
        (payload.get("metrics") or {}).get("leave_one_org_out_coverage", 0.0),
        (payload.get("metrics") or {}).get("leave_one_org_out_precision", 0.0),
    )
    return payload
