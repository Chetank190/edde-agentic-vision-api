"""
Load the trained model artifact bundled offline with the app.

The model ships in ``lib/`` alongside ``keywords.csv`` and the rules spec, and
is packaged into the exe by ``build.py`` (which bundles the whole ``lib``
folder). There is no download, no API call, and no network dependency of any
kind -- the classifier works fully offline.

Every failure here returns None, which makes the classifier fall back to the
rules engine. Nothing in this module may raise into a classification run.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib

from ._paths import resource_path

from .model_artifact import ModelBundle, bundle_from_dict

logger = logging.getLogger(__name__)

MODEL_FILENAME = "discipline_model.joblib"


def bundled_model_path() -> Path:
    """
    Location of the bundled artifact.

    ``resource_path`` prefers a file beside the exe over the PyInstaller
    extraction folder, so an operator can drop in a newer model without
    rebuilding.
    """
    return Path(resource_path("lib", MODEL_FILENAME))


def load_bundled_model(path: Optional[Path] = None) -> Optional[ModelBundle]:
    """Load and validate the bundled artifact, or None when unusable."""
    target = Path(path) if path is not None else bundled_model_path()
    if not target.exists():
        logger.info("No bundled model at %s; using rules engine", target)
        return None
    try:
        payload = joblib.load(target)
    except Exception as exc:
        logger.warning(
            "Model artifact unreadable at %s (%s); using rules engine",
            target,
            type(exc).__name__,
        )
        return None
    bundle = bundle_from_dict(payload)
    if bundle is None:
        logger.warning(
            "Model artifact at %s has an unsupported schema; using rules engine",
            target,
        )
    return bundle
