"""
Shared model-artifact schema and feature construction.

Imported by BOTH the training script and the inference path so the feature
string can never drift between them -- a drift there degrades predictions
silently, with no error to notice.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

ARTIFACT_SCHEMA_VERSION = 1


def build_feature_text(title, drawing_number, site) -> str:
    """Return the model input string. Field order is part of the contract."""
    parts = (title, drawing_number, site)
    return " | ".join("" if p is None else str(p) for p in parts)


@dataclass
class ModelBundle:
    schema_version: int
    model_version: str
    trained_at: str
    rows_trained: int
    orgs: list
    discipline_pipeline: Any
    sub_discipline_pipeline: Any
    sub_discipline_labels: list
    metrics: dict
    recommended_threshold: float


def bundle_from_dict(payload: Any) -> Optional[ModelBundle]:
    """
    Build a ModelBundle from a loaded artifact, or None when unreadable.

    Returning None rather than raising is deliberate: an unreadable artifact
    must degrade to the rules engine, never crash a classification run.
    """
    if not isinstance(payload, dict):
        return None
    if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        return None
    try:
        return ModelBundle(
            schema_version=payload["schema_version"],
            model_version=str(payload["model_version"]),
            trained_at=str(payload.get("trained_at", "")),
            rows_trained=int(payload.get("rows_trained", 0)),
            orgs=list(payload.get("orgs") or []),
            discipline_pipeline=payload["discipline_pipeline"],
            sub_discipline_pipeline=payload.get("sub_discipline_pipeline"),
            sub_discipline_labels=list(payload.get("sub_discipline_labels") or []),
            metrics=dict(payload.get("metrics") or {}),
            recommended_threshold=float(payload.get("recommended_threshold", 0.60)),
        )
    except (KeyError, TypeError, ValueError):
        return None
