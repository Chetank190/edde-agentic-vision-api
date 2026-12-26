"""Where this folder's copy of EDDE's engine finds its files: in this folder.

EDDE's ``discipline_engine/_paths.py`` resolves everything from edde-api's root. This copy lives at
``<this folder>/vision_engine/`` and resolves from ``<this folder>``: ``config.ini``, ``lib/*.joblib``,
``lib/keywords.csv``, the rules spec, ``.env`` and ``building_bifurcation/`` (gitignored data, copied once by
scripts/port_edde.py --data; mounted in the container).
"""
from __future__ import annotations

import sys
from pathlib import Path

VISION_ROOT = Path(__file__).resolve().parents[1]


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_root() -> Path:
    return VISION_ROOT


def resource_path(*parts: str) -> Path:
    return app_root().joinpath(*parts)
