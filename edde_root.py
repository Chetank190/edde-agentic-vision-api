"""Old runs' paths, after this folder moved out of edde-api.

This folder used to live inside edde-api (``edde-api/edde-vision``). Since 2026-12-14 it is its own folder
(``edde-agentic-vision-api``), and since 2026-12-17 it no longer needs edde-api at all (scripts/port_edde.py,
vision_engine/PORTED.md). Runs made in the old layout store absolute paths into ``...\\edde-api\\edde-vision\\...``
(``Image Path``, the server entry's work folders):

- ``relocate`` maps such a path to the same file in this folder;
- ``legacy_alias`` gives the old form of a path in this folder, which is what the Document Intelligence cache of
  those runs is keyed on (the old root is passed in: ``config.LEGACY_EDDE_ROOT``, only a name, never read).
"""

import os
import re
from typing import Optional

VISION_ROOT = os.path.dirname(os.path.abspath(__file__))
LEGACY_DIR = "edde-vision"  # this folder's name inside edde-api before the move
_LEGACY_PREFIX = re.compile(r"^.*?[\\/]edde-api[\\/]edde-vision(?=[\\/]|$)", re.IGNORECASE)


def relocate(path: str, vision_root: str = VISION_ROOT) -> str:
    """An old run's path into ``edde-api/edde-vision`` as the same file in ``vision_root``, when the stored path is
    gone and the file is there. Any other path (or one that still exists) comes back unchanged."""
    if not path or os.path.exists(path):
        return path
    m = _LEGACY_PREFIX.match(str(path))
    if not m:
        return path
    rest = [p for p in re.split(r"[\\/]", str(path)[m.end():]) if p]
    moved = os.path.join(vision_root, *rest)
    return moved if os.path.exists(moved) else path


def legacy_alias(path: str, edde_root: str, vision_root: str = VISION_ROOT) -> Optional[str]:
    """The old-layout form (``<edde_root>/edde-vision/...``) of a path inside ``vision_root``; None for a path
    outside it, or when this folder still is ``<edde_root>/edde-vision``."""
    if not path:
        return None
    full = os.path.normcase(os.path.abspath(path))
    root = os.path.normcase(os.path.abspath(vision_root))
    old_root = os.path.normcase(os.path.abspath(os.path.join(edde_root, LEGACY_DIR)))
    if old_root == root or not (full == root or full.startswith(root + os.sep)):
        return None
    return os.path.join(edde_root, LEGACY_DIR, os.path.relpath(os.path.abspath(path), os.path.abspath(vision_root)))
