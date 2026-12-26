"""Hand labels, one JSON per sheet in ``bench/labels/``.

    {
      "uid": "UHN-000026",
      "file": "D:/.../UHN-000026.pdf",        # absolute, or relative to edde-api
      "page": 0,
      "fields": {"document_number": "A-TGH 101", "title": "PROCEDURE ROOM 2NU293"},
      "symbols": {"FB": {"count": 3, "boxes": [[x0, y0, x1, y1], ...]}},   # optional
      "dimensions": [{"text": "974", "mm": 974}],                             # optional
      "source": "EDDE_DocNumber_Test/manifest.csv"
    }

``symbols`` boxes are page fractions; without boxes only the count is scored.
"""

import glob
import json
import os
import re
from typing import Dict, List, Optional

import config


def load_labels(labels_dir: str = config.LABELS_DIR, uids: Optional[List[str]] = None) -> List[dict]:
    out = []
    for path in sorted(glob.glob(os.path.join(labels_dir, "*.json"))):
        with open(path, encoding="utf-8") as fh:
            lab = json.load(fh)
        if uids and lab.get("uid") not in uids:
            continue
        lab["_label_path"] = path
        out.append(lab)
    return out


def resolve_file(lab: dict) -> str:
    f = lab["file"]
    return f if os.path.isabs(f) else os.path.join(config.EDDE_REFERENCE_ROOT, f)  # EDDE's test drawings


def save_label(lab: dict, labels_dir: str = config.LABELS_DIR) -> str:
    os.makedirs(labels_dir, exist_ok=True)
    path = os.path.join(labels_dir, f"{lab['uid']}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in lab.items() if not k.startswith("_")}, fh, indent=2)
    return path


# -- scoring ------------------------------------------------------------------------------

def squash(s) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(s or "").upper())


def _tokens(s) -> List[str]:
    return [t for t in re.split(r"[^0-9A-Z]+", str(s or "").upper()) if t]


def token_f1(pred, gold) -> float:
    p, g = _tokens(pred), _tokens(gold)
    if not p or not g:
        return 0.0
    gs = list(g)
    hit = 0
    for t in p:
        if t in gs:
            gs.remove(t)
            hit += 1
    if not hit:
        return 0.0
    prec, rec = hit / len(p), hit / len(g)
    return 2 * prec * rec / (prec + rec)


TITLE_F1 = 0.7


def is_right(field: str, pred, gold) -> Optional[bool]:
    """None when there is no label for the field."""
    if gold is None or str(gold).strip() == "":
        return None
    if pred is None or str(pred).strip() in ("", "None", "null"):
        return False
    if field == "title":
        return token_f1(pred, gold) >= TITLE_F1
    return squash(pred) == squash(gold)
