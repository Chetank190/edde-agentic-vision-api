"""PDF text and vector paths inside a region, in page fractions.

The text layer is ground truth the model can't misread, so tools offer it first; EDDE's
``field_corrections`` uses the same evidence rule (a value must be printed).
"""

from typing import List, Optional, Sequence

import fitz

from page_source import Page
from tools.coords import intersects
from tools.layers import _matcher


def _frac_rect(page: Page, pdf_rect: fitz.Rect) -> List[float]:
    v = fitz.Rect(pdf_rect) * page.pdf_page.rotation_matrix
    v.normalize()
    return [round(c, 5) for c in page.view_to_frac((v.x0, v.y0, v.x1, v.y1))]


def _touches(a: Sequence[float], b: Sequence[float]) -> bool:
    """Inclusive overlap: a horizontal line has zero height and still counts."""
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def words_in_region(page: Page, region: Sequence[float] = (0, 0, 1, 1)) -> List[dict]:
    """Words whose box intersects ``region``; ``box`` in page fractions."""
    if page.kind != "pdf":
        return []
    out = []
    for x0, y0, x1, y1, text, block, line, wno in page.pdf_page.get_text("words"):
        box = _frac_rect(page, fitz.Rect(x0, y0, x1, y1))
        if intersects(box, region):
            out.append({"text": text, "box": box, "block": block, "line": line})
    return out


def text_in_region(page: Page, region: Sequence[float] = (0, 0, 1, 1)) -> str:
    """Region text as lines (PyMuPDF block/line order). Empty for scans."""
    lines, current, key = [], [], None
    for w in words_in_region(page, region):
        k = (w["block"], w["line"])
        if key is not None and k != key:
            lines.append(" ".join(current))
            current = []
        current.append(w["text"])
        key = k
    if current:
        lines.append(" ".join(current))
    return "\n".join(lines)


def vectors_in_region(page: Page, region: Sequence[float] = (0, 0, 1, 1),
                      layers: Optional[Sequence[str]] = None, limit: int = 2000) -> List[dict]:
    """Vector paths whose bounds intersect ``region``: layer, stroke width, colour, bounds."""
    if page.kind != "pdf":
        return []
    match = _matcher(layers) if layers else None
    out = []
    for path in page.pdf_page.get_drawings():
        name = path.get("layer") or ""
        if match and not match(name):
            continue
        box = _frac_rect(page, path["rect"])
        if not _touches(box, region):
            continue
        out.append({
            "layer": name,
            "width": path.get("width"),
            "color": path.get("color"),
            "fill": path.get("fill"),
            "items": "".join(item[0][0] for item in path["items"]),
            "box": box,
        })
        if len(out) >= limit:
            break
    return out


def layer_summary(vectors: List[dict]) -> List[dict]:
    """Paths per layer in a region (what to hide, what to keep)."""
    counts = {}
    for v in vectors:
        counts[v["layer"]] = counts.get(v["layer"], 0) + 1
    return [{"layer": k, "paths": n} for k, n in sorted(counts.items(), key=lambda kv: -kv[1])]
