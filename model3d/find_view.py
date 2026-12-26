"""Locate a single plan view on a multi-view sheet.

Order of preference (no Azure until the last step):
1. Bounding box of WALL-layer drawings (largest cluster), inflated slightly.
2. Region around the densest cluster of printed ``1:N`` / ``SCALE`` labels that is not
   the whole sheet.
3. One vision call on the overview grid (LIVE) asking for cells or a fraction box.

Returns page fractions ``[x0, y0, x1, y1]`` in view space (same as ``--cells`` / ``--box``).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import fitz

from page_source import Page

WALL_LAYER = re.compile(r"WALL", re.I)
NOT_WALL = re.compile(r"PATT|HATCH|IDEN|TAG|ANNO|TEXT|DIM", re.I)
SCALE_RE = re.compile(r"\b1\s*:\s*\d{1,4}\b|\bSCALE\b", re.I)
NTS_RE = re.compile(r"\bNTS\b|NOT\s+TO\s+SCALE", re.I)
# views we do not want when several candidates exist (hoarding / key plan / NTS on UHN-000015)
REJECT_TITLE = re.compile(
    r"KEY\s*PLAN|LOCATION\s*PLAN|SITE\s*PLAN|DETAIL|SECTION|ELEVATION|NOTES?\b|LEGEND|"
    r"HOARDING|NTS|NOT\s+TO\s+SCALE",
    re.I,
)
PLAN_TITLE = re.compile(r"\b(FLOOR\s*PLAN|PLAN\b|RCP|REFLECTED|LEVEL\s+\d)", re.I)
# auto crop taller than this usually glued two stacked views (UHN-000026)
_MAX_CLUSTER_HEIGHT = 0.48
_BAND_GAP_FRAC = 0.16


@dataclass
class ViewPick:
    region: List[float]  # page fractions
    source: str  # wall_bbox | scale_cluster | vision | whole_page
    score: float
    detail: dict

    def summary(self) -> dict:
        return {"region": [round(v, 4) for v in self.region], "source": self.source,
                "score": round(self.score, 3), **self.detail}


def _frac(page: Page, rect: fitz.Rect) -> List[float]:
    """Unrotated PDF rect -> view fractions."""
    v = page.to_view(rect)
    if isinstance(v, fitz.Point):
        raise TypeError("expected Rect")
    x0, y0, x1, y1 = v.x0, v.y0, v.x1, v.y1
    return [
        max(0.0, min(1.0, x0 / page.width)),
        max(0.0, min(1.0, y0 / page.height)),
        max(0.0, min(1.0, x1 / page.width)),
        max(0.0, min(1.0, y1 / page.height)),
    ]


def _area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _inflate(box: Sequence[float], pad: float = 0.02) -> List[float]:
    return [
        max(0.0, box[0] - pad),
        max(0.0, box[1] - pad),
        min(1.0, box[2] + pad),
        min(1.0, box[3] + pad),
    ]


def wall_drawing_bbox(page: Page) -> Optional[ViewPick]:
    """Union bbox of WALL-layer path drawings, as view fractions."""
    if page.kind != "pdf":
        return None
    rects = []
    for path in page.pdf_page.get_drawings():
        layer = path.get("layer") or ""
        if not WALL_LAYER.search(layer) or NOT_WALL.search(layer):
            continue
        r = fitz.Rect(path["rect"])
        if r.is_empty or r.width < 2 or r.height < 2:
            continue
        rects.append(r)
    if not rects:
        return None
    u = rects[0]
    for r in rects[1:]:
        u |= r
    box = _frac(page, u)
    area = _area(box)
    # too small = logo; covering almost everything = whole sheet (still usable)
    if area < 0.02:
        return None
    return ViewPick(region=_inflate(box, 0.03), source="wall_bbox", score=min(1.0, area * 2),
                    detail={"wall_paths": len(rects), "raw_area": round(area, 4)})


def _vertical_bands(pts: Sequence[Tuple[float, float, str]], page_h: float) -> List[List[Tuple[float, float, str]]]:
    """Split scale/title points into vertical bands when a gap exceeds ``_BAND_GAP_FRAC`` of page height."""
    if not pts:
        return []
    ordered = sorted(pts, key=lambda p: p[1])
    gap = page_h * _BAND_GAP_FRAC
    bands: List[List[Tuple[float, float, str]]] = [[ordered[0]]]
    for p in ordered[1:]:
        if p[1] - bands[-1][-1][1] > gap:
            bands.append([p])
        else:
            bands[-1].append(p)
    return bands


def _band_box(band: Sequence[Tuple[float, float, str]], page: Page) -> List[float]:
    """Crop around a scale/title band; pad in page space, then cap height in view fractions."""
    # Horizontal: ~25% page width each side; vertical: grow upward more (titles sit above scales).
    rw = page.pdf_page.rect.width * 0.25
    pad_up = page.pdf_page.rect.height * 0.18
    pad_dn = page.pdf_page.rect.height * 0.08
    x0 = min(p[0] for p in band) - rw
    y0 = min(p[1] for p in band) - pad_up
    x1 = max(p[0] for p in band) + rw
    y1 = max(p[1] for p in band) + pad_dn
    rect = fitz.Rect(x0, y0, x1, y1) & page.pdf_page.rect
    box = _frac(page, rect)
    # Cap height in fraction space so page-edge clipping cannot re-inflate the crop.
    h = box[3] - box[1]
    if h > _MAX_CLUSTER_HEIGHT:
        mid = (box[1] + box[3]) / 2
        box[1] = max(0.0, mid - _MAX_CLUSTER_HEIGHT / 2)
        box[3] = min(1.0, box[1] + _MAX_CLUSTER_HEIGHT)
        if box[3] - box[1] < _MAX_CLUSTER_HEIGHT:
            box[1] = max(0.0, box[3] - _MAX_CLUSTER_HEIGHT)
    # Keep a usable width when the band sits near a page edge.
    if box[2] <= box[0]:
        cx = (min(p[0] for p in band) + max(p[0] for p in band)) / 2 / page.pdf_page.rect.width
        box[0], box[2] = max(0.0, cx - 0.15), min(1.0, cx + 0.15)
    return box


def _band_score(band: Sequence[Tuple[float, float, str]], titles: Sequence[Tuple[float, float, str]],
                page_h: float, page_w: float) -> float:
    """Prefer a band with a real floor-plan title nearby; demote NTS / rejected / title-strip."""
    ys = [p[1] for p in band]
    y0, y1 = min(ys) - page_h * 0.12, max(ys) + page_h * 0.12
    score = 0.8 * len(band)
    for _cx, cy, text in titles:
        if not (y0 <= cy <= y1):
            continue
        if REJECT_TITLE.search(text) or NTS_RE.search(text):
            score -= 1.5
        elif PLAN_TITLE.search(text):
            score += 2.0
            if re.search(r"FLOOR\s*PLAN", text, re.I):
                score += 1.0
    for _cx, _cy, text in band:
        if NTS_RE.search(text) or REJECT_TITLE.search(text):
            score -= 2.0
    # Scale notes in the right title-block strip are not a plan view (UHN-000026).
    cx = sum(p[0] for p in band) / len(band) / max(page_w, 1.0)
    if cx > 0.72:
        score -= 4.0
    return score


def scale_cluster_bbox(page: Page) -> Optional[ViewPick]:
    """Best vertical band of scale labels + nearby plan titles (not the whole multi-view sheet)."""
    if page.kind != "pdf" or not page.has_text:
        return None
    words = page.pdf_page.get_text("words") or []
    # words: x0,y0,x1,y1, word, block, line, word_no
    scales = []
    titles = []
    reject_hits = []
    for w in words:
        text = w[4]
        cx, cy = (w[0] + w[2]) / 2, (w[1] + w[3]) / 2
        if NTS_RE.search(text) or REJECT_TITLE.search(text):
            reject_hits.append((cx, cy, text))
        if SCALE_RE.search(text) and not NTS_RE.search(text):
            scales.append((cx, cy, text))
        if PLAN_TITLE.search(text) and not REJECT_TITLE.search(text):
            titles.append((cx, cy, text))
    if not scales and not titles:
        return None
    pts = scales or titles
    page_h = page.pdf_page.rect.height
    bands = _vertical_bands(pts, page_h)
    scored = []
    for band in bands:
        box = _band_box(band, page)
        area = _area(box)
        h = box[3] - box[1]
        if area < 0.04 or area > 0.95 or h < 0.08:
            continue
        sc = _band_score(band, titles + reject_hits, page_h, page.pdf_page.rect.width)
        scored.append((sc, box, band, area))
    if not scored:
        return None
    scored.sort(key=lambda t: (t[0], len(t[2]), -t[3]), reverse=True)
    sc, box, band, area = scored[0]
    return ViewPick(region=_inflate(box, 0.015), source="scale_cluster",
                    score=max(0.2, 0.35 + 0.08 * len(band) + 0.05 * sc),
                    detail={"scales": len(scales), "plan_titles": len(titles), "bands": len(bands),
                            "band_score": round(sc, 2), "raw_area": round(area, 4)})


def _scale_label_count(page: Page) -> int:
    if page.kind != "pdf" or not page.has_text:
        return 0
    text = page.pdf_page.get_text("text") or ""
    return len(SCALE_RE.findall(text))


def pick_view_heuristic(page: Page) -> ViewPick:
    """Best non-vision pick; falls back to the whole page.

    A WALL-layer bbox that covers most of the sheet on a multi-scale drawing is almost
    always several views glued together — treat that as ``whole_page`` so the caller can
    ask vision for one view.
    """
    wall = wall_drawing_bbox(page)
    scale = scale_cluster_bbox(page)
    n_scales = _scale_label_count(page)
    if wall is not None and _area(wall.region) < 0.45:
        return wall
    if wall is not None and _area(wall.region) < 0.92 and n_scales <= 1:
        return wall
    # Multi-scale sheets: prefer a scale/title band over a near-full WALL bbox.
    if scale is not None and n_scales > 1:
        return scale
    if scale is not None:
        return scale
    if wall is not None and _area(wall.region) < 0.92:
        # single large view still better than the full page
        return wall
    return ViewPick(region=[0.0, 0.0, 1.0, 1.0], source="whole_page", score=0.0,
                    detail={"note": "multi-view or no cluster", "scale_labels": n_scales,
                            "wall_area": round(_area(wall.region), 4) if wall else None})


VISION_PROMPT = (
    "This is an architectural sheet overview with a magenta A-J / 1-10 grid. "
    "Pick ONE floor-plan or reflected-ceiling plan view to convert to 3D walls. "
    "Ignore key plans, location plans, site plans, hoarding plans, NTS / not-to-scale "
    "diagrams, elevations, sections, details, legends and notes. When several plans are "
    "stacked, pick only one band (not two views glued together). "
    "Return JSON only: {\"cells\": \"D1:F5\"} (grid cells covering that one view) or "
    "{\"box\": [x0,y0,x1,y1]} as page fractions 0..1. If the whole sheet is one plan, "
    "use {\"cells\": \"A1:J10\"}."
)


def ask_view_vision(page: Page, client, *, overview_max_px: int = 1200) -> ViewPick:
    """One vision call; ``client`` is a ``VisionClient``."""
    from agent.client import image_part, parse_json_answer
    from agent.loop import parse_cells
    from tools.tiling import overview

    ov = overview(page, max_px=overview_max_px, grid=10)
    page_key = f"{__import__('os').path.basename(page.path)}#view"
    msg = client.complete(
        [{"role": "user", "content": [
            {"type": "text", "text": VISION_PROMPT},
            image_part(ov.to_data_url("PNG"), "low"),
        ]}],
        page_key=page_key, json_answer=True, cache_scope="find_view",
    )
    ans = parse_json_answer(msg.get("content") or "") or {}
    region = None
    detail = {"usage": msg.get("usage"), "raw": ans}
    if ans.get("cells"):
        try:
            region = parse_cells(str(ans["cells"]))
            detail["cells"] = ans["cells"]
        except ValueError as exc:
            detail["cells_error"] = str(exc)
    if region is None and ans.get("box") and len(ans["box"]) == 4:
        region = [float(v) for v in ans["box"]]
        detail["box"] = region
    if region is None:
        return ViewPick(region=[0.0, 0.0, 1.0, 1.0], source="vision", score=0.1,
                        detail={**detail, "note": "unparsed; whole page"})
    region = [max(0.0, min(1.0, float(v))) for v in region]
    if region[2] <= region[0] or region[3] <= region[1]:
        region = [0.0, 0.0, 1.0, 1.0]
    return ViewPick(region=region, source="vision", score=0.7, detail=detail)


def find_plan_view(page: Page, client=None, *, prefer_vision: bool = False) -> ViewPick:
    """Heuristic first; vision when ``prefer_vision`` or heuristic is ``whole_page`` and client given."""
    pick = pick_view_heuristic(page)
    if prefer_vision and client is not None:
        return ask_view_vision(page, client)
    if pick.source == "whole_page" and client is not None:
        return ask_view_vision(page, client)
    return pick
