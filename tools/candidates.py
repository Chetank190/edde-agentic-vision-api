"""Candidate symbols found by code, so the model picks by ID instead of drawing boxes.

Vision models are poor at returning exact boxes on line art but good at saying "candidate
14 is a floor box". Two sources:
- vector PDFs: small paths grouped into clusters (paths that touch or nearly touch), each
  with a signature (layers, path count, item kinds, aspect); ``similar_to`` keeps clusters
  shaped like a legend example.
- scans or flattened art: OpenCV template matching of a legend crop over the page.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import fitz
import numpy as np

from page_source import Page
from tools.coords import intersects, iou, normalize_box
from tools.layers import _matcher


@dataclass
class Candidate:
    id: int
    box: List[float]  # page fractions
    signature: Tuple = ()
    score: float = 1.0
    layers: List[str] = field(default_factory=list)


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _to_frac(page: Page, r: fitz.Rect) -> List[float]:
    v = fitz.Rect(r) * page.pdf_page.rotation_matrix
    v.normalize()
    return list(page.view_to_frac((v.x0, v.y0, v.x1, v.y1)))


def vector_clusters(page: Page, region: Sequence[float] = (0, 0, 1, 1),
                    layers: Optional[Sequence[str]] = None, hide_layers: Optional[Sequence[str]] = None,
                    max_path_pt: float = 36.0, gap_pt: float = 0.8,
                    min_size_pt: float = 3.0, max_size_pt: float = 48.0) -> List[Candidate]:
    """Group small vector paths into symbol-sized clusters inside ``region``."""
    if page.kind != "pdf":
        return []
    keep = _matcher(layers) if layers else None
    hide = _matcher(hide_layers) if hide_layers else None
    rects, metas = [], []
    for path in page.pdf_page.get_drawings():
        name = path.get("layer") or ""
        if keep and not keep(name):
            continue
        if hide and hide(name):
            continue
        r = fitz.Rect(path["rect"])
        if max(r.width, r.height) > max_path_pt:
            continue
        if not intersects(_to_frac(page, r + (-0.01, -0.01, 0.01, 0.01)), region):
            continue
        rects.append(r)
        metas.append((name, "".join(sorted(it[0] for it in path["items"]))))
    n = len(rects)
    if not n:
        return []
    uf = _UF(n)
    cell = max_path_pt + gap_pt
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rects):
        for gx in range(int((r.x0 - gap_pt) // cell), int((r.x1 + gap_pt) // cell) + 1):
            for gy in range(int((r.y0 - gap_pt) // cell), int((r.y1 + gap_pt) // cell) + 1):
                grid.setdefault((gx, gy), []).append(i)
    for members in grid.values():
        for a_i in range(len(members)):
            a = rects[members[a_i]]
            grown = fitz.Rect(a.x0 - gap_pt, a.y0 - gap_pt, a.x1 + gap_pt, a.y1 + gap_pt)
            for b_i in range(a_i + 1, len(members)):
                b = rects[members[b_i]]
                if grown.x0 <= b.x1 and b.x0 <= grown.x1 and grown.y0 <= b.y1 and b.y0 <= grown.y1:
                    uf.union(members[a_i], members[b_i])
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(uf.find(i), []).append(i)
    out: List[Candidate] = []
    for members in groups.values():
        box = fitz.Rect(rects[members[0]])
        for i in members[1:]:
            box |= rects[i]
        size = max(box.width, box.height)
        if size < min_size_pt or size > max_size_pt:
            continue
        lays = sorted({metas[i][0] for i in members})
        kinds = "".join(sorted("".join(metas[i][1] for i in members)))
        aspect = round(box.width / box.height, 1) if box.height else 99.0
        sig = (tuple(lays), len(members), kinds, aspect, round(size, 0))
        out.append(Candidate(id=0, box=_to_frac(page, box), signature=sig, layers=lays))
    out.sort(key=lambda c: (round(c.box[1], 2), c.box[0]))
    for i, c in enumerate(out, 1):
        c.id = i
    return out


def similar_to(candidates: List[Candidate], example_box: Sequence[float],
               size_tol: float = 0.2) -> List[Candidate]:
    """Clusters with the same signature as the cluster under ``example_box`` (a legend
    symbol), with size within ``size_tol``. The example itself is excluded."""
    ex = normalize_box(example_box)
    best = max(candidates, key=lambda c: iou(c.box, ex), default=None)
    if best is None or iou(best.box, ex) < 0.3:
        return []
    lays, count, kinds, aspect, size = best.signature
    out = []
    for c in candidates:
        if c.id == best.id:
            continue
        l2, n2, k2, a2, s2 = c.signature
        if (n2, k2) != (count, kinds) or abs(a2 - aspect) > 0.15:
            continue
        if size and abs(s2 - size) / size > size_tol:
            continue
        out.append(c)
    return out


def similar_paths(page: Page, example_box: Sequence[float], size_tol: float = 0.1) -> List[Candidate]:
    """Paths on the same layer and of the same size as the largest path under
    ``example_box``, wherever they are. Catches instances whose cluster merged with nearby
    linework. Item kinds and fill are ignored: on UHN-000026 the same sprinkler head is
    drawn as ``q`` in one place and ``lllll`` (fill split in two) in another."""
    if page.kind != "pdf":
        return []
    ex = normalize_box(example_box)
    paths = page.pdf_page.get_drawings()
    w, h = ex[2] - ex[0], ex[3] - ex[1]
    grown = [ex[0] - 0.25 * w, ex[1] - 0.25 * h, ex[2] + 0.25 * w, ex[3] + 0.25 * h]
    under = []
    for p in paths:
        b = _to_frac(page, p["rect"])
        if b[0] >= grown[0] and b[1] >= grown[1] and b[2] <= grown[2] and b[3] <= grown[3]:
            under.append(p)
    if not under:
        return []
    ref = max(under, key=lambda p: fitz.Rect(p["rect"]).width * fitz.Rect(p["rect"]).height)
    rr = fitz.Rect(ref["rect"])
    kinds = "".join(sorted(it[0] for it in ref["items"]))
    out: List[Candidate] = []
    for p in paths:
        r = fitz.Rect(p["rect"])
        if (p.get("layer") or "") != (ref.get("layer") or ""):
            continue
        if rr.width and abs(r.width - rr.width) / rr.width > size_tol:
            continue
        if rr.height and abs(r.height - rr.height) / rr.height > size_tol:
            continue
        box = _to_frac(page, r)
        if iou(box, ex) > 0.3 or any(iou(box, c.box) > 0.3 for c in out):
            continue
        out.append(Candidate(id=len(out) + 1, box=box, signature=("path", p.get("layer"), kinds),
                             layers=[p.get("layer") or ""]))
    return out


def merge(*lists: List[Candidate]) -> List[Candidate]:
    """Union of candidate lists, de-duplicated by overlap, renumbered."""
    out: List[Candidate] = []
    for lst in lists:
        for c in lst:
            if not any(iou(c.box, o.box) > 0.3 for o in out):
                out.append(c)
    for i, c in enumerate(out, 1):
        c.id = i
    return out


def template_matches(page: Page, example_box: Sequence[float], region: Sequence[float] = (0, 0, 1, 1),
                     dpi: float = 100.0, threshold: float = 0.72, max_hits: int = 500) -> List[Candidate]:
    """Template-match the ``example_box`` crop over ``region`` (any page kind)."""
    import cv2
    from tools.tiling import tile

    if page.kind == "pdf":
        max_px = int(max(page.width, page.height) / 72.0 * dpi)
    else:
        max_px = int(max(page.width, page.height))
    full = tile(page, (0, 0, 1, 1), max_px=max_px, max_dpi=dpi).image.convert("L")
    arr = np.asarray(full)
    H, W = arr.shape
    ex = normalize_box(example_box)
    tx0, ty0, tx1, ty1 = int(ex[0] * W), int(ex[1] * H), int(ex[2] * W), int(ex[3] * H)
    templ = arr[ty0:ty1, tx0:tx1]
    if templ.size == 0 or templ.shape[0] < 4 or templ.shape[1] < 4:
        return []
    rx0, ry0, rx1, ry1 = int(region[0] * W), int(region[1] * H), int(region[2] * W), int(region[3] * H)
    search = arr[ry0:ry1, rx0:rx1]
    if search.shape[0] < templ.shape[0] or search.shape[1] < templ.shape[1]:
        return []
    res = cv2.matchTemplate(search, templ, cv2.TM_CCOEFF_NORMED)
    ys, xs = np.where(res >= threshold)
    order = np.argsort(-res[ys, xs])
    th, tw = templ.shape
    hits: List[Candidate] = []
    for k in order:
        x, y = xs[k] + rx0, ys[k] + ry0
        box = [x / W, y / H, (x + tw) / W, (y + th) / H]
        if any(iou(box, h.box) > 0.3 for h in hits) or iou(box, ex) > 0.3:
            continue
        hits.append(Candidate(id=len(hits) + 1, box=box, score=float(res[ys[k], xs[k]])))
        if len(hits) >= max_hits:
            break
    return hits
