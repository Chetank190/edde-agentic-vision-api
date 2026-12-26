"""Where one set of walls lands on another: the shift that lands the most of it, and how much lands (2026-12-23).

The walls are drawn into images (``PX`` metre pixels; a polygon's holes, the rooms, left empty) and every shift is
tried at once by cross-correlation (FFT). Used to find a view's twin drawn at another size (``model3d/twins.py``)
and to place a floor by the walls around its named shafts (``model3d/stack.py``). Code only, no AI.
"""
from typing import Optional, Tuple

import numpy as np

PX = 0.1      # metres a pixel
GROW = 0.15   # the walls landed on are grown this much: a wall lands when within it


def _polygons(geom):
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [g for part in getattr(geom, "geoms", []) for g in _polygons(part)]


def raster(geom, x0: float, y0: float, w: int, h: int, px: float = PX) -> np.ndarray:
    """A 0/1 image of ``geom`` (polygons, holes left empty) on a ``w`` x ``h`` grid whose (0, 0) is (x0, y0)."""
    from PIL import Image, ImageDraw
    out = np.zeros((h, w), dtype=np.float32)
    flat = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(flat)
    to_px = lambda ring: [((x - x0) / px, (y - y0) / px) for x, y in ring.coords]
    for poly in _polygons(geom):
        if not poly.interiors:
            draw.polygon(to_px(poly.exterior), fill=1)
            continue
        one = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(one)
        d.polygon(to_px(poly.exterior), fill=1)
        for ring in poly.interiors:
            d.polygon(to_px(ring), fill=0)
        out = np.maximum(out, np.asarray(one, dtype=np.float32))
    return np.maximum(out, np.asarray(flat, dtype=np.float32))


def land(a, b, px: float = PX, grow: float = GROW) -> Tuple[float, Optional[Tuple[float, float]]]:
    """(share of ``a``'s wall area that lands on ``b``'s walls grown ``grow``, the shift (dx, dy) that lands it) at
    the best shift; (0, None) when either is empty. Both in metres, in frames of their own."""
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0, None
    bg = b.buffer(grow)
    ax0, ay0, ax1, ay1 = a.bounds
    bx0, by0, bx1, by1 = bg.bounds
    w = int(np.ceil((max(ax1 - ax0, bx1 - bx0) * 2 + 2 * grow) / px)) + 4
    h = int(np.ceil((max(ay1 - ay0, by1 - by0) * 2 + 2 * grow) / px)) + 4
    A = raster(a, ax0, ay0, w, h, px)
    if A.sum() == 0:
        return 0.0, None
    FA = np.conj(np.fft.rfft2(A))
    corr = lambda img: np.fft.irfft2(np.fft.rfft2(img) * FA, s=A.shape)   # corr[d] = sum img(p + d) A(p)
    # the shift from the walls as drawn (a sharp peak); how much lands, on the walls grown (a wall within GROW)
    C = corr(raster(b, bx0, by0, w, h, px))
    iy, ix = np.unravel_index(int(np.argmax(C)), C.shape)
    share = float(corr(raster(bg, bx0, by0, w, h, px))[iy, ix] / A.sum())
    iy = iy - h if iy > h // 2 else iy
    ix = ix - w if ix > w // 2 else ix
    # a's corner went to b's (grown) corner, then by (ix, iy) pixels
    return min(1.0, share), (bx0 - ax0 + ix * px, by0 - ay0 + iy * px)
