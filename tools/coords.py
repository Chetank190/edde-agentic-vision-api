"""Box conversions between a tile's local 0-1000 grid and page fractions.

All boxes are ``[x0, y0, x1, y1]`` (x first). The model is told to answer in this order;
Gemini-style ``[ymin, xmin, ymax, xmax]`` answers must be reordered before calling these.
"""

from typing import List, Sequence

LOCAL_SCALE = 1000.0


def clamp01(v: float) -> float:
    return 0.0 if v < 0 else 1.0 if v > 1 else v


def normalize_box(box: Sequence[float]) -> List[float]:
    """Order the corners (x0 <= x1, y0 <= y1)."""
    x0, y0, x1, y1 = (float(v) for v in box)
    return [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]


def local_to_global(local_box: Sequence[float], tile_region: Sequence[float]) -> List[float]:
    """A 0-1000 box inside a tile -> page fractions. ``tile_region`` is the tile's fractions."""
    lx0, ly0, lx1, ly1 = normalize_box(local_box)
    gx0, gy0, gx1, gy1 = tile_region
    gw, gh = gx1 - gx0, gy1 - gy0
    return [
        clamp01(gx0 + lx0 / LOCAL_SCALE * gw),
        clamp01(gy0 + ly0 / LOCAL_SCALE * gh),
        clamp01(gx0 + lx1 / LOCAL_SCALE * gw),
        clamp01(gy0 + ly1 / LOCAL_SCALE * gh),
    ]


def global_to_local(global_box: Sequence[float], tile_region: Sequence[float]) -> List[float]:
    """Page fractions -> 0-1000 inside the tile (may fall outside 0-1000 if not contained)."""
    x0, y0, x1, y1 = normalize_box(global_box)
    gx0, gy0, gx1, gy1 = tile_region
    gw, gh = gx1 - gx0, gy1 - gy0
    return [
        (x0 - gx0) / gw * LOCAL_SCALE,
        (y0 - gy0) / gh * LOCAL_SCALE,
        (x1 - gx0) / gw * LOCAL_SCALE,
        (y1 - gy0) / gh * LOCAL_SCALE,
    ]


def intersects(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def center(box: Sequence[float]):
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def contains_point(box: Sequence[float], pt) -> bool:
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def grid_regions(cols: int, rows: int, overlap: float = 0.05,
                 within: Sequence[float] = (0.0, 0.0, 1.0, 1.0)) -> List[List[float]]:
    """Split ``within`` into ``cols x rows`` tiles, each grown by ``overlap`` of its size."""
    wx0, wy0, wx1, wy1 = within
    tw, th = (wx1 - wx0) / cols, (wy1 - wy0) / rows
    out = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = wx0 + c * tw, wy0 + r * th
            out.append([
                max(wx0, x0 - overlap * tw), max(wy0, y0 - overlap * th),
                min(wx1, x0 + tw + overlap * tw), min(wy1, y0 + th + overlap * th),
            ])
    return out
