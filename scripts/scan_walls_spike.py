"""A trial, not the pipeline: walls found on scanned floor plans by image processing alone (2026-12-22, learning/45).

    vedde-agentic\\Scripts\\python.exe scripts\\scan_walls_spike.py SCAN [SCAN ...] --out runs\\<date>-scan-walls
        [--method thick | lsd --scale 1:96]

2D -> 3D builds only vector PDFs; 299 of 709 pages of the four jobs are scans. Before building scans into it, this
measures how far the classical recipe goes on them (threshold, keep strokes thicker than the page's lines, keep long
straight runs; as in arXiv 2306.01642 and the UVic thesis on multi-unit plans, which both note it assumes walls are
the thickest lines). No scale is read here, so no model: only where the walls are, as an overlay to grade by eye.

Two methods. ``thick`` (above): on 20 scanned floor plans of SO-20260397 it found walls only where a sheet draws
them heavy (GEN-07594's red existing partitions); most of these hospital scans draw walls as thin double lines.
``lsd``: OpenCV's line segment detector turns the scan into segments and the vector path's own pair rule
(``walls.pair_rectangles``, 75-400 mm apart at ``--scale``) finds the walls: most of GEN-07423's (an 8th floor
plan, 1:96), but also the sheet's border, grid lines and, on GEN-07594, every block of note text (lines of text
are parallel segments). Before scans can be built: the plan's frame, a text mask, and the scale from the title
block. ``--mask-text`` (2026-12-23, learning/49) finds the text by its connected components, with no Read call
(``text_mask``), and turns it to paper before the segments are found.

For each scan: ``<name>_walls.png`` (the page, walls in red) and a row of ``scan_walls.csv``: the line thickness
measured (px at ``--dpi``), the kernel used, the share of the ink kept as walls, the wall pieces and how far the
largest group spans the page.
"""
import argparse
import csv
import os
import sys

import cv2
import fitz
import numpy as np


def render(path: str, dpi: int) -> np.ndarray:
    """The first page as 8-bit grey."""
    if path.lower().endswith(".pdf"):
        with fitz.open(path) as doc:
            pix = doc[0].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"cannot read {path}")
    scale = dpi / 300.0  # scans here are 300 dpi or more
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def walls_of(grey: np.ndarray, factor: float = 2.2, run_px: int = 40, min_area: int = 150):
    """(wall mask, stats). Ink by Otsu; the page's line thickness is the median of twice the distance to the
    paper along the ink's ridge; strokes ``factor`` times thicker survive an opening with a square of that size;
    of those, the long horizontal and vertical runs (``run_px``) and what joins them are walls."""
    _, ink = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    dist = cv2.distanceTransform(ink, cv2.DIST_L2, 3)
    ridge = (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8))) & (ink > 0)
    widths = 2.0 * dist[ridge]
    line = float(np.median(widths)) if widths.size else 1.0
    k = max(3, int(round(factor * line)))
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    h = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((1, run_px), np.uint8))
    v = cv2.morphologyEx(thick, cv2.MORPH_OPEN, np.ones((run_px, 1), np.uint8))
    runs = cv2.bitwise_or(h, v)
    # what touches a long run (a corner, a pier) stays with it
    grown = cv2.dilate(runs, np.ones((k, k), np.uint8))
    walls = cv2.bitwise_and(thick, grown)
    n, lab, st, _ = cv2.connectedComponentsWithStats(walls, 8)
    keep = np.zeros_like(walls)
    pieces = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
            pieces += 1
    span = 0.0
    if pieces:
        joined = cv2.dilate(keep, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
        n2, _, st2, _ = cv2.connectedComponentsWithStats(joined, 8)
        big = max(range(1, n2), key=lambda i: st2[i, cv2.CC_STAT_AREA])
        span = max(st2[big, cv2.CC_STAT_WIDTH] / grey.shape[1], st2[big, cv2.CC_STAT_HEIGHT] / grey.shape[0])
    stats = {"line_px": round(line, 2), "kernel_px": k, "ink_share": round(float((ink > 0).mean()), 4),
             "wall_share_of_ink": round(float((keep > 0).sum()) / max(1, int((ink > 0).sum())), 4),
             "wall_pieces": pieces, "largest_group_span": round(span, 3)}
    return keep, stats


CHAR_MM = (1.0, 7.0)   # a character's height on paper: drafting lettering is 1.8-7 mm (1/16" to 1/4")
MAX_ELONG = 5.0        # a character is at most this much longer than wide; a line or a dash is longer


def text_mask(grey: np.ndarray, dpi: float, char_mm=CHAR_MM, max_elong: float = MAX_ELONG, grow: bool = True) -> np.ndarray:
    """Where the scan's text is (255), by its connected components (Fletcher and Kasturi, IEEE PAMI 1988; Tombre
    et al., "Text/Graphics Separation Revisited", 2002): a blob of ink the height of a character on paper
    (``char_mm`` at ``dpi``), no wider than a few, not long and thin, is a character; the characters grown by most
    of their height join into words and lines (``grow``; without it, the characters' own ink, a pixel more for its
    soft edge: what to erase, so a wall line right beside a label keeps all its ink). A wall, a grid line or a
    border is one long blob, so it stays."""
    _, ink = cv2.threshold(grey, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    ppm = dpi / 25.4
    lo, hi = char_mm[0] * ppm, char_mm[1] * ppm
    w, h = st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]
    elong = np.maximum(w, h) / np.maximum(1, np.minimum(w, h))
    # at least a character's height (1 mm): a hatch's stipple dots (1-2 px at 100 dpi) stay, and the walls that
    # border a stippled area keep the edge they pair with (GEN-07558, learning/49)
    char = (np.maximum(w, h) >= lo) & (h <= hi) & (w <= 2 * hi) & (elong <= max_elong)
    mask = np.zeros_like(ink)
    if not char.any():
        return mask
    keep = np.zeros(n, dtype=bool)
    keep[1:] = char
    mask[keep[lab]] = 255
    if not grow:
        return cv2.dilate(mask, np.ones((3, 3), np.uint8))
    k = max(3, int(round(0.8 * float(np.median(h[char])))))
    return cv2.dilate(mask, np.ones((k, k), np.uint8))


def walls_by_segments(grey: np.ndarray, mm_per_px: float, t_mm=(75.0, 400.0), min_len_mm: float = 600.0,
                      mask_text: bool = False, dpi: float = 100.0):
    """(wall mask, stats): line segments (OpenCV LSD) paired by the vector path's rule (``walls.pair_rectangles``).
    ``mask_text``: the scan's text (``text_mask``) is turned to paper first, so lines of notes do not pair up."""
    from shapely.ops import unary_union

    from model3d.walls import pair_rectangles
    text_px = 0
    if mask_text:
        m = text_mask(grey, dpi, grow=False)   # the characters' own ink only: walls beside labels keep theirs
        text_px = int((m > 0).sum())
        grey = grey.copy()
        grey[m > 0] = 255
    lines = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(grey)[0]
    arr = np.asarray(lines).reshape(-1, 4) if lines is not None else np.zeros((0, 4))
    segs = [((float(a), float(b)), (float(c), float(d))) for a, b, c, d in arr]
    rects, gaps = pair_rectangles(segs, t_mm[0] / mm_per_px, t_mm[1] / mm_per_px, min_len=min_len_mm / mm_per_px)
    mask = np.zeros_like(grey)
    if rects:
        u = unary_union(rects)
        for q in getattr(u, "geoms", [u]):
            if not q.interiors:
                cv2.fillPoly(mask, [np.array(q.exterior.coords, dtype=np.int32)], 255)
                continue
            # a piece with holes on its own: its outline filled, then its holes (the rooms the walls ring) cleared;
            # drawn whole, a ring of walls became a solid block (2026-12-23)
            one = np.zeros_like(grey)
            cv2.fillPoly(one, [np.array(q.exterior.coords, dtype=np.int32)], 255)
            for hole in q.interiors:
                cv2.fillPoly(one, [np.array(hole.coords, dtype=np.int32)], 0)
            mask = np.maximum(mask, one)
    return mask, {"segments": len(segs), "pairs": len(rects),
                  "median_gap_mm": round(float(np.median(gaps)) * mm_per_px) if gaps else None, "text_px": text_px}


def overlay(grey: np.ndarray, walls: np.ndarray, max_px: int = 2200) -> np.ndarray:
    rgb = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    rgb[walls > 0] = (0, 0, 230)
    s = min(1.0, max_px / max(rgb.shape[:2]))
    return cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scans", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dpi", type=int, default=100)
    ap.add_argument("--method", choices=("thick", "lsd"), default="thick")
    ap.add_argument("--scale", default="", help="for lsd: the printed scale, 1:N")
    ap.add_argument("--mask-text", action="store_true", help="for lsd: the scan's text kept out first (text_mask)")
    args = ap.parse_args(argv)
    if args.method == "lsd":
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if not args.scale:
            ap.error("--method lsd needs --scale 1:N")
    os.makedirs(args.out, exist_ok=True)
    rows = []
    for p in args.scans:
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            grey = render(p, args.dpi)
            if args.method == "lsd":
                walls, st = walls_by_segments(grey, 25.4 / args.dpi * int(args.scale.split(":")[-1]),
                                              mask_text=args.mask_text, dpi=args.dpi)
            else:
                walls, st = walls_of(grey)
            cv2.imwrite(os.path.join(args.out, f"{name}_walls.png"), overlay(grey, walls))
            rows.append({"scan": name, **st})
            print(name, st)
        except Exception as exc:  # noqa: BLE001 - a trial: list it and go on
            rows.append({"scan": name, "error": f"{type(exc).__name__}: {exc}"})
            print(name, "failed:", exc)
    fields = ["scan", "line_px", "kernel_px", "ink_share", "wall_share_of_ink", "wall_pieces", "largest_group_span",
              "segments", "pairs", "median_gap_mm", "text_px", "error"]
    with open(os.path.join(args.out, "scan_walls.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
