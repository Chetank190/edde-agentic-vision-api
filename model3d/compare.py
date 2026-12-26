"""Before and after: a demolition plan and its new-construction plan in one model.

    vedde-agentic\\Scripts\\python.exe model3d\\compare.py BEFORE_FOLDER AFTER_FOLDER [--out FOLDER]

Each folder is a built 2D/3D pair (``<SHEET>_view<N>_1-<scale>``, from ``build_sheet``). The two
plans are lined up by their walls (FFT cross-correlation of the wall footprints at 25 mm, so the
walls both plans keep fall on each other), then the walls are split three ways with a 60 mm
tolerance: kept (in both: ``walls``), removed (before only: ``demolished``, red) and new (after
only: ``new``, blue). Doors, glass and fixtures come from the after plan: the room as it will be.
The viewer gets Before / After / Both buttons. Writes ``<out>/3d/model.glb``, ``viewer.html``,
``preview_3d.png``, ``compare.json`` and the two plan images in ``<out>/2d/``.

``build_sheet`` calls it for two built views on one sheet whose titles differ only by the
before / after words (``... - DEMO`` and ``... - NEW CONSTRUCTION``; ``DEMOLITION PLAN`` and
``CONSTRUCTION PLAN``; ``EXISTING`` and ``PROPOSED``).
"""
import argparse
import json
import os
import re
import shutil
import sys
from typing import List, Optional, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shapely import affinity  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

BEFORE_WORDS = r"DEMOLITION|DEMO|EXISTING|EXIST\.?|REMOVALS?"
AFTER_WORDS = r"NEW CONSTRUCTION|NEW WORK|CONSTRUCTION|PROPOSED|NEW|RENOVATION"


def _base(title: str, words: str) -> Optional[str]:
    t = " ".join(title.upper().split())
    if not re.search(rf"\b(?:{words})\b", t):
        return None
    return re.sub(r"[\s\-:,]+", " ", re.sub(rf"\b(?:{words})\b", " ", t)).strip()


def before_after(a: str, b: str) -> Optional[Tuple[str, str]]:
    """(before title, after title) when the two titles name the same view before and after."""
    for x, y in ((a, b), (b, a)):
        bx, ay = _base(x, BEFORE_WORDS), _base(y, AFTER_WORDS)
        if bx is not None and ay is not None and bx == ay and _base(x, AFTER_WORDS) is None:
            return x, y
    return None


def _raster(polys: Sequence[Polygon], px: float):
    from PIL import Image, ImageDraw
    x0, y0, x1, y1 = unary_union(polys).bounds
    w, h = int((x1 - x0) / px) + 2, int((y1 - y0) / px) + 2
    img = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(img)
    for p in polys:
        for g in getattr(p, "geoms", [p]):
            d.polygon([((x - x0) / px, (y - y0) / px) for x, y in g.exterior.coords], fill=1)
            for ring in g.interiors:
                d.polygon([((x - x0) / px, (y - y0) / px) for x, y in ring.coords], fill=0)
    return np.asarray(img, dtype=float), (x0, y0)


def register(before: Sequence[Polygon], after: Sequence[Polygon], px: float = 25.0):
    """((dx, dy) mm to move the after plan onto the before plan, share of the smaller plan's walls
    that then lie on the other's)."""
    b, (bx, by) = _raster(before, px)
    a, (ax, ay) = _raster(after, px)
    H, W = b.shape[0] + a.shape[0], b.shape[1] + a.shape[1]
    fb, fa = np.fft.rfft2(b, (H, W)), np.fft.rfft2(a, (H, W))
    corr = np.fft.irfft2(fb * np.conj(fa), (H, W))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = iy if iy < H - a.shape[0] else iy - H
    dx = ix if ix < W - a.shape[1] else ix - W
    score = float(corr[iy, ix]) / max(1.0, min(a.sum(), b.sum()))
    return (bx - ax + dx * px, by - ay + dy * px), min(1.0, score)


def _clean(geom, tol: float):
    """No slivers along shared edges (a 15 mm opening) and no crumbs under 0.02 m2."""
    g = geom.buffer(-tol / 4, join_style=2).buffer(tol / 4, join_style=2)
    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and p.area >= 20000]


def compare_walls(before: Sequence[Polygon], after: Sequence[Polygon], tol: float = 60.0,
                  windows=None) -> dict:
    """``windows``: (before view's extent, after view's extent), each in its own plan's frame. Only
    the area both views cover is compared: a wall the other view does not reach is not removed."""
    (dx, dy), score = register(before, after)
    moved = [affinity.translate(p, dx, dy) for p in after]
    B, A = unary_union(before), unary_union(moved)
    common = None
    if windows is not None:
        common = windows[0].intersection(affinity.translate(windows[1], dx, dy))
        B, A = B.intersection(common), A.intersection(common)
    kept = _clean(B.intersection(A.buffer(tol, join_style=2)), tol)
    demolished = _clean(B.difference(A.buffer(tol, join_style=2)), tol)
    new = _clean(A.difference(B.buffer(tol, join_style=2)), tol)
    area = lambda ps: round(sum(p.area for p in ps) / 1e6, 3)
    return {"shift_mm": [round(dx, 1), round(dy, 1)], "overlap": round(score, 3), "kept": kept,
            "compared_m2": round(common.area / 1e6, 2) if common is not None else None,
            "demolished": demolished, "new": new,
            "areas_m2": {"kept": area(kept), "demolished": area(demolished), "new": area(new)}}


def _walls_from_glb(path: str) -> List[Polygon]:
    """The walls' footprint at the floor, plan mm (glb x, -z), in the glb's own frame."""
    import trimesh
    walls = trimesh.load(path).geometry["walls"]
    v, f = walls.vertices, walls.faces
    bottom = f[np.all(np.abs(v[f][:, :, 1]) < 1e-6, axis=1)]
    g = unary_union([Polygon(v[t][:, [0, 2]] * [1000.0, -1000.0]) for t in bottom]).buffer(0)
    return [p for p in getattr(g, "geoms", [g]) if isinstance(p, Polygon) and p.area > 1.0]


def _window_from_glb(path: str):
    """The view's extent (the plan image on the floor), plan mm, in the glb's own frame."""
    import trimesh
    from shapely.geometry import box as sbox
    g = trimesh.load(path).geometry
    if "plan" not in g:
        return None
    (x0, _, z0), (x1, _, z1) = g["plan"].bounds
    return sbox(x0 * 1000, -z1 * 1000, x1 * 1000, -z0 * 1000)


AFTER_PARTS = ("lintels", "doors", "glass", "plumbing", "casework", "equipment", "furniture")


def build_compare(before_dir: str, after_dir: str, out: str, preview: bool = True) -> dict:
    import trimesh
    from model3d.export import extrude, write_glb, write_viewer
    from model3d.export import Prism

    rb = json.load(open(os.path.join(before_dir, "3d", "report.json"), encoding="utf-8"))
    ra = json.load(open(os.path.join(after_dir, "3d", "report.json"), encoding="utf-8"))
    before = _walls_from_glb(os.path.join(before_dir, "3d", "model.glb"))
    after = _walls_from_glb(os.path.join(after_dir, "3d", "model.glb"))
    wb = _window_from_glb(os.path.join(before_dir, "3d", "model.glb"))
    wa = _window_from_glb(os.path.join(after_dir, "3d", "model.glb"))
    c = compare_walls(before, after, windows=(wb, wa) if wb is not None and wa is not None else None)
    height = float(ra.get("height_m") or 3.0)
    scene = extrude(c["kept"], height_m=height,
                    extras=[Prism("demolished", c["demolished"], 0.0, height), Prism("new", c["new"], 0.0, height)])
    ox, oy = scene.metadata.get("origin_m", (0.0, 0.0))
    dx, dy = c["shift_mm"][0] / 1000, c["shift_mm"][1] / 1000
    src = trimesh.load(os.path.join(after_dir, "3d", "model.glb")).geometry
    counts = {}
    for name in AFTER_PARTS:
        if name in src:
            m = src[name].copy()
            m.apply_translation([dx - ox, 0.0, -(dy - oy)])  # after frame -> before frame -> this model
            scene.add_geometry(m, node_name=name, geom_name=name)
            counts[name] = (ra.get("doors") or {}).get("count") if name in ("doors", "lintels") else \
                (ra.get("windows") or {}).get("count") if name == "glass" else (ra.get("fixtures") or {}).get(name)
    d3, d2 = os.path.join(out, "3d"), os.path.join(out, "2d")
    os.makedirs(d3, exist_ok=True)
    os.makedirs(d2, exist_ok=True)
    glb = write_glb(scene, os.path.join(d3, "model.glb"))
    tb, ta = (rb.get("view") or {}).get("title", "before"), (ra.get("view") or {}).get("title", "after")
    summary = {"before": {"folder": os.path.basename(os.path.normpath(before_dir)), "title": tb},
               "after": {"folder": os.path.basename(os.path.normpath(after_dir)), "title": ta},
               "shift_mm": c["shift_mm"], "overlap": c["overlap"], "areas_m2": c["areas_m2"],
               "compared_m2": c["compared_m2"],
               "pieces": {k: len(c[k]) for k in ("kept", "demolished", "new")}, "height_m": height}
    with open(os.path.join(d3, "compare.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    legend = {"walls": None, "demolished": len(c["demolished"]), "new": len(c["new"]), **counts, "floor": None}
    keep = ["walls", "floor"]
    write_viewer(glb, os.path.join(d3, "viewer.html"), title=f"{tb} / {ta}",
                 info={"sheet": os.path.splitext(os.path.basename(rb.get("pdf") or ""))[0] or None,
                       "view": "before / after", "before": tb, "after": ta, "lined up by walls": f"{c['overlap']:.0%} of the walls fall on each other",
                       **{f"{k} m2": v for k, v in c["areas_m2"].items()}},
                 legend=legend, part_labels={"walls": "Walls kept"},
                 presets={"Before": keep + ["demolished"], "After": keep + ["new", *counts], "Both": None})
    for name, folder in (("before", before_dir), ("after", after_dir)):
        src_png = os.path.join(folder, "2d", "plan_view.png")
        if os.path.exists(src_png):
            shutil.copy2(src_png, os.path.join(d2, f"plan_{name}.png"))
    if preview:
        from model3d.preview import render_preview
        render_preview(glb, os.path.join(d3, "preview_3d.png"))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("before")
    ap.add_argument("after")
    ap.add_argument("--out", default=None, help="default: <before>-vs-<after view> beside them")
    ap.add_argument("--no-preview", action="store_true")
    args = ap.parse_args(argv)
    out = args.out
    if out is None:
        b, a = os.path.basename(os.path.normpath(args.before)), os.path.basename(os.path.normpath(args.after))
        m = re.match(r"(.+)_view(\w+?)_(1-\d+)$", b)
        n = re.match(r".+_view(\w+?)_1-\d+$", a)
        name = f"{m.group(1)}_view{m.group(2)}-vs-view{n.group(1)}_{m.group(3)}" if m and n else f"{b}-vs-{a}"
        out = os.path.join(os.path.dirname(os.path.normpath(args.before)), name)
    s = build_compare(args.before, args.after, out, preview=not args.no_preview)
    print(f"{s['before']['title']} -> {s['after']['title']}: lined up {s['overlap']:.0%}, "
          f"kept {s['areas_m2']['kept']} m2, removed {s['areas_m2']['demolished']} m2, new {s['areas_m2']['new']} m2 -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
