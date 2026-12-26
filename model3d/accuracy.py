"""How accurate is a model? Measure it against the walls of its own DWG.

    vedde-agentic\\Scripts\\python.exe model3d\\accuracy.py --models ROOT --dxf-dir DIR [--out runs\\<date>-accuracy]
    vedde-agentic\\Scripts\\python.exe model3d\\accuracy.py --model FOLDER --dxf FILE

A built model (``<SHEET>_view<N>_1-<scale>/3d``, from ``build_sheet`` or ``coverage --keep-models``)
is measured against the DXF of the DWG it was plotted from (``<SHEET>.dxf``: the DWG converted with
ODA File Converter, ``--oda``, or by hand). The DWG's walls are the lines on its wall layers in
model space, inside blocks and bound references too (``Level-1$0$EX-WALL``), in mm from
``$INSUNITS``.

The model's walls are lined up with the DWG's (FFT cross-correlation, at the four right-angle
turns, and at 1/2, 3/4, 4/3 and 2 times the size too: a model read at the wrong printed scale
lines up at one of those), then:

* ``precision``: share of the model's wall outline within ``--tol`` (75 mm) of a DWG wall line;
* ``recall``: share of the DWG's wall lines inside the model's outline hull within ``--tol`` of
  the model's walls (walls we missed lower it);
* ``median_offset_mm``: how far the matched outline lies from the DWG's lines;
* ``scale_found``: 1.0 when the model's scale is right, otherwise the factor that lines it up.

Writes ``accuracy.json`` and ``summary.md``. No AI.
"""
import argparse
import datetime
import glob
import json
import os
import re
import subprocess
import sys
from typing import List, Optional, Sequence

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from shapely import affinity  # noqa: E402
from shapely.geometry import LineString, MultiLineString, Point, Polygon, box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

WALL_LAYERS = r"WALL"
NOT_WALL_LAYERS = r"PATT|HATCH|IDEN|TAG|ANNO|TEXT|DIM"
UNITS_MM = {0: None, 1: 25.4, 2: 304.8, 4: 1.0, 5: 10.0, 6: 1000.0, 8: 0.0000254, 9: 0.0254, 10: 914.4}
SCALES = (1.0, 0.5, 2.0, 0.75, 4 / 3)


def dxf_walls(path: str, layers: str = WALL_LAYERS, exclude: str = NOT_WALL_LAYERS,
              units_mm: Optional[float] = None) -> List[LineString]:
    """Wall lines of a DXF's model space, blocks resolved, in mm."""
    import ezdxf
    from ezdxf import path as ezpath
    from ezdxf.disassemble import recursive_decompose

    doc = ezdxf.readfile(path)
    k = units_mm or UNITS_MM.get(int(doc.header.get("$INSUNITS", 0))) or 1.0
    inc, exc = re.compile(layers, re.I), re.compile(exclude, re.I) if exclude else None
    out = []
    for e in recursive_decompose(doc.modelspace()):
        layer = e.dxf.get("layer", "")
        if not inc.search(layer) or (exc and exc.search(layer)):
            continue
        try:
            paths = ezpath.from_hatch(e) if e.dxftype() == "HATCH" else [ezpath.make_path(e)]
        except (TypeError, ValueError, AttributeError):
            continue
        for p in paths:
            pts = [(v.x * k, v.y * k) for v in p.flattening(distance=max(1.0, 5.0 / k))]
            if len(pts) >= 2:
                ln = LineString(pts)
                if ln.length > 0:
                    out.append(ln)
    return out


def _outline(polys: Sequence[Polygon]):
    u = unary_union(polys)
    return u.boundary


def _raster_lines(geoms, origin, px: float, shape, width: int):
    from PIL import Image, ImageDraw
    img = Image.new("L", (shape[1], shape[0]), 0)
    d = ImageDraw.Draw(img)
    x0, y0 = origin
    for g in geoms:
        for ln in getattr(g, "geoms", [g]):
            c = [((x - x0) / px, (y - y0) / px) for x, y in ln.coords]
            if len(c) >= 2:
                d.line(c, fill=1, width=width)
    return np.asarray(img, dtype=float)


def _best_shift(dwg, ours, px: float):
    """(dx, dy) mm to move ``ours`` onto ``dwg`` and the share of our outline that then lands on it."""
    dx0, dy0, dx1, dy1 = unary_union(dwg).bounds
    ox0, oy0, ox1, oy1 = unary_union(ours).bounds
    shp_d = (int((dy1 - dy0) / px) + 3, int((dx1 - dx0) / px) + 3)
    shp_o = (int((oy1 - oy0) / px) + 3, int((ox1 - ox0) / px) + 3)
    B = _raster_lines(dwg, (dx0, dy0), px, shp_d, 3)
    A = _raster_lines(ours, (ox0, oy0), px, shp_o, 1)
    H, W = B.shape[0] + A.shape[0], B.shape[1] + A.shape[1]
    corr = np.fft.irfft2(np.fft.rfft2(B, (H, W)) * np.conj(np.fft.rfft2(A, (H, W))), (H, W))
    iy, ix = np.unravel_index(int(np.argmax(corr)), corr.shape)
    dy = iy if iy < H - A.shape[0] else iy - H
    dx = ix if ix < W - A.shape[1] else ix - W
    return (dx0 - ox0 + dx * px, dy0 - oy0 + dy * px), float(corr[iy, ix]) / max(1.0, A.sum())


def _samples(geom, step: float) -> List[Point]:
    pts = []
    for ln in getattr(geom, "geoms", [geom]):
        if ln.length <= 0:
            continue
        n = max(1, int(ln.length // step))
        pts += [ln.interpolate(i * ln.length / n) for i in range(n + 1)]
    return pts


def measure(ours: Sequence[Polygon], dwg_lines: Sequence[LineString], tol: float = 75.0,
            scales: Sequence[float] = SCALES) -> dict:
    outline = _outline(ours)
    ext = unary_union(dwg_lines).bounds
    coarse = max(100.0, max(ext[2] - ext[0], ext[3] - ext[1]) / 3000)
    best = None
    for s in scales:
        for rot in (0, 90, 180, 270):
            g = affinity.rotate(affinity.scale(outline, s, s, origin=(0, 0)), rot, origin=(0, 0))
            (dx, dy), score = _best_shift(dwg_lines, [g], coarse)
            # a right-sized model wins a near tie: other sizes only when clearly better
            key = score + (0.05 if s == 1.0 else 0.0)
            if best is None or key > best[0]:
                best = (key, s, rot, dx, dy, score)
    _, s, rot, dx, dy, _ = best
    g = affinity.translate(affinity.rotate(affinity.scale(outline, s, s, origin=(0, 0)), rot, origin=(0, 0)), dx, dy)
    # refine on the DWG lines near the model: 20 mm, then 5 mm (10 mm on a big model)
    size = max(g.bounds[2] - g.bounds[0], g.bounds[3] - g.bounds[1])
    for px, margin in ((20.0, 3 * coarse), (5.0 if size < 30000 else 10.0, 60.0)):
        win = box(*g.bounds).buffer(margin)
        near = [l.intersection(win) for l in dwg_lines if l.intersects(win)]
        near = [l for l in near if not l.is_empty]
        if not near:
            break
        (rx, ry), _ = _best_shift(near, [g], px)
        g = affinity.translate(g, rx, ry)
        dx, dy = dx + rx, dy + ry
    hull = g.convex_hull.buffer(tol)
    inside = [l.intersection(hull) for l in dwg_lines if l.intersects(hull)]
    inside = [l for l in inside if not l.is_empty and l.length > 0]
    tree_d = STRtree(inside) if inside else None
    ours_pts = _samples(g, 50.0)
    dists = []
    for p in ours_pts:
        if tree_d is None:
            dists.append(np.inf)
            continue
        i = tree_d.nearest(p)
        dists.append(inside[int(i)].distance(p))
    dists = np.array(dists)
    model_lines = list(getattr(g, "geoms", [g]))
    tree_o = STRtree(model_lines)
    dwg_pts = [p for l in inside for p in _samples(l, 50.0)]
    rec = [model_lines[int(tree_o.nearest(p))].distance(p) <= tol for p in dwg_pts]
    hit = dists <= tol
    return {"precision": round(float(hit.mean()) if len(hit) else 0.0, 3),
            "recall": round(float(np.mean(rec)) if rec else 0.0, 3),
            "median_offset_mm": round(float(np.median(dists[hit])) if hit.any() else float("nan"), 1),
            "scale_found": round(s, 3), "rotation_deg": rot, "shift_mm": [round(dx, 1), round(dy, 1)],
            "tol_mm": tol, "model_outline_m": round(g.length / 1000, 1),
            "dwg_wall_lines_m_in_area": round(sum(l.length for l in inside) / 1000, 1)}


def convert_dwgs(oda_exe: str, dwgs: Sequence[str], out_dir: str, version: str = "ACAD2018") -> None:
    """DWG -> DXF with ODA File Converter (its command line: in folder, out folder, version, type,
    recurse, audit, filter). One folder at a time, so files of one folder go together."""
    os.makedirs(out_dir, exist_ok=True)
    by_dir = {}
    for d in dwgs:
        by_dir.setdefault(os.path.dirname(os.path.abspath(d)), []).append(os.path.basename(d))
    for folder, names in by_dir.items():
        for name in names:
            subprocess.run([oda_exe, folder, os.path.abspath(out_dir), version, "DXF", "0", "1", name],
                           check=False, timeout=600)


def model_walls(model_3d: str) -> List[Polygon]:
    from model3d.compare import _walls_from_glb
    return _walls_from_glb(os.path.join(model_3d, "model.glb"))


def find_built(models_root: str):
    """(sheet stem, model 3d folder, view title, scale) for every built view under a root that holds
    build_sheet outputs (``sheets/*.json`` beside the folders, at any depth)."""
    out = []
    for sj in glob.glob(os.path.join(models_root, "**", "sheets", "*.json"), recursive=True):
        root = os.path.dirname(os.path.dirname(sj))
        s = json.load(open(sj, encoding="utf-8"))
        stem = os.path.splitext(s["pdf"])[0]
        for v in s.get("views", []):
            if v.get("folder"):
                out.append((stem, os.path.join(root, v["folder"], "3d"), v.get("title", ""), v.get("scale_text", "")))
    return sorted(out)


def write_summary(path: str, results: list) -> None:
    ok = [r for r in results if "precision" in r]
    lines = [f"# Accuracy against the DWG, {datetime.date.today().isoformat()}", "",
             f"{len(ok)} models measured, {len(results) - len(ok)} not ({', '.join(sorted({r.get('status', '') for r in results if 'precision' not in r})) or 'none'}).", "",
             "| Sheet | View | Scale | Precision | Recall | Median offset | Scale found |",
             "|---|---|---|---:|---:|---:|---:|"]
    for r in ok:
        lines.append(f"| {r['sheet']} | {r['title'][:40]} | {r['scale']} | {r['precision']:.0%} | {r['recall']:.0%} | "
                     f"{r['median_offset_mm']} mm | {r['scale_found']} |")
    if ok:
        med = lambda k: float(np.median([r[k] for r in ok]))
        lines += ["", f"Median precision {med('precision'):.0%}, median recall {med('recall'):.0%}; "
                      f"scale right on {sum(r['scale_found'] == 1.0 for r in ok)} of {len(ok)}."]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", help="root holding build_sheet outputs (e.g. runs/<date>-coverage/models)")
    ap.add_argument("--dxf-dir", help="folder of <SHEET>.dxf files")
    ap.add_argument("--model", help="one model's 3d folder")
    ap.add_argument("--dxf", help="its DXF")
    ap.add_argument("--dwg-dir", help="where <SHEET>.dwg files are, for --oda")
    ap.add_argument("--oda", help="ODAFileConverter.exe: convert the DWGs a model needs into --dxf-dir")
    ap.add_argument("--tol", type=float, default=75.0)
    ap.add_argument("--out", default=os.path.join("runs", datetime.date.today().strftime("%Y%m%d") + "-accuracy"))
    args = ap.parse_args(argv)
    if args.model:
        jobs = [(os.path.splitext(os.path.basename(args.dxf))[0], args.model, "", "", args.dxf)]
    else:
        jobs = [(stem, m, t, s, os.path.join(args.dxf_dir, stem + ".dxf")) for stem, m, t, s in find_built(args.models)]
        if args.oda:
            need = sorted({os.path.join(args.dwg_dir, stem + ".dwg") for stem, _, _, _, dxf in jobs
                           if not os.path.exists(dxf) and os.path.exists(os.path.join(args.dwg_dir, stem + ".dwg"))})
            convert_dwgs(args.oda, need, args.dxf_dir)
    os.makedirs(args.out, exist_ok=True)
    results = []
    cache = {}
    for stem, model, title, scale, dxf in jobs:
        r = {"sheet": stem, "model": model, "title": title, "scale": scale}
        if not os.path.exists(dxf):
            r["status"] = "no DXF"
        else:
            try:
                if dxf not in cache:
                    cache[dxf] = dxf_walls(dxf)
                lines = cache[dxf]
                if not lines:
                    r["status"] = "no wall lines in the DWG"
                else:
                    r.update(measure(model_walls(model), lines, tol=args.tol))
            except Exception as e:  # one bad file must not stop the run
                r["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"
        results.append(r)
        print(f"{stem} {title[:40]:40} " + (f"precision {r['precision']:.0%} recall {r['recall']:.0%} "
                                           f"offset {r['median_offset_mm']} mm scale {r['scale_found']}"
                                           if "precision" in r else r["status"]), flush=True)
    with open(os.path.join(args.out, "accuracy.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    write_summary(os.path.join(args.out, "summary.md"), results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
