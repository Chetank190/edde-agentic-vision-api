"""A still picture of a model.glb: isometric, depth-buffered, on a clear background.

Each part is drawn in its ``PART_COLORS`` colour, shaded by how its faces meet the light; wall tops
in ``CAP_COLOR``, as a section cuts them; glass is blended over what is behind it. On the floor a
1 m grid (darker every 5 m) and on every part its outline are drawn where they are not hidden. The
view is the plan turned ``turn_deg`` and seen from ``tilt_deg`` above (not mirrored), so it can sit
beside the 2D plan.

    vedde-agentic\\Scripts\\python.exe model3d\\preview.py RUN_DIR\\model.glb [--out preview_3d.png]
"""
import argparse
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model3d.export import CAP_COLOR, CAPPED, hex_rgba, part_rgba  # noqa: E402

LIGHT = np.array([0.45, 0.8, 0.4]) / np.linalg.norm([0.45, 0.8, 0.4])
EDGE_RGB = np.array([43, 47, 54], dtype=float)
GRID_MINOR, GRID_MAJOR = 0.80, 0.62  # how much a grid line darkens the floor


def _camera(tilt_deg: float, turn_deg: float) -> np.ndarray:
    a, b = np.radians(tilt_deg), np.radians(turn_deg)
    turn = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    tilt = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    return tilt @ turn


def _raster(rgb, alpha, zbuf, xy, z, color, blend=None):
    h, w = zbuf.shape
    x0, x1 = max(int(np.floor(xy[:, 0].min())), 0), min(int(np.ceil(xy[:, 0].max())), w - 1)
    y0, y1 = max(int(np.floor(xy[:, 1].min())), 0), min(int(np.ceil(xy[:, 1].max())), h - 1)
    if x1 < x0 or y1 < y0:
        return
    xs, ys = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
    (ax, ay), (bx, by), (cx, cy) = xy
    den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
    if abs(den) < 1e-9:
        return
    w1 = ((by - cy) * (xs - cx) + (cx - bx) * (ys - cy)) / den
    w2 = ((cy - ay) * (xs - cx) + (ax - cx) * (ys - cy)) / den
    w3 = 1 - w1 - w2
    zz = w1 * z[0] + w2 * z[1] + w3 * z[2]
    sub = zbuf[y0:y1 + 1, x0:x1 + 1]
    m = (w1 >= -1e-6) & (w2 >= -1e-6) & (w3 >= -1e-6) & (zz > sub)
    region = rgb[y0:y1 + 1, x0:x1 + 1]
    if blend is None:
        sub[m] = zz[m]
        region[m] = color
        alpha[y0:y1 + 1, x0:x1 + 1][m] = 255
    else:  # glass: blend over what is already there, keep the depth of what is behind
        region[m] = (region[m] * (1 - blend) + np.array(color) * blend).astype(np.uint8)
        a = alpha[y0:y1 + 1, x0:x1 + 1]
        a[m] = np.maximum(a[m], int(255 * blend))


def _lines(rgb, zbuf, a2d, b2d, za, zb, tol, color=None, factor=None, width=1):
    """Draw segments a->b (pixel coords, depths) where nothing nearer hides them: blend to
    ``color`` or darken by ``factor``."""
    if len(a2d) == 0:
        return
    h, w = zbuf.shape
    n = np.maximum(np.ceil(np.linalg.norm(b2d - a2d, axis=1) * 1.5).astype(int), 2)
    idx = np.repeat(np.arange(len(a2d)), n)
    t = np.concatenate([np.linspace(0, 1, k) for k in n])
    pts = a2d[idx] + (b2d[idx] - a2d[idx]) * t[:, None]
    dep = za[idx] + (zb[idx] - za[idx]) * t
    offsets = [(0, 0)] + ([(1, 0), (0, 1)] if width > 1 else [])
    for dx, dy in offsets:
        px = np.floor(pts[:, 0]).astype(int) + dx
        py = np.floor(pts[:, 1]).astype(int) + dy
        ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
        px, py, d = px[ok], py[ok], dep[ok]
        vis = d + tol >= zbuf[py, px]
        px, py = px[vis], py[vis]
        if factor is not None:
            rgb[py, px] = (rgb[py, px] * factor).astype(np.uint8)
        else:
            rgb[py, px] = (rgb[py, px] * 0.25 + color * 0.75).astype(np.uint8)


def render_preview(glb_path: str, png_path: str, width: int = 1400, tilt_deg: float = 32.0,
                   turn_deg: float = 40.0, supersample: int = 2, pad: int = 30,
                   grid_m: Optional[float] = 1.0, edges: bool = True) -> str:
    import trimesh

    scene = trimesh.load(glb_path)
    geoms = list(scene.geometry.items()) if hasattr(scene, "geometry") else [("walls", scene)]
    geoms = [g for g in geoms if g[0] != "plan"]  # the drawing on the floor is for the viewer; the still shows the model
    cam = _camera(tilt_deg, turn_deg)
    allv = np.vstack([g.vertices for _, g in geoms])
    centre = allv.mean(axis=0)
    P = (allv - centre) @ cam.T
    W = width * supersample
    s = (W - 2 * pad * supersample) / max(np.ptp(P[:, 0]), 1e-9)
    H = max(int(np.ptp(P[:, 1]) * s + 2 * pad * supersample), 1)
    off = np.array([P[:, 0].min(), P[:, 1].max()])

    def project(v):
        p = (np.asarray(v, dtype=float) - centre) @ cam.T
        return np.c_[(p[:, 0] - off[0]) * s + pad * supersample, (off[1] - p[:, 1]) * s + pad * supersample], p[:, 2]

    rgb = np.zeros((H, W, 3), np.uint8)
    alpha = np.zeros((H, W), np.uint8)
    zbuf = np.full((H, W), -np.inf)
    cap = np.array(hex_rgba(CAP_COLOR)[:3], dtype=float)
    solid = [x for x in geoms if x[0] != "glass"]
    for name, g in solid:
        xy, z = project(g.vertices)
        nrm = g.face_normals @ cam.T
        base = np.array(part_rgba(name)[:3], dtype=float)
        up = g.face_normals[:, 1] > 0.9
        for f, face in enumerate(g.faces):
            shade = 0.58 + 0.42 * abs(float(nrm[f] @ LIGHT))
            col = cap if (name in CAPPED and up[f]) else base
            if name == "rooms":  # each room in its own colour, from the glb
                col = np.asarray(g.visual.face_colors[f][:3], dtype=float)
            _raster(rgb, alpha, zbuf, xy[face], z[face], (col * shade).astype(np.uint8))

    tol = 0.02  # metres: a line on the surface that is nearest passes; one behind a wall does not
    floor = dict(geoms).get("floor")
    if grid_m and floor is not None:
        (x0, y0, z0), (x1, y1, z1) = floor.bounds
        top = y1
        for major in (False, True):
            step = grid_m * (5 if major else 1)
            xs = np.arange(np.ceil(x0 / step) * step, x1 + 1e-9, step)
            zs = np.arange(np.ceil(z0 / step) * step, z1 + 1e-9, step)
            a = np.r_[np.c_[xs, np.full_like(xs, top), np.full_like(xs, z0)], np.c_[np.full_like(zs, x0), np.full_like(zs, top), zs]]
            b = np.r_[np.c_[xs, np.full_like(xs, top), np.full_like(xs, z1)], np.c_[np.full_like(zs, x1), np.full_like(zs, top), zs]]
            a2d, za = project(a)
            b2d, zb = project(b)
            _lines(rgb, zbuf, a2d, b2d, za, zb, tol, factor=GRID_MAJOR if major else GRID_MINOR,
                   width=supersample if major else 1)
    if edges:
        for name, g in solid:
            if name == "floor":
                continue
            m = g.copy()
            m.merge_vertices()  # the glb keeps one set of vertices per face; edges need them shared
            sharp = m.face_adjacency_edges[m.face_adjacency_angles > np.radians(25)]
            if len(sharp) == 0:
                continue
            a2d, za = project(m.vertices[sharp[:, 0]])
            b2d, zb = project(m.vertices[sharp[:, 1]])
            _lines(rgb, zbuf, a2d, b2d, za, zb, tol, color=EDGE_RGB, width=supersample)

    for name, g in geoms:  # glass last, blended
        if name != "glass":
            continue
        xy, z = project(g.vertices)
        nrm = g.face_normals @ cam.T
        base = np.array(part_rgba(name)[:3], dtype=float)
        for f, face in enumerate(g.faces):
            shade = 0.58 + 0.42 * abs(float(nrm[f] @ LIGHT))
            _raster(rgb, alpha, zbuf, xy[face], z[face], (base * shade).astype(np.uint8), blend=0.45)

    img = Image.fromarray(np.dstack([rgb, alpha]), "RGBA").resize((W // supersample, H // supersample), Image.LANCZOS)
    os.makedirs(os.path.dirname(os.path.abspath(png_path)), exist_ok=True)
    img.save(png_path)
    return png_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("glb")
    ap.add_argument("--out", default="")
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--no-grid", action="store_true")
    ap.add_argument("--no-edges", action="store_true")
    args = ap.parse_args(argv)
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.glb)), "preview_3d.png")
    print("->", render_preview(args.glb, out, width=args.width, grid_m=None if args.no_grid else 1.0,
                               edges=not args.no_edges))
    return 0


if __name__ == "__main__":
    sys.exit(main())
