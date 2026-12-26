"""Extrude wall polygons (and doors, glass, fixture blocks) to a glTF (.glb) and write a
self-contained three.js viewer.

Units: metres, Y up (glTF convention). The plan is drawn in the X/-Z plane: plan x -> X,
plan y (mm, already flipped by ``WallModel.to_mm``) -> -Z. Every part is one mesh named after it
(``walls``, ``floor``, ``doors``, ``lintels``, ``glass``, ``plumbing`` ...), coloured from
``PART_COLORS``; the viewer's legend turns each part on and off by that name.
"""

import base64
import io
import json
import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import Polygon, box as shp_box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

Y_UP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)

# part name -> colour; the order is the legend's order. An architectural palette: warm white walls
# with dark cut tops (as a section cuts them), oak doors, pale blue glass, porcelain fixtures, light
# oak casework, steel-blue equipment, sage furniture, a light concrete floor.
PART_COLORS = OrderedDict([
    ("walls", "#e9e4d8"), ("lintels", "#ddd6c7"), ("doors", "#9a6a3a"), ("fire_doors", "#b3261e"), ("glass", "#7fc4e8"),
    ("plumbing", "#f4f7fa"), ("casework", "#d4b48a"), ("equipment", "#6f86a6"), ("furniture", "#93ab8c"),
    ("floor", "#d6d2c9"), ("plan", "#ffffff"), ("rooms", "#f2d7a8"),
    ("fire_separation", "#e03c31"), ("egress", "#1f9d55"), ("pressurized", "#c026d3"),
    ("demolished", "#d9534f"), ("new", "#3d8bd9"),
])
CAP_COLOR = "#3b4049"  # the top of every wall, as a section drawing cuts it
CAPPED = ("walls", "lintels")
PART_LABELS = {
    "walls": "Walls", "lintels": "Wall above doors", "doors": "Doors", "glass": "Glass",
    "plumbing": "Plumbing fixtures", "casework": "Casework", "equipment": "Equipment",
    "furniture": "Furniture", "floor": "Floor slab", "plan": "2D plan on the floor",
    "rooms": "Rooms", "fire_separation": "Fire separations", "egress": "Exit routes",
    "fire_doors": "Doors in fire separations", "pressurized": "Pressurized rooms",
    "demolished": "Walls removed (demolition)", "new": "New walls",
}
GLASS_ALPHA = 110


def hex_rgba(color: str, alpha: int = 255) -> List[int]:
    h = color.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


def part_rgba(name: str) -> List[int]:
    return hex_rgba(PART_COLORS.get(name, "#969696"), GLASS_ALPHA if name == "glass" else 255)


@dataclass
class Prism:
    """Polygons (plan mm, the same frame as the walls) raised from ``z0_m`` to ``z1_m``."""
    name: str
    polys_mm: List[Polygon]
    z0_m: float
    z1_m: float


def _prisms(polys_m: Sequence[Polygon], z0: float, z1: float) -> List[trimesh.Trimesh]:
    out = []
    for p in polys_m:
        if p.is_empty or p.area <= 1e-6 or z1 <= z0:
            continue
        # counter-clockwise outline (to_mm flips y, and a clockwise one extrudes inside out), and no
        # points in a straight line between their neighbours (the union of wall strips leaves them;
        # they leave the extrusion open): 1 um, nothing real moves
        q = p.simplify(1e-6, preserve_topology=True)
        if q.is_empty or q.geom_type != "Polygon":
            q = p
        m = trimesh.creation.extrude_polygon(orient(q, 1.0), z1 - z0)
        if z0:
            m.apply_translation([0, 0, z0])
        out.append(m)
    return out


def _finish(mesh: trimesh.Trimesh, name: str) -> trimesh.Trimesh:
    mesh.apply_transform(Y_UP)
    mesh.unmerge_vertices()  # one colour per face survives the export as vertex colours
    colors = np.tile(part_rgba(name), (len(mesh.faces), 1))
    if name in CAPPED:
        colors[mesh.face_normals[:, 1] > 0.9] = hex_rgba(CAP_COLOR)
    mesh.visual.face_colors = colors
    return mesh


def _mesh(polys_m: Sequence[Polygon], z0: float, z1: float, name: str) -> Optional[trimesh.Trimesh]:
    parts = _prisms(polys_m, z0, z1)
    return _finish(trimesh.util.concatenate(parts), name) if parts else None


def _have_manifold() -> bool:
    try:
        import manifold3d  # noqa: F401
        return True
    except ImportError:
        return False


def _solid(parts: List[trimesh.Trimesh], cuts: List[trimesh.Trimesh]) -> Optional[trimesh.Trimesh]:
    """One closed solid from wall prisms that touch or overlap, with ``cuts`` taken out (Manifold).
    Without ``manifold3d`` the prisms are only put together, as before, and nothing is cut."""
    if not parts:
        return None
    if not _have_manifold():
        return trimesh.util.concatenate(parts)
    solids = [m for m in parts if m.is_volume]
    loose = [m for m in parts if not m.is_volume]  # kept as they are, never fed to a boolean
    cuts = [m for m in cuts if m.is_volume]
    pieces = list(loose)
    if solids:
        solid = trimesh.boolean.union(solids, engine="manifold") if len(solids) > 1 else solids[0]
        if cuts:
            solid = trimesh.boolean.difference([solid] + cuts, engine="manifold")
        if len(solid.faces):
            pieces.insert(0, solid)
    if not pieces:
        return None
    return pieces[0] if len(pieces) == 1 else trimesh.util.concatenate(pieces)


def extrude(polys_mm: List[Polygon], height_m: float = 3.0, floor: bool = True,
            floor_thickness_m: float = 0.1, extras: Sequence[Prism] = (),
            cuts: Sequence[Prism] = (), plan=None, rooms: Sequence = ()) -> trimesh.Scene:
    """``cuts``: openings (window sill to head) taken out of the walls; the walls themselves are
    merged into one clean solid first, so pieces that touch share no faces.

    ``plan``: ``(image, (x0, y0, x1, y1))``, the drawing of the view and the rectangle it covers in
    plan mm (the walls' frame, y up). It is laid on the floor, 2 mm above the slab, as a textured
    quad named ``plan``: every wall should stand on its own drawn line.

    ``rooms``: ``(polygon in plan mm, rgba)`` per room, laid 4-8 mm above the floor as one part
    named ``rooms``, each room in its own colour. ``scene.metadata["origin_m"]`` keeps the plan
    point (m) the model starts from, so labels can be placed in the same frame."""
    scene = trimesh.Scene()
    if not polys_mm:
        return scene
    polys_m = [affinity.scale(p, 0.001, 0.001, origin=(0, 0)) for p in polys_mm]
    minx = min(p.bounds[0] for p in polys_m)
    miny = min(p.bounds[1] for p in polys_m)

    def to_m(polys):
        return [affinity.translate(affinity.scale(p, 0.001, 0.001, origin=(0, 0)), -minx, -miny) for p in polys]

    polys_m = [affinity.translate(p, -minx, -miny) for p in polys_m]
    scene.metadata["origin_m"] = [minx, miny]
    cutters = [m for c in cuts for m in _prisms(to_m(c.polys_mm), c.z0_m, c.z1_m)]
    walls = _solid(_prisms(polys_m, 0.0, height_m), cutters)
    if walls is not None:
        scene.add_geometry(_finish(walls, "walls"), node_name="walls", geom_name="walls")
    grouped: "OrderedDict[str, List[Prism]]" = OrderedDict()
    for prism in extras:
        grouped.setdefault(prism.name, []).append(prism)
    for name, prisms in grouped.items():
        meshes = [m for m in (_mesh(to_m(p.polys_mm), p.z0_m, p.z1_m, name) for p in prisms) if m is not None]
        if meshes:
            scene.add_geometry(trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0],
                               node_name=name, geom_name=name)
    if floor:
        b = unary_union(polys_m).bounds
        slab = trimesh.creation.extrude_polygon(shp_box(b[0], b[1], b[2], b[3]), floor_thickness_m)
        slab.apply_translation([0, 0, -floor_thickness_m])
        slab.apply_transform(Y_UP)
        slab.visual.face_colors = part_rgba("floor")
        scene.add_geometry(slab, node_name="floor", geom_name="floor")
    room_meshes = []
    for poly_mm, rgba in rooms:
        for m in _prisms(to_m([poly_mm]), 0.004, 0.008):
            m.apply_transform(Y_UP)
            m.unmerge_vertices()
            m.visual.face_colors = np.tile(rgba, (len(m.faces), 1))
            room_meshes.append(m)
    if room_meshes:
        scene.add_geometry(trimesh.util.concatenate(room_meshes), node_name="rooms", geom_name="rooms")
    if plan is not None:
        image, (x0, y0, x1, y1) = plan
        x0, x1 = x0 / 1000 - minx, x1 / 1000 - minx
        y0, y1 = y0 / 1000 - miny, y1 / 1000 - miny
        quad = trimesh.Trimesh(vertices=[[x0, y0, 0.002], [x1, y0, 0.002], [x1, y1, 0.002], [x0, y1, 0.002]],
                               faces=[[0, 1, 2], [0, 2, 3]], process=False)
        quad.apply_transform(Y_UP)
        # uv origin bottom left: the image's left / bottom edge is the rectangle's x0 / y0 (y up)
        quad.visual = trimesh.visual.TextureVisuals(uv=[[0, 0], [1, 0], [1, 1], [0, 1]], image=image.convert("RGB"))
        scene.add_geometry(quad, node_name="plan", geom_name="plan")
    return scene


def write_glb(scene: trimesh.Scene, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    data = scene.export(file_type="glb")
    with open(path, "wb") as fh:
        fh.write(data)
    return path


VIEWER = """<!doctype html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>html,body{{margin:0;height:100%;background:#eef0f3;color:#1f2933;font:13px Segoe UI,Arial,sans-serif}}
.card{{position:absolute;z-index:2;background:rgba(255,255,255,.92);border:1px solid #d5d9df;border-radius:8px;padding:10px 12px;box-shadow:0 2px 8px rgba(0,0,0,.08)}}
#info{{left:12px;top:12px;max-width:360px;max-height:calc(100vh - 110px);overflow:auto}}
#info summary{{cursor:pointer;font-weight:600;line-height:1.5}}
#info summary .q{{display:block;font-weight:400;margin-left:14px}}
#info .why{{margin:8px 0 0 18px;padding:0;color:#4a5462}}
#info table{{border-collapse:collapse;margin-top:8px}}
#info th{{text-align:left;font-weight:400;color:#5b6573;padding:2px 12px 2px 0;vertical-align:top;white-space:nowrap}}
#info td{{padding:2px 0}}
#info .raw{{margin-top:8px;color:#5b6573}}
#info .raw summary{{font-weight:400}}
#info pre{{font:11px Consolas,monospace;margin:4px 0 0;white-space:pre-wrap;color:#1f2933}}
#legend{{right:12px;top:12px;min-width:190px;max-height:calc(100vh - 40px);overflow:auto}}
#legend > summary{{cursor:pointer;font-weight:700;margin-bottom:6px}}
#legend label{{display:block;margin:3px 0;cursor:pointer}}
#legend .sw{{display:inline-block;width:12px;height:12px;margin:0 6px -1px 4px;border-radius:2px;border:1px solid rgba(0,0,0,.25)}}
#legend .note{{margin-top:6px;color:#5b6573;font-size:12px}}
#views{{left:12px;bottom:12px}}
#views button{{font:13px Segoe UI,Arial,sans-serif;margin-right:6px;padding:5px 12px;border:1px solid #b9c0ca;border-radius:6px;background:#fff;cursor:pointer}}
#views button.on{{background:#13202e;color:#fff;border-color:#13202e}}
#mres{{display:inline-block;margin-left:6px;font-weight:600}}
#hint{{display:block;margin-top:6px;color:#5b6573;font-size:12px}}
.grade{{font-weight:700;padding:1px 8px;border-radius:4px;color:#fff}}
.rlabel{{position:absolute;z-index:1;left:0;top:0;pointer-events:none;font:600 11px Segoe UI,Arial,sans-serif;color:#13202e;
  background:rgba(255,255,255,.82);border:1px solid #c9ced6;border-radius:4px;padding:1px 5px;white-space:nowrap}}
.rlabel span{{font-weight:400;color:#4a5462}}
.rlabel.minor{{font-weight:400;font-size:10px;color:#4a5462;background:rgba(255,255,255,.7);padding:0 4px}}</style>
<script type="importmap">{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}</script></head>
<body>{info}
<details id="legend" class="card" open><summary>Parts</summary><div id="parts"></div><hr>
<label><input type="checkbox" id="grid" checked> Grid (1 m)</label>
<label><input type="checkbox" id="edges" checked> Outlines</label>
<div class="note">Grid squares are 1 m; darker lines every 5 m.<br>Wall tops are drawn dark, as a section cuts them.</div></details>
<div id="views" class="card">{presets}<button id="iso">3D view</button><button id="top">Top view</button><button id="measure">Measure</button><span id="mres"></span><span id="hint"></span></div>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';
const LEGEND = {legend};
const glb = Uint8Array.from(atob("{b64}"), c => c.charCodeAt(0)).buffer;
// a logarithmic depth buffer keeps the plan (2 mm above the slab) and the room colours on top on a
// large floor: with a plain one the slab showed through half of a 75 m plan in the top view
const renderer = new THREE.WebGLRenderer({{antialias: true, logarithmicDepthBuffer: true}});
renderer.setPixelRatio(devicePixelRatio); renderer.setSize(innerWidth, innerHeight); document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene(); scene.background = new THREE.Color(0xeef0f3);
scene.add(new THREE.HemisphereLight(0xffffff, 0xb9b4aa, 2.1));
const sun = new THREE.DirectionalLight(0xffffff, 1.5); sun.position.set(25, 40, 18); scene.add(sun);
const camera = new THREE.PerspectiveCamera(45, innerWidth/innerHeight, 0.05, 2000);
const controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true;
controls.zoomToCursor = true;  // the wheel zooms towards the pointer, so an edge can be looked at closely
controls.listenToKeyEvents(window); controls.keyPanSpeed = 25;  // arrow keys move the view
// 3D view: drag turns, right-drag moves; top view: drag moves the plan like a map, right-drag turns
const ORBIT = {{ LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN }};
const MAP = {{ LEFT: THREE.MOUSE.PAN, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE }};
const HINT = {{
  iso: 'Drag: turn \u00b7 right-drag or Shift+drag: move \u00b7 wheel: zoom where you point \u00b7 arrow keys: move \u00b7 double-click: turn around that point',
  top: 'Drag: move \u00b7 right-drag: turn \u00b7 wheel: zoom where you point \u00b7 arrow keys: move \u00b7 double-click: centre there' }};
const setMode = m => {{ controls.mouseButtons = m === 'top' ? MAP : ORBIT; document.getElementById('hint').textContent = HINT[m]; }};
const edges = [];
new GLTFLoader().parse(glb, '', g => {{
  scene.add(g.scene);
  const parts = {{}};
  g.scene.traverse(o => {{
    if (!o.isMesh) return;
    const key = Object.keys(LEGEND).find(k => (o.name || '').startsWith(k) || ((o.parent && o.parent.name) || '').startsWith(k));
    o.material = o.material.clone();  // the glb has no materials: three.js shares one default across parts
    o.material.roughness = 0.85; o.material.metalness = 0.0;
    if (key === 'plan') o.material = new THREE.MeshBasicMaterial({{map: o.material.map}});  // unlit: reads like paper
    if (key === 'rooms') {{ o.material.transparent = true; o.material.opacity = 0.55; o.material.depthWrite = false; }}
    if (key === 'glass') {{ o.material.transparent = true; o.material.opacity = 0.35; o.material.depthWrite = false; }}
    else if (key !== 'floor' && key !== 'plan' && key !== 'rooms') {{
      const line = new THREE.LineSegments(new THREE.EdgesGeometry(o.geometry, 25),
        new THREE.LineBasicMaterial({{color: 0x2b2f36, transparent: true, opacity: 0.55}}));
      o.add(line); edges.push(line);
    }}
    if (key) (parts[key] = parts[key] || []).push(o);
  }});
  const box = document.getElementById('parts'), boxes = {{}};
  const PRESETS = {presets_json};
  for (const [key, p] of Object.entries(LEGEND)) {{
    if (!parts[key]) continue;
    const row = document.createElement('label');
    row.innerHTML = '<input type="checkbox" checked><span class="sw" style="background:' + p.color + '"></span>'
      + p.label + (p.count != null ? ' (' + p.count + ')' : '');
    row.querySelector('input').onchange = e => parts[key].forEach(o => o.visible = e.target.checked);
    boxes[key] = row.querySelector('input');
    box.appendChild(row);
  }}
  // a stacked building (model3d/stack.py): each floor on and off
  const FLOORS = {floors_json};
  if (FLOORS.length) {{
    const hd = document.createElement('div'); hd.className = 'note'; hd.textContent = 'Floors'; box.appendChild(hd);
    for (const fl of FLOORS) {{
      const obj = g.scene.getObjectByName(fl.node);
      if (!obj) continue;
      const row = document.createElement('label'), cb = document.createElement('input');
      cb.type = 'checkbox'; cb.checked = true; cb.onchange = e => obj.visible = e.target.checked;
      row.appendChild(cb); row.appendChild(document.createTextNode(' ' + fl.label));
      box.appendChild(row);
    }}
  }}
  // before / after: each button shows its parts and hides the rest
  for (const [name, keys] of Object.entries(PRESETS)) {{
    document.getElementById('preset-' + name).onclick = () => {{
      for (const [key, objs] of Object.entries(parts)) {{
        const on = !keys || keys.includes(key);
        objs.forEach(o => o.visible = on);
        if (boxes[key]) boxes[key].checked = on;
      }}
    }};
  }}
  const bb = new THREE.Box3().setFromObject(g.scene), c = bb.getCenter(new THREE.Vector3()), s = bb.getSize(new THREE.Vector3());
  const r = Math.max(s.x, s.z) || 10;
  // laid out in Python (grid_layout): 1 m lines on whole metres, 5 m lines on multiples of 5 m
  const GRID = {grid};
  const minor = new THREE.GridHelper(GRID.minor.size, GRID.minor.divisions, 0xb4bac3, 0xc9cdd3);
  const major = new THREE.GridHelper(GRID.major.size, GRID.major.divisions, 0x8a929e, 0x8a929e);
  minor.position.set(GRID.minor.centre[0], 0.004, GRID.minor.centre[1]);
  major.position.set(GRID.major.centre[0], 0.004, GRID.major.centre[1]);
  scene.add(minor, major);
  document.getElementById('grid').onchange = e => {{ minor.visible = major.visible = e.target.checked; }};
  document.getElementById('edges').onchange = e => edges.forEach(l => l.visible = e.target.checked);
  const iso = () => {{ camera.position.set(c.x + r*0.6, r*0.8, c.z + r*0.9); controls.target.copy(c); controls.update(); setMode('iso'); }};
  const top = () => {{ camera.position.set(c.x, r*1.5, c.z + 0.001); controls.target.copy(c); controls.update(); setMode('top'); }};
  document.getElementById('iso').onclick = iso; document.getElementById('top').onclick = top; iso();
  // measuring: two clicks on any visible part (a drag to turn the view is not a click)
  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(), mres = document.getElementById('mres');
  const mbtn = document.getElementById('measure'), marks = new THREE.Group(); scene.add(marks);
  let measuring = false, picked = [], down = null, last = null;
  const clearMarks = () => {{ while (marks.children.length) marks.remove(marks.children[0]); }};
  const dot = p => {{ const m = new THREE.Mesh(new THREE.SphereGeometry(r / 300 + 0.03, 12, 8), new THREE.MeshBasicMaterial({{color: 0xd0342c}})); m.position.copy(p); marks.add(m); }};
  const measureBetween = (a, b) => {{
    const d = a.distanceTo(b), level = Math.hypot(b.x - a.x, b.z - a.z), rise = Math.abs(b.y - a.y);
    marks.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([a, b]), new THREE.LineBasicMaterial({{color: 0xd0342c}})));
    mres.textContent = d.toFixed(2) + ' m  (across ' + level.toFixed(2) + ' m, up ' + rise.toFixed(2) + ' m)';
    last = {{ d, level, rise }}; window.__viewer.lastMeasure = last; return d;
  }};
  mbtn.onclick = () => {{ measuring = !measuring; mbtn.classList.toggle('on', measuring); picked = []; clearMarks();
    mres.textContent = measuring ? 'click two points' : ''; }};
  renderer.domElement.addEventListener('pointerdown', e => {{ down = [e.clientX, e.clientY]; }});
  renderer.domElement.addEventListener('click', e => {{
    if (!measuring || (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5)) return;
    mouse.set(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const meshes = Object.values(parts).flat().filter(o => o.visible);
    const hit = ray.intersectObjects(meshes, false)[0];
    if (!hit) return;
    if (picked.length === 2) {{ picked = []; clearMarks(); }}
    picked.push(hit.point.clone()); dot(hit.point);
    if (picked.length === 2) measureBetween(picked[0], picked[1]);
  }});
  // a double click makes the point under the pointer the centre the view turns and zooms around
  renderer.domElement.addEventListener('dblclick', e => {{
    if (measuring) return;
    mouse.set(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects(Object.values(parts).flat().filter(o => o.visible), false)[0];
    const point = hit ? hit.point : ray.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), new THREE.Vector3());
    if (!point) return;  // off the model and above the horizon
    const shift = point.clone().sub(controls.target);
    controls.target.add(shift); camera.position.add(shift); controls.update();
  }});
  window.__viewer = {{ parts, edges, grids: [minor, major], measureBetween, camera, controls, ready: true }};  // for checks
}});
addEventListener('resize', () => {{ camera.aspect = innerWidth/innerHeight; camera.updateProjectionMatrix(); renderer.setSize(innerWidth, innerHeight); }});
const LABELS = {labels};
// LABELS come most important first (fire tags and exits, named rooms, then the rest by area): a
// label that would cover one already placed is not shown, and comes back when zooming in makes room
const tags = LABELS.map(l => {{ const d = document.createElement('div'); d.className = 'rlabel' + (l.cls ? ' ' + l.cls : '');
  d.innerHTML = l.html; document.body.appendChild(d);
  return {{ d, p: new THREE.Vector3(...l.pos), part: l.part, w: d.offsetWidth, h: d.offsetHeight }}; }});
const overlaps = (a, b) => a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3];
const placeLabels = () => {{
  const placed = [];
  for (const t of tags) {{
    // a label shows while its part (rooms, fire separations, exit routes) is switched on
    const on = window.__viewer && (window.__viewer.parts[t.part] || []).some(o => o.visible);
    const v = t.p.clone().project(camera);
    let show = on && v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
    if (show) {{
      const x = (v.x + 1) / 2 * innerWidth, y = (1 - v.y) / 2 * innerHeight;
      const box = [x - t.w / 2 - 2, y - t.h / 2 - 2, x + t.w / 2 + 2, y + t.h / 2 + 2];
      show = !placed.some(b => overlaps(box, b));
      if (show) {{ placed.push(box); t.d.style.transform = `translate(-50%,-50%) translate(${{x}}px,${{y}}px)`; }}
    }}
    t.d.style.display = show ? '' : 'none';
  }}
  if (window.__viewer) window.__viewer.labelsShown = placed.length;  // for checks
}};
renderer.setAnimationLoop(() => {{ controls.update(); renderer.render(scene, camera); placeLabels(); }});
</script></body></html>
"""


GRADE_COLORS = {"High": "#2e7d32", "Medium": "#9a6200", "Low": "#c62828"}


def grid_layout(x0: float, x1: float, z0: float, z1: float, margin_m: float = 5.0) -> dict:
    """Two floor grids (three.js GridHelper: ``size`` metres wide, ``divisions`` cells, ``centre``
    [x, z]) covering the model plus ``margin_m``: 1 m cells with lines on whole metres, 5 m cells
    with lines on multiples of 5 m, so every 5 m line lies on a 1 m line. A GridHelper's lines sit
    at centre +- size/2 + k * cell: whole-metre lines need a whole centre and an even size, and the
    5 m ones a centre on a multiple of 5 and a size that is a multiple of 10 (it was 25 m for
    UHN-000026 view 2, which put the 5 m lines half a metre off the 1 m ones)."""
    def grid(cell: int) -> dict:
        cx, cz = (round((a + b) / 2 / cell) * cell for a, b in ((x0, x1), (z0, z1)))
        reach = max(cx - x0, x1 - cx, cz - z0, z1 - cz) + margin_m
        half = math.ceil(reach / cell) * cell  # a whole number of cells each side of the centre
        return {"size": 2 * half, "divisions": 2 * half // cell, "centre": [cx, cz]}

    return {"minor": grid(1), "major": grid(5)}


def _labels_json(labels: Sequence[dict]) -> str:
    """Labels for the viewer: ``{"title", "sub", "pos": [x, y, z], "part", "prio", "minor"}``, ``pos``
    in model metres; each shows while its ``part`` (default ``rooms``) is switched on. Highest
    ``prio`` first: where two would overlap on screen, the later one is not shown. ``minor`` draws a
    label smaller and lighter."""
    import html as _html
    items = []
    for l in sorted(labels, key=lambda l: -float(l.get("prio", 0))):  # stable: equal prio keeps its order
        item = {"html": _html.escape(l.get("title", "")) + (f"<br><span>{_html.escape(l['sub'])}</span>" if l.get("sub") else ""),
                "pos": [round(float(v), 3) for v in l["pos"]], "part": l.get("part", "rooms")}
        if l.get("minor"):
            item["cls"] = "minor"
        items.append(item)
    return json.dumps(items).replace("<", "\\u003c")  # a value: str.format leaves its braces alone


# what the info card lists, in this order: info key, row name, format of a number. Every other key
# (the walls' counts in points, line pairs ...) is only under "All numbers", with these.
INFO_ROWS = [
    ("scale", "Scale", None),
    ("wall_height", "Wall height", None),
    ("wall_area_m2", "Wall footprint", "{:,.1f} m\u00b2"),
    ("wall_length_m_est", "Wall length, about", "{:,.0f} m"),
    ("median_thickness_mm", "Wall thickness", "{:,.0f} mm"),
    ("doors", "Door leaves", "{:,}"),
    ("fire_doors", "Doors in fire separations", "{:,}"),
    ("windows", "Glass runs", "{:,}"),
    ("fixture_blocks", "Fixture blocks", "{:,}"),
    ("removed_by_note", "Left out by a removal note", "{:,}"),
    ("rooms", "Rooms", "{:,}"),
    ("pressurized_rooms", "Pressurized rooms", "{:,}"),
    ("fire_separation_m", "Fire separation line", "{:,.1f} m"),
    ("exit_route_m", "Exit routes", "{:,.1f} m"),
    ("before", "Before", None),
    ("after", "After", None),
    ("lined up by walls", "Lined up", None),
    ("kept m2", "Walls kept", "{:,.2f} m\u00b2"),
    ("demolished m2", "Walls removed", "{:,.2f} m\u00b2"),
    ("new m2", "New walls", "{:,.2f} m\u00b2"),
]


NONE_DRAWN = {"fire_separation_m", "exit_route_m"}


def _info_card(info: Optional[dict], quality: Optional[dict], title: str) -> str:
    """The card at the top left: closed, it is one line with the sheet, the view and the grade;
    opened, the grade's reasons, the numbers a reader needs, and every number under "All numbers".
    (It was the raw JSON, over a third of the screen, with the grade on a second card beside it.)"""
    import html as _html
    esc = _html.escape
    info = info or {}
    head = f"<b>{esc(str(info.get('sheet') or title))}</b>"
    if info.get("view"):
        head += f" \u00b7 {esc(str(info['view']))}"
    grade = (quality or {}).get("grade") or info.get("quality")
    reasons = (quality or {}).get("reasons") or []
    body = ""
    if grade:
        head += (f'<span class="q">Quality: <span class="grade" style="background:{GRADE_COLORS.get(grade, "#5b6573")}"'
                 f' title="{esc("; ".join(reasons))}">{esc(grade)}</span></span>')
        body += (f'<ul class="why">{"".join(f"<li>{esc(r)}</li>" for r in reasons)}</ul>' if reasons else
                 '<ul class="why"><li>scale measured, walls confirmed, every check passed</li></ul>')
    rows = []
    for key, name, fmt in INFO_ROWS:
        v = info.get(key)
        if v is None:
            continue
        text = fmt.format(v) if fmt and isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
        if v == 0 and key in NONE_DRAWN:  # the legend names it, the plan draws none
            text = "none drawn"
        rows.append(f"<tr><th>{esc(name)}</th><td>{esc(text)}</td></tr>")
    if rows:
        body += f"<table>{''.join(rows)}</table>"
    raw = json.dumps(info, indent=1, ensure_ascii=False).replace("&", "&amp;").replace("<", "&lt;")
    body += f'<details class="raw"><summary>All numbers</summary><pre>{raw}</pre></details>'
    return f'<details id="info" class="card"><summary>{head}</summary>{body}</details>'


def write_viewer(glb_path: str, html_path: str, title: str = "edde-vision model", info: Optional[dict] = None,
                 legend: Optional[Dict[str, Optional[int]]] = None, quality: Optional[dict] = None,
                 labels: Sequence[dict] = (), part_labels: Optional[Dict[str, str]] = None,
                 presets: Optional[Dict[str, Optional[List[str]]]] = None, floors: Sequence[dict] = ()) -> str:
    """One HTML file with the .glb embedded (opens from disk; three.js loads from unpkg).

    ``legend``: part name -> count (or None) for the parts to list with an on/off box; default walls
    and floor. ``floors``: {"node", "label"} per floor of a stacked building (``model3d/stack.py``): the glb's
    group node and the name of its on/off box."""
    with open(glb_path, "rb") as fh:
        data = fh.read()
    b64 = base64.b64encode(data).decode("ascii")
    lo, hi = trimesh.load(io.BytesIO(data), file_type="glb", force="scene").bounds
    grid = grid_layout(float(lo[0]), float(hi[0]), float(lo[2]), float(hi[2]))
    wanted = legend if legend is not None else {"walls": None, "floor": None}
    wanted = dict(wanted, floor=wanted.get("floor"))
    names = dict(PART_LABELS, **(part_labels or {}))
    items = OrderedDict((k, {"label": names.get(k, k), "color": PART_COLORS.get(k, "#969696"),
                             "count": wanted[k]}) for k in PART_COLORS if k in wanted)
    with open(html_path, "w", encoding="utf-8") as fh:
        fh.write(VIEWER.format(title=title, info=_info_card(info, quality, title), b64=b64,
                               legend=json.dumps(items).replace("<", "\\u003c"), labels=_labels_json(labels),
                               presets="".join(f'<button id="preset-{n}">{n}</button>' for n in (presets or {})),
                               presets_json=json.dumps(presets or {}), grid=json.dumps(grid),
                               floors_json=json.dumps(list(floors)).replace("<", "\\u003c")))
    return html_path
