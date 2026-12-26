"""Vector floor plan -> calibrated wall footprint, doors, glass, fixture blocks -> .glb + viewer.

    vedde-agentic\\Scripts\\python.exe model3d\\build_model.py PDF
        [--page 0] [--cells D6:F9 | --box x0 y0 x1 y1 | --auto-view]
        [--height 3.0] [--printed-scale 1:50 | --scale 1:50 | --mm-per-pt 17.64]
        [--wall-layers WALL] [--no-pairs | --pairs] [--walls-only]
        [--door-height 2.134] [--sill 0.9] [--window-head 2.1] [--out DIR]
        [--vision-view] [--check]

Steps: pick the plan view (explicit cells/box, else ``--auto-view`` heuristics, else whole
page); set the scale (``--printed-scale``: the view's own printed scale, confirmed by its printed
dimensions when they agree); measure fill/pair stats and gate line pairs; build wall polygons;
read doors (swing arcs), glass (glazing lines) and fixture blocks from their CAD layers; extrude;
write ``model.glb``, ``viewer.html``, ``walls_overlay.png`` and ``report.json``. ``--check`` runs
``check_walls`` (vision only when metrics look bad). ``model3d/build_sheet.py`` runs this for every
floor plan on a sheet.
"""

import argparse
import collections
import csv
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import fitz  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from agent.loop import parse_cells  # noqa: E402
from model3d import calibrate as cal  # noqa: E402
from model3d.check_walls import measure_page, metrics_look_ok  # noqa: E402
from model3d.export import PART_COLORS, PART_LABELS, Prism, extrude, part_rgba, write_glb, write_viewer  # noqa: E402
from model3d.find_view import find_plan_view  # noqa: E402
from model3d.fire import find_fire, rated_walls, route_strips
from model3d.pressure import find_pressures, room_pressures  # noqa: E402
from model3d.openings import (CURTAIN_PANEL_LAYERS, find_doors, find_fixtures, find_removal_notes, find_windows,  # noqa: E402
                              glass_runs, opening_cutter, removed_by_notes, window_panes)
from model3d.pair_gate import decide_pairs  # noqa: E402
from model3d.quality import grade_model, wall_checks  # noqa: E402
from model3d.rooms import find_rooms, room_rgba  # noqa: E402
from model3d.walls import NOT_WALL_LAYERS, WALL_LAYERS, build_walls, pt_polys_to_mm  # noqa: E402
from page_source import open_page  # noqa: E402
from tools.tiling import tile  # noqa: E402

DOOR_LEAF_MM = 45.0
DEFAULT_WALL_MM = 120.0  # wall depth for the wall above a door when no wall thickness was measured


NICE_METRES = (0.5, 1, 2, 5, 10, 20, 50, 100)
WALL_OVERLAY_RGB = (255, 0, 0)
UNLAYERED_DOORS = r"(?!)"  # no layer is a door layer on a PDF without layers
# on the overlay the walls found are red, so a part that is red in 3D gets a colour of its own there
OVERLAY_RGB = {"fire_separation": (255, 165, 0), "fire_doors": (230, 90, 0)}


def door_sides(door, rooms, mm_per_pt: float, max_mm: float = 1200.0, step_mm: float = 50.0):
    """(the room a door swings into, the room on its other side), either None: probed straight out from
    the middle of its opening on each side, up to ``max_mm`` (a wall, its frame, a recess). The two nearest
    rooms by distance could both lie on one side, and a room 0.36-0.74 m past a thick wall was missed."""
    from shapely.geometry import Point as _Point
    (hx, hy), (cx, cy) = door.hinge, door.closed_tip
    mx, my = (hx + cx) / 2, (hy + cy) / 2
    length = ((cx - hx) ** 2 + (cy - hy) ** 2) ** 0.5 or 1.0
    nx, ny = -(cy - hy) / length, (cx - hx) / length
    if (door.swing_mid[0] - mx) * nx + (door.swing_mid[1] - my) * ny < 0:
        nx, ny = -nx, -ny
    sides = []
    for sign in (1, -1):
        found, k = None, step_mm
        while found is None and k <= max_mm:
            p = _Point(mx + sign * nx * k / mm_per_pt, my + sign * ny * k / mm_per_pt)
            found = next((rm for rm in rooms if rm.polygon.contains(p)), None)
            k += step_mm
        sides.append(found)
    return sides[0], sides[1]


def _long_side(poly) -> float:
    """The length of a long thin piece (its smallest enclosing rectangle's long side)."""
    xy = list(poly.minimum_rotated_rectangle.exterior.coords)
    return max(((xy[i][0] - xy[i + 1][0]) ** 2 + (xy[i][1] - xy[i + 1][1]) ** 2) ** 0.5 for i in range(len(xy) - 1))


def overlay_rgb(name: str):
    return OVERLAY_RGB.get(name) or tuple(part_rgba(name)[:3])


def nice_scale_bar(mm_per_px: float, max_px: float):
    """The longest round length (m) that fits in ``max_px`` pixels, and its length in pixels."""
    best = (float(NICE_METRES[0]), round(NICE_METRES[0] * 1000 / mm_per_px))
    for m in NICE_METRES:
        px = m * 1000 / mm_per_px
        if px <= max_px:
            best = (float(m), round(px))
    return best


def overlay_legend(names):
    """(label, rgb) rows for the overlay: the walls found, then each part drawn, in legend order."""
    rows = [("Walls found", WALL_OVERLAY_RGB)]
    rows += [(PART_LABELS[k], overlay_rgb(k)) for k in PART_COLORS if k in names]
    return rows


def _draw_key(img, names, mm_per_px):
    """A legend (top left) and a scale bar (bottom left) on the overlay."""
    draw = ImageDraw.Draw(img)
    W, H = img.size
    fs = max(14, round(min(W, H) / 70))
    font = ImageFont.load_default(size=fs)
    rows = overlay_legend(names)
    pad, sw = fs // 2, fs
    width = pad * 3 + sw + max(draw.textlength(label, font=font) for label, _ in rows)
    height = pad * 2 + len(rows) * (fs + pad // 2)
    draw.rectangle([pad, pad, pad + width, pad + height], fill=(255, 255, 255), outline=(90, 96, 105), width=2)
    for i, (label, rgb) in enumerate(rows):
        y = pad * 2 + i * (fs + pad // 2)
        draw.rectangle([pad * 2, y, pad * 2 + sw, y + sw], fill=rgb, outline=(60, 60, 60))
        draw.text((pad * 3 + sw, y - fs // 8), label, fill=(30, 34, 40), font=font)
    if mm_per_px:
        metres, px = nice_scale_bar(mm_per_px, W * 0.25)
        x0, y1 = pad * 2, H - pad * 2
        y0 = y1 - fs // 2
        draw.rectangle([x0 - pad, y0 - fs - pad, x0 + px + pad, y1 + pad], fill=(255, 255, 255), outline=(90, 96, 105), width=2)
        half = px / 2
        draw.rectangle([x0, y0, x0 + half, y1], fill=(30, 34, 40))
        draw.rectangle([x0 + half, y0, x0 + px, y1], fill=(255, 255, 255), outline=(30, 34, 40), width=2)
        label = f"{metres:g} m"
        draw.text((x0, y0 - fs - pad // 4), label, fill=(30, 34, 40), font=font)
    return img


def overlay(page, model, region, path, max_px=2400, extras=(), mm_per_pt=None):
    """The view with the walls found drawn in red; ``extras``: (polygons in points, part name)."""
    t = tile(page, region, max_px=max_px)
    img = t.image.convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    rot = page.pdf_page.rotation_matrix
    W, H = img.size
    rx0, ry0, rx1, ry1 = region

    def px(x, y):
        v = fitz.Point(x, y) * rot
        fx, fy = v.x / page.width, v.y / page.height
        return ((fx - rx0) / (rx1 - rx0) * W, (fy - ry0) / (ry1 - ry0) * H)

    for poly in model.polygons:
        draw.polygon([px(x, y) for x, y in poly.exterior.coords], fill=(255, 0, 0, 90), outline=(255, 0, 0, 255))
        for hole in poly.interiors:
            draw.polygon([px(x, y) for x, y in hole.coords], fill=(255, 255, 255, 0), outline=(0, 0, 255, 255))
    for polys, name in extras:
        r, g, b = overlay_rgb(name)
        edge = (0, 90, 200, 255) if name in ("lintels", "glass") else (max(r - 60, 0), max(g - 60, 0), max(b - 60, 0), 255)
        for poly in polys:
            draw.polygon([px(x, y) for x, y in poly.exterior.coords], fill=(r, g, b, 110), outline=edge)
    out = Image.alpha_composite(img, layer).convert("RGB")
    mm_per_px = (rx1 - rx0) * page.width / W * mm_per_pt if mm_per_pt else None
    _draw_key(out, {name for polys, name in extras if polys}, mm_per_px).save(path)
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--cells", default="", help="grid cells of the plan view, e.g. D6:F9")
    ap.add_argument("--box", type=float, nargs=4, default=None, help="view fractions x0 y0 x1 y1")
    ap.add_argument("--auto-view", action="store_true",
                    help="locate one plan view (wall bbox / scale cluster; vision if needed)")
    ap.add_argument("--vision-view", action="store_true",
                    help="with --auto-view, always ask vision for the view cells")
    ap.add_argument("--height", type=float, default=3.0, help="wall height in metres")
    ap.add_argument("--printed-scale", default="",
                    help="the view's own printed scale, e.g. 1:100: used unless its printed dimensions confirm a value")
    ap.add_argument("--scale", default="", help="override, e.g. 1:50")
    ap.add_argument("--mm-per-pt", type=float, default=None, help="override, mm per PDF point")
    ap.add_argument("--wall-layers", default=WALL_LAYERS)
    ap.add_argument("--exclude-layers", default=NOT_WALL_LAYERS)
    ap.add_argument("--no-pairs", action="store_true",
                    help="build from fills only (skip line pairs)")
    ap.add_argument("--pairs", action="store_true",
                    help="force line pairs on (override pair gate)")
    ap.add_argument("--walls-only", action="store_true", help="no doors, glass or fixture blocks")
    ap.add_argument("--door-height", type=float, default=2.134, help="door head in metres (7'-0\")")
    ap.add_argument("--sill", type=float, default=0.9, help="glass from this height (m)")
    ap.add_argument("--window-head", type=float, default=2.1, help="glass up to this height (m)")
    ap.add_argument("--view-info", default="", help="JSON merged into report.json's view (build_sheet)")
    ap.add_argument("--wall-height-source", default="", help="where --height came from (build_sheet)")
    ap.add_argument("--door-height-source", default="", help="where --door-height came from (build_sheet)")
    ap.add_argument("--storey-elevation", type=float, default=None,
                    help="the storey's height above the job's datum in metres, from its level marks (build_sheet, learning/46)")
    ap.add_argument("--storey-elevation-source", default="", help="where --storey-elevation came from")
    ap.add_argument("--scale-evidence", default="",
                    help="JSON list of sheet_scale estimates from the rest of the sheet (build_sheet)")
    ap.add_argument("--view-scale", default="",
                    help="JSON: this view's scale corrected by the building's grid on another floor (floor_scale)")
    ap.add_argument("--job-scale", default="",
                    help="JSON: the factor the job's section sheets of this page size agree on (levels.job_scale)")
    ap.add_argument("--check", action="store_true",
                    help="run check_walls after build (vision only if metrics look bad)")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    view_pick = None
    if args.cells:
        region = parse_cells(args.cells)
    elif args.box:
        region = list(args.box)
    else:
        region = None  # resolve after open_page

    stem = os.path.splitext(os.path.basename(args.pdf))[0]
    out = args.out or os.path.join(config.RUNS_DIR, time.strftime("%Y%m%d-%H%M%S") + f"_3d_{stem}")
    os.makedirs(out, exist_ok=True)
    view_info = json.loads(args.view_info) if args.view_info else {}

    def view_summary():
        base = view_pick.summary() if view_pick else {"source": "cli", "region": region}
        return {**base, **view_info}

    with open_page(args.pdf, args.page) as page:
        if page.kind != "pdf" or not page.pdf_page.get_drawings():
            print("Needs a vector PDF page (scans are out of scope for the 3D path).")
            return 2

        if region is None:
            if args.auto_view or args.vision_view:
                client = None
                if args.vision_view:
                    from agent.client import VisionClient
                    client = VisionClient(config.load_settings(), run_id=os.path.basename(out))
                view_pick = find_plan_view(page, client, prefer_vision=bool(args.vision_view))
                # heuristic returned whole page: one vision call to locate the plan
                if view_pick.source == "whole_page" and not args.vision_view:
                    from agent.client import VisionClient
                    client = VisionClient(config.load_settings(), run_id=os.path.basename(out))
                    view_pick = find_plan_view(page, client, prefer_vision=False)
                region = view_pick.region
                print("view:", json.dumps(view_pick.summary()))
            else:
                region = [0.0, 0.0, 1.0, 1.0]
                print("view: whole page (pass --auto-view or --cells)")

        clip = fitz.Rect(*page.frac_to_view(region)) * page.pdf_page.derotation_matrix
        clip.normalize()
        # fire separations and exit routes first: a travel distance printed along a route ("78'-0\"") is
        # its length, not a dimension (Level 3 of HPHA-06806 was measured with two of them)
        fire_plan = None if args.walls_only else find_fire(page, clip)
        pressure_plan = None if args.walls_only else find_pressures(page, clip)
        calib = cal.calibrate(page.pdf_page, clip, skip_points=[xy for _, xy in fire_plan.distances] if fire_plan else ())
        mm_per_pt, scale_source, scale_check = None, "", None
        # feet and inches on the sheet: its doors are imperial leaves (the scale and the grade check them)
        imperial_sheet = any(c in str(view_info.get("scale_text") or args.printed_scale) for c in "'\"") or \
            any("'" in t for t, _ in (fire_plan.distances if fire_plan else []))
        printed = int(args.printed_scale.split(":")[-1]) if args.printed_scale else None
        if args.mm_per_pt:
            mm_per_pt, scale_source = args.mm_per_pt, "--mm-per-pt"
        elif args.scale:
            mm_per_pt, scale_source = cal.mm_per_pt_for_ratio(int(args.scale.split(":")[-1])), f"--scale {args.scale}"
        elif printed:
            printed_mm = cal.mm_per_pt_for_ratio(printed)
            # what the sheet prints about its own sizes (learning/48): its sections' level marks, this view's
            # travel distances against the lines drawn from their dots; else the job's sections of this page size
            from model3d import sheet_scale
            estimates = [sheet_scale.Estimate(**e) for e in json.loads(args.scale_evidence or "[]")]
            if fire_plan is not None:
                estimates += [sheet_scale.Estimate(mm / (pt * printed_mm), "travel distance", text)
                              for text, mm, pt in fire_plan.route_checks]
            sizes = sheet_scale.decide(estimates)
            job = json.loads(args.job_scale) if args.job_scale else None
            view = json.loads(args.view_scale) if args.view_scale else None
            target, how, job_rejected, borrowed_kind = None, "", None, "job sections"
            if sizes and sizes["corrects"]:
                f = sizes["factor"]
                target = printed_mm * f
                how = (f"the sheet's printed sizes ({sizes['agree']} of {sizes['of']} agree: "
                       f"{sheet_scale.kinds_text(sizes['kinds'])}; x{f:.3f} of the printed 1:{printed})")
            elif not sizes and view:   # the building's grid on another floor (model3d/floor_scale.py, learning/49)
                f = view["factor"]
                target = printed_mm * f
                borrowed_kind = "building grid"
                how = (f"its grid lines on {view['reference']}'s ({view['from']}; x{f:.3f} of the printed 1:{printed})")
            elif not sizes and job and abs(job["factor"] - 1.0) > sheet_scale.MIN_DEV:
                f = job["factor"]
                # a sheet of the job's page size may still be true to its label (HPHA-06874's HVAC plans): its own
                # doors decide, when they are standard leaf widths at the printed scale and not at the job's
                veto = sheet_scale.doors_veto(find_doors(page, clip, printed_mm), printed_mm, f) if imperial_sheet else None
                if veto:
                    job_rejected = veto
                elif job.get("kind") == "reissued views":   # its page size's views reissued full size (model3d/twins.py)
                    target = printed_mm * f
                    borrowed_kind = "job reissues"
                    how = (f"the same views reissued full size ({job['twins']} views on sheets of its size agree; "
                           f"x{f:.3f} of the printed 1:{printed})")
                else:
                    target = printed_mm * f
                    how = (f"level marks on {len(job['sheets'])} sheets of its size ({job['gaps']} storey gaps; "
                           f"x{f:.3f} of the printed 1:{printed})")
            scale_check = {"printed": f"1:{printed}", "estimates": [e.summary() for e in estimates],
                           "decision": sizes, "job": job, "applied": None,
                           **({"job_rejected": job_rejected} if job_rejected else {})}
            if calib.ok and abs(calib.mm_per_pt - printed_mm) / printed_mm <= 0.03:
                mm_per_pt = calib.mm_per_pt
                scale_source = f"calibrated ({len(calib.inliers)} dimensions), matches printed 1:{printed}"
            elif calib.ok and target and abs(calib.mm_per_pt - target) / target <= 0.03:
                mm_per_pt = calib.mm_per_pt
                scale_source = f"calibrated ({len(calib.inliers)} dimensions), matches {how}"
                scale_check["applied"] = "calibrated"
            elif target and not calib.ok:
                mm_per_pt = target
                ratio = round(printed * target / printed_mm)
                scale_source = f"measured 1:{ratio} from {how}" if sizes else f"{borrowed_kind} 1:{ratio} from {how}"
                scale_check["applied"] = "measured" if sizes else borrowed_kind
                scale_check["factor"] = round(target / printed_mm, 4)
            elif sizes and not sizes["corrects"] and not calib.ok:
                mm_per_pt = printed_mm
                scale_source = (f"printed 1:{printed}, confirmed by the sheet's printed sizes ({sizes['agree']} of "
                                f"{sizes['of']} agree: {sheet_scale.kinds_text(sizes['kinds'])}; x{sizes['factor']:.3f})")
                scale_check["applied"] = "confirmed"
                scale_check["factor"] = sizes["factor"]
            else:
                mm_per_pt = printed_mm
                why = (f"dimensions in the view disagree ({calib.summary().get('implied_scale')})" if calib.ok
                       else f"its dimensions do not confirm a scale: {calib.reason}" if calib.estimates
                       else "no dimensions to measure in the view")
                if job_rejected:
                    why += (f"; the job's sections say x{job['factor']:.3f}, but this view's doors are standard widths "
                            f"at the printed scale: {100 * job_rejected['standard_at_printed']:.0f}% of "
                            f"{job_rejected['doors']}, {100 * job_rejected['standard_at_job']:.0f}% at the job's")
                scale_source = f"printed 1:{printed} ({why})"
        elif calib.ok:
            mm_per_pt, scale_source = calib.mm_per_pt, "calibrated"
        else:
            sheet = cal.calibrate(page.pdf_page, None, require_perpendicular=False)
            if sheet.mm_per_pt and len(sheet.inliers) >= 2:
                for r in calib.title_ratios:
                    if abs(cal.mm_per_pt_for_ratio(r) - sheet.mm_per_pt) / sheet.mm_per_pt <= 0.03:
                        mm_per_pt = sheet.mm_per_pt
                        scale_source = (f"sheet dimensions ({len(sheet.inliers)} agree, "
                                        f"1:{sheet.implied_ratio:.1f}) match the view's printed 1:{r}")
                        calib.reason += f"; {scale_source}"
                        break
        print("calibration:", json.dumps({k: v for k, v in calib.summary().items() if k != "dimensions"}))
        if scale_source:
            print("scale:", scale_source)
        if mm_per_pt is None:
            print("Scale not confirmed; pass --scale 1:N or --mm-per-pt after checking the sheet.")
            with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
                json.dump({"pdf": args.pdf, "region": region, "calibration": calib.summary(),
                           "view": view_summary() if (view_pick or view_info) else None}, fh, indent=2)
            return 3

        pre = measure_page(page, region, mm_per_pt)
        pair_decision = decide_pairs(pre, force_pairs=True if args.pairs else None,
                                     force_no_pairs=args.no_pairs)
        print("pairs:", json.dumps(pair_decision.summary()))

        # counters and millwork first: a wall piece lying on one is the counter's edge, not a wall
        blocks = [] if args.walls_only else find_fixtures(page, clip, mm_per_pt)
        # what a note says was removed ("MILLWORK WAS DISPOSED") is drawn but not built; its outline
        # still keeps the counter's edge from becoming a wall
        removed = removed_by_notes(blocks, find_removal_notes(page, clip), mm_per_pt) if blocks else []
        gone = {id(b) for b, _ in removed}
        model = build_walls(page, region, mm_per_pt=mm_per_pt, layers=args.wall_layers,
                            exclude=args.exclude_layers, use_pairs=pair_decision.use_pairs,
                            casework=[b.polygon for b in blocks if b.category == "casework"])
        stats = model.stats()
        unlayered = "unlayered_fill" in model.source_counts
        print("walls:", json.dumps(stats))
        if not stats.get("polygons"):
            # nothing to extrude: trimesh refuses an empty scene ("Can't export empty scenes!",
            # CNT-09131 / 09132, 2026-11-20). Say so in the report and stop.
            print("No wall polygons in this view (wall layers / fills / line pairs); no model built.")
            with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
                json.dump({"pdf": os.path.abspath(args.pdf), "page": args.page, "region": region,
                           "status": "no_walls", "scale_source": scale_source,
                           "calibration": calib.summary(), "walls": stats,
                           "pair_gate": pair_decision.summary(), "view": view_summary()},
                          fh, indent=2)
            return 4

        # doors, glass and fixture blocks from their own layers
        extras, overlay_extras, detail, cuts, doors, rooms, rooms_mm = [], [], {}, [], [], [], []
        leaves, in_sep, sep_zone = [], [], None
        fire = None
        if not args.walls_only:
            t_pt = statistics.median(model.thickness_pt) if model.thickness_pt else DEFAULT_WALL_MM / mm_per_pt
            # a PDF without layers: a swing on no layer counts as a wall layer's does, only with its leaf drawn
            doors = find_doors(page, clip, mm_per_pt, walls=model.footprint,
                               **({"layers": UNLAYERED_DOORS, "wall_layers": r"^$"} if unlayered else {}))
            panes = find_windows(page, clip, mm_per_pt)
            # a curtain wall's panels (Revit "Curtain Panels", between the mullions) are glass from floor
            # to ceiling; they cut nothing (the mullions stay whole) but close the rooms along the facade
            # (a panel is drawn as a thin outline, ~35 mm: 60 mm panes merge its two sides into one)
            curtain = find_windows(page, clip, mm_per_pt, layers=CURTAIN_PANEL_LAYERS, pane_mm=60.0)
            if curtain:  # glazing drawn on a curtain panel is that panel: no second glass, no hole in a mullion
                on_curtain = unary_union([c.buffer(100.0 / mm_per_pt) for c in curtain])
                panes = [p for p in panes if not p.intersects(on_curtain)]
            # windows on window layers (EX-WINDOW, A-WINDOW, Windows): one pane each, in the wall's gap (no cut);
            # where glazing or a curtain panel is already drawn, that one stands: a window layer also draws the
            # frame of a curtain panel's opening, a wall's thickness off it (HPHA-06806 Levels 3-4: all 272 panes
            # within 146 mm). Half a pane within two walls' thickness is that opening; a window that only meets
            # one end-to-end is not
            wpanes = window_panes(page, clip, mm_per_pt, t_pt)
            if wpanes and (panes or curtain):
                taken = unary_union([p.buffer(max(2.0 * t_pt, 300.0 / mm_per_pt)) for p in panes + curtain])
                wpanes = [w for w in wpanes if w.intersection(taken).area < 0.5 * w.area]
            vm = model.view_matrix
            # a door whose opening lies on a fire separation line is a fire door: it needs a rating and a
            # closer, and an inspection; it gets its own part (and its row in doors.csv says so)
            sep_zone = (unary_union([ln.buffer(250.0 / mm_per_pt) for ln in fire_plan.separation_lines])
                        if fire_plan is not None and fire_plan.separation_lines else None)
            in_sep = [sep_zone is not None and LineString([d.hinge, d.closed_tip]).intersects(sep_zone) for d in doors]
            leaves = [d.leaf(DOOR_LEAF_MM / mm_per_pt) for d in doors]
            plain = [lf for lf, f in zip(leaves, in_sep) if not f]
            fire_leaves = [lf for lf, f in zip(leaves, in_sep) if f]
            lintels = [d.lintel(t_pt) for d in doors]
            extras.append(Prism("doors", pt_polys_to_mm(plain, vm, mm_per_pt), 0.0, args.door_height))
            if fire_leaves:
                extras.append(Prism("fire_doors", pt_polys_to_mm(fire_leaves, vm, mm_per_pt), 0.0, args.door_height))
            if args.door_height < args.height:
                extras.append(Prism("lintels", pt_polys_to_mm(lintels, vm, mm_per_pt), args.door_height, args.height))
            extras.append(Prism("glass", pt_polys_to_mm(panes, vm, mm_per_pt), args.sill, args.window_head))
            if curtain:
                extras.append(Prism("glass", pt_polys_to_mm(curtain, vm, mm_per_pt), 0.0, args.height))
            if wpanes:
                extras.append(Prism("glass", pt_polys_to_mm(wpanes, vm, mm_per_pt), args.sill, args.window_head))
            # a window drawn inside a wall gets its opening cut out of that wall, sill to head
            openings = [c for c in (opening_cutter(p, t_pt, walls=model.footprint) for p in panes)
                        if c.intersection(model.footprint).area > 0.05 * c.area]
            if openings:
                cuts.append(Prism("openings", pt_polys_to_mm(openings, vm, mm_per_pt), args.sill, args.window_head))
            by_cat = collections.OrderedDict()
            for b in blocks:
                if id(b) not in gone:
                    by_cat.setdefault(b.category, []).append(b)
            for cat, bs in by_cat.items():
                extras.append(Prism(cat, pt_polys_to_mm([b.polygon for b in bs], vm, mm_per_pt), 0.0, bs[0].height_m))
            overlay_extras = [(lintels, "lintels"), (plain, "doors"), (fire_leaves, "fire_doors"), (panes + curtain + wpanes, "glass")] + \
                             [([b.polygon for b in bs], cat) for cat, bs in by_cat.items()]
            detail = {
                "doors": {"count": len(doors), "widths_mm": sorted(round(d.radius_pt * mm_per_pt) for d in doors),
                          "head_m": args.door_height, "leaf_found": sum(d.leaf_source == "leaf" for d in doors)},
                # a curtain wall is one run across its mullions (each panel counted once gave 106 runs)
                "windows": {"count": glass_runs(panes, mm_per_pt) + glass_runs(curtain, mm_per_pt, join_mm=600.0)
                                     + glass_runs(wpanes, mm_per_pt),
                            "glass_pieces": len(panes), "window_panes": len(wpanes),
                            "curtain_panels": len(curtain),
                            "curtain_wall_m": round(sum(_long_side(p) for p in curtain) * mm_per_pt / 1000, 2),
                            "openings_cut": len(openings),
                            "sill_m": args.sill, "head_m": args.window_head},
                "fixtures": {cat: len(bs) for cat, bs in by_cat.items()},
            }
            if removed:
                detail["removed_by_note"] = [{"category": b.category, "note": text} for b, text in removed]
            # fire separations and exit routes, in the styles the sheet's legend gives them
            fire = fire_plan
            if fire is not None:
                rated = rated_walls(model.footprint, fire.separation_lines, mm_per_pt)
                route = route_strips(fire.egress_lines, mm_per_pt)
                if rated:  # 10 mm proud of the wall faces and tops, so the red shows over the wall
                    skin = [p.buffer(10.0 / mm_per_pt, join_style=2) for p in rated]
                    extras.append(Prism("fire_separation", pt_polys_to_mm(skin, vm, mm_per_pt), 0.0, args.height + 0.01))
                if route:
                    extras.append(Prism("egress", pt_polys_to_mm(route, vm, mm_per_pt), 0.010, 0.016))
                overlay_extras += [(rated, "fire_separation"), (route, "egress")]
                m_per_pt = mm_per_pt / 1000
                detail["fire"] = {
                    "separation": fire.separation.label if fire.separation else None,
                    "egress": fire.egress.label if fire.egress else None,
                    "separation_m": round(sum(ln.length for ln in fire.separation_lines) * m_per_pt, 2),
                    "rated_wall_m2": round(sum(p.area for p in rated) * m_per_pt * m_per_pt, 3),
                    "exit_route_m": round(sum(ln.length for ln in fire.egress_lines) * m_per_pt, 2),
                    "tags": [t for t, _ in fire.tags], "exits": [t for t, _ in fire.exits],
                    "travel_distances": [t for t, _ in fire.distances],
                    # each printed length beside the line drawn from its start dot, at the scale used
                    "route_checks": [{"printed": t, "printed_m": round(mm / 1000, 3), "drawn_m": round(pt * m_per_pt, 2)}
                                     for t, mm, pt in fire.route_checks],
                    "doors_in_separation": sum(in_sep)}
            # rooms: the spaces the walls, closed doors and glass enclose, with their tags and areas
            # a pressurized room's outline (the legend's line) runs along its walls, also where its partitions
            # are off the wall layers: it closes the room (HPHA-06806 Level 4: a corridor took rooms in)
            room_walls = model.footprint
            if pressure_plan is not None and pressure_plan.outline_lines:
                room_walls = unary_union([model.footprint] + [ln.buffer(25.0 / mm_per_pt) for ln in pressure_plan.outline_lines])
            rooms = find_rooms(page, clip, mm_per_pt, room_walls, doors=doors, panes=panes + curtain + wpanes)
            # room pressures, on a sheet whose legend names pressurized rooms: the value printed in the room
            for i, p in room_pressures(rooms, pressure_plan, mm_per_pt).items():
                rooms[i].pressure = p
            if pressure_plan is not None:
                outline = route_strips(pressure_plan.outline_lines, mm_per_pt, width_mm=150.0)
                if outline:
                    extras.append(Prism("pressurized", pt_polys_to_mm(outline, vm, mm_per_pt), 0.017, 0.021))
                overlay_extras.append((outline, "pressurized"))
                detail["pressure"] = {
                    "label": pressure_plan.row.label, "unit": "as printed (the sheet gives none)",
                    "outline_m": round(sum(ln.length for ln in pressure_plan.outline_lines) * mm_per_pt / 1000, 2),
                    "rooms": [{"room": r.label if (r.name or r.number) else "", "area_m2": round(r.area_m2, 2),
                               "pressure": r.pressure} for r in rooms if r.pressure]}
            # the door schedule: each door's width, the room it swings into and the one on its other side
            # ("not enclosed": an open area, a corridor that reaches the view's edge), whether it is a fire door
            def room_name(rm):
                if rm is None:
                    return "not enclosed"
                return rm.label if (rm.name or rm.number) else f"room {rm.area_m2:.1f} m2"
            door_rows = []
            for k, (d, f) in enumerate(zip(doors, in_sep), 1):
                into, other = door_sides(d, rooms, mm_per_pt)
                door_rows.append({"door": f"D{k}", "width_mm": round(d.radius_pt * mm_per_pt),
                                  "swings_into": room_name(into), "other_side": room_name(other),
                                  "fire_separation": ("yes" if f else "no") if sep_zone is not None else "",
                                  "how_found": d.leaf_source})
            rooms_mm = pt_polys_to_mm([r.polygon for r in rooms], vm, mm_per_pt)
            detail["rooms"] = {"count": len(rooms), "named": sum(1 for r in rooms if r.name or r.number),
                               "total_m2": round(sum(r.area_m2 for r in rooms), 2),
                               "list": [r.summary() for r in rooms]}
            print("detail:", json.dumps(detail))

        overlay(page, model, region, os.path.join(out, "walls_overlay.png"), extras=overlay_extras, mm_per_pt=mm_per_pt)
        # the drawing of the view on the floor, in the walls' frame: view points -> mm, y up (as to_mm)
        vx0, vy0, vx1, vy1 = page.frac_to_view(region)
        plan_img = tile(page, region, max_px=2000).image
        plan = (plan_img, (vx0 * mm_per_pt, -vy1 * mm_per_pt, vx1 * mm_per_pt, -vy0 * mm_per_pt))
        scene = extrude(model.to_mm(), height_m=args.height, extras=extras, cuts=cuts, plan=plan,
                        rooms=[(pm, room_rgba(i)) for i, pm in enumerate(rooms_mm)])
        ox, oy = scene.metadata.get("origin_m", (0.0, 0.0))
        # where labels would overlap on screen the viewer shows the higher prio: fire tags and exits,
        # then named rooms, then the rest by area; a room with no tag shows only its area, small
        labels, room_labels = [], []
        for r, pm in zip(rooms, rooms_mm):
            c = pm.representative_point()  # inside the room, even an L-shaped one
            named, area = bool(r.name or r.number), f"{r.area_m2:.1f} m\u00b2"
            pos = [c.x / 1000 - ox, 0.05, -(c.y / 1000 - oy)]
            if r.pressure:  # a pressurized room always says so (an isolation room matters to whoever runs the HVAC)
                labels.append({"title": r.label if named else f"pressure {r.pressure}",
                               "sub": f"{area} \u00b7 pressure {r.pressure}" if named else area,
                               "prio": r.area_m2 + 2e4, "pos": pos})
            else:
                labels.append({"title": r.label if named else area, "sub": area if named else "", "minor": not named,
                               "prio": r.area_m2 + (1e4 if named else 0), "pos": pos})
            room_labels.append((r, labels[-1]))
        if fire is not None:
            # rating tags at the top of the walls they name; exits and travel distances on the floor.
            # Where they would overlap, exits win, then distances, then the (repeated) rating tags
            for items, part, height, sub, prio in [(fire.tags, "fire_separation", args.height, "", 1e6),
                                                   (fire.exits, "egress", 0.05, "", 3e6),
                                                   (fire.distances, "egress", 0.05, "travel distance", 2e6)]:
                for text, (x, y) in items:
                    if part == "egress" and not sub:
                        # a stair's tag is both its room's name and an exit (HPHA-06806 Level 3 said "STAIR E"
                        # twice): the room's label stays, with its area, and takes the exit's priority
                        named = next((lab for r, lab in room_labels if r.polygon.contains(Point(x, y))
                                      and text.upper() in (r.name or "").upper().split(" / ")), None)
                        if named is not None:
                            named["prio"] = max(named["prio"], prio)
                            continue
                    c = pt_polys_to_mm([Point(x, y)], model.view_matrix, mm_per_pt)[0]
                    drawn = next((pt for t, _, pt in fire.route_checks if t == text), None) if sub else None
                    labels.append({"title": text, "part": part, "prio": prio,
                                   "sub": f"{sub}, drawn {drawn * mm_per_pt / 1000:.1f} m" if drawn else sub,
                                   "pos": [c.x / 1000 - ox, height, -(c.y / 1000 - oy)]})
        if rooms:
            with open(os.path.join(out, "rooms.csv"), "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["number", "name", "area_m2", "perimeter_m", "pressure"])
                w.writeheader()
                for r in rooms:
                    w.writerow(r.summary())
        if doors:
            with open(os.path.join(out, "doors.csv"), "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["door", "width_mm", "swings_into", "other_side", "fire_separation", "how_found"])
                w.writeheader()
                w.writerows(door_rows)
        closed, ratio = wall_checks(scene, stats.get("area_m2"))
        from model3d.sheet_scale import sheet_text_pt
        sheet_text = sheet_text_pt(page.pdf_page)   # a reduced print shows in its text (learning/49)
        quality = grade_model(scale_source=scale_source, metrics_ok=metrics_look_ok(pre), walls_closed=closed,
                              footprint_ratio=ratio, door_sources=[d.leaf_source for d in doors],
                              fills=int(pre.get("fill_polygons") or 0),
                              door_widths_mm=[d.radius_pt * mm_per_pt for d in doors], unlayered=unlayered,
                              imperial=imperial_sheet, scale_factor=(scale_check or {}).get("factor"),
                              sheet_text_pt=(sheet_text or {}).get("pt"))
        glb = write_glb(scene, os.path.join(out, "model.glb"))
        # the same model as IFC4, for a facility system (learning/45): never fails the build
        from model3d.ifc_export import storey_from_title
        vtitle = (view_summary() or {}).get("title") or ""
        storey_name = storey_from_title(vtitle)
        ifc_source = {"sheet": stem, "view": vtitle, "scale": args.printed_scale or scale_source,
                      "scale_source": scale_source, "grade": quality["grade"],
                      "wall_height": f"{args.height:.3f} m: " + (args.wall_height_source or "default (--height)"),
                      "elevation": args.storey_elevation_source if args.storey_elevation is not None else ""}
        door_items = []
        try:
            from model3d.ifc_export import write_ifc
            door_items = [{"leaf": lm, "width_mm": round(d.radius_pt * mm_per_pt),
                           "fire_separation": (f if sep_zone is not None else None), "how_found": d.leaf_source}
                          for d, lm, f in zip(doors, pt_polys_to_mm(leaves, model.view_matrix, mm_per_pt), in_sep)]
            ifc = write_ifc(os.path.join(out, "model.ifc"), walls_mm=model.to_mm(), wall_height_m=args.height,
                            rooms=[(pm, r.number, r.name, r.area_m2) for r, pm in zip(rooms, rooms_mm)],
                            doors=door_items, door_height_m=args.door_height, origin_m=(ox, oy), project=stem,
                            storey=storey_name, elevation_m=args.storey_elevation, source=ifc_source)
            ifc_info = {"file": "model.ifc", **ifc}
        except Exception as exc:  # noqa: BLE001 - IfcOpenShell missing or a shape it refuses: the glb stands
            ifc_info = {"file": None, "error": f"{type(exc).__name__}: {exc}"}
        if ifc_info.get("file"):  # checked against what it promises (model3d/baseline_model.ids, learning/45)
            try:
                from model3d.ifc_check import check_ifc, short
                ifc_info["ids"] = short(check_ifc(os.path.join(out, "model.ifc")))
            except Exception as exc:  # noqa: BLE001 - ifctester missing: the file stands unchecked
                ifc_info["ids"] = {"error": f"{type(exc).__name__}: {exc}"}
        print("ifc:", json.dumps(ifc_info))
        # what model3d/stack.py needs to put this floor in a building (learning/46): the page-to-model frame here,
        # the floor's own parts in model3d/model_parts.json; never fails the build
        frame = {"view_matrix": [float(v) for v in model.view_matrix], "mm_per_pt": float(mm_per_pt),
                 "origin_m": [float(ox), float(oy)]}
        try:
            from shapely import wkt as _wkt
            parts = {"storey": storey_name, "elevation_m": args.storey_elevation, "wall_height_m": args.height,
                     "door_height_m": args.door_height, "origin_m": [float(ox), float(oy)], "source": ifc_source,
                     "walls": [_wkt.dumps(p, rounding_precision=1) for p in model.to_mm() if p.area > 0],
                     "rooms": [[_wkt.dumps(pm, rounding_precision=1), r.number, r.name, r.area_m2]
                               for r, pm in zip(rooms, rooms_mm)],
                     "doors": [dict(d, leaf=_wkt.dumps(d["leaf"], rounding_precision=1)) for d in door_items]}
            with open(os.path.join(out, "model_parts.json"), "w", encoding="utf-8") as fh:
                json.dump(parts, fh)
        except Exception as exc:  # noqa: BLE001 - the floor stands; it just cannot be stacked
            print("model_parts:", f"{type(exc).__name__}: {exc}")
        report = {"pdf": os.path.abspath(args.pdf), "page": args.page, "region": region,
                  "view": view_summary(),
                  "scale_source": scale_source, "mm_per_pt": round(mm_per_pt, 4),
                  **({"scale_check": scale_check} if scale_check else {}),
                  **({"sheet_text": sheet_text} if sheet_text else {}),
                  "calibration": calib.summary(), "walls": stats, "height_m": args.height,
                  "pair_gate": pair_decision.summary(),
                  "pre_measure": {k: pre[k] for k in ("fill_polygons", "pair_rectangles",
                                                      "gap_peak_share", "gap_share_150_600",
                                                      "gap_peak_mm") if k in pre},
                  "sources": "fills" if not pair_decision.use_pairs else "fills+pairs", **detail,
                  "heights": {"wall_m": args.height,
                              "wall_source": args.wall_height_source or f"default {args.height} m (--height)",
                              "door_m": args.door_height,
                              "door_source": args.door_height_source or f"default {args.door_height} m (--door-height)"},
                  "quality": quality, "ifc": ifc_info, "frame": frame,
                  "storey": {"name": storey_name, "elevation_m": args.storey_elevation,
                             "elevation_source": args.storey_elevation_source if args.storey_elevation is not None else ""}}
        if calib.mm_per_pt and scale_source != "calibrated":
            report["calibration_vs_used_pct"] = round(100 * (calib.mm_per_pt - mm_per_pt) / mm_per_pt, 2)
        # the walls' footprint, named so it does not read as a floor area beside the rooms'
        info = {"sheet": stem, **({"view": report["view"]["title"]} if (report["view"] or {}).get("title") else {}),
                "quality": quality["grade"], "scale": scale_source,
                "wall_height": report["heights"]["wall_source"],
                **{("wall_area_m2" if k == "area_m2" else k): v for k, v in stats.items()}}
        legend = {"walls": None}  # stats' "polygons" counts merged wall pieces, not walls: no count
        if detail:
            info.update({"doors": detail["doors"]["count"], "windows": detail["windows"]["count"],
                         "fixture_blocks": sum(detail["fixtures"].values())})
            if detail.get("removed_by_note"):
                info["removed_by_note"] = len(detail["removed_by_note"])
            n_fire = (detail.get("fire") or {}).get("doors_in_separation", 0)
            legend.update({"lintels": detail["doors"]["count"], "doors": detail["doors"]["count"] - n_fire,
                           "glass": detail["windows"]["count"], **detail["fixtures"]})
            if n_fire:
                legend["fire_doors"] = n_fire
            if rooms:
                info["rooms"] = len(rooms)
                legend["rooms"] = len(rooms)
            if detail.get("pressure"):
                info["pressurized_rooms"] = len(detail["pressure"]["rooms"])
                if detail["pressure"]["outline_m"]:
                    legend["pressurized"] = len(detail["pressure"]["rooms"])
        part_labels = {}
        if detail.get("fire"):
            f = detail["fire"]
            info.update({"fire_separation_m": f["separation_m"], "exit_route_m": f["exit_route_m"]})
            if f["separation"]:
                info["fire_doors"] = f["doors_in_separation"]
            if f["rated_wall_m2"]:
                legend["fire_separation"] = None
                part_labels["fire_separation"] = f"Fire separations ({f['separation']})"
            if f["exit_route_m"]:
                legend["egress"] = None
                part_labels["egress"] = f"Exit routes ({f['egress']})"
        legend["floor"] = None
        legend["plan"] = None
        write_viewer(glb, os.path.join(out, "viewer.html"), title=f"{stem} walls", info=info, legend=legend,
                     quality=quality, labels=labels, part_labels=part_labels)
        with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
    print("->", out)

    if args.check:
        from model3d.check_walls import main as check_main
        return check_main([out])
    return 0


if __name__ == "__main__":
    sys.exit(main())
