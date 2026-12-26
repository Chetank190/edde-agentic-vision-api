"""Every floor plan on a vector sheet -> one 2D/3D pair folder each, plus a sheet summary.

    vedde-agentic\\Scripts\\python.exe model3d\\build_sheet.py PDF [PDF ...] [--out-root drawings_2d_3d]
        [--page 0] [--no-check] [--no-preview]

For each view ``model3d.views.find_views`` finds (title line, scale line, frame), only floor plans
that print a scale are built: with ``build_model --box <frame> --printed-scale 1:N``, so each view
gets its own scale (confirmed by its printed dimensions when they agree). Each one becomes

    <out-root>/<SHEET>_view<N>_1-<scale>/        (<SHEET>_p<P>_view... for page P > 1)
        2d/<SHEET>.pdf, 2d/plan_view.png
        3d/model.glb, viewer.html, walls_overlay.png, preview_3d.png, report.json, check.json

and ``<out-root>/sheets/<SHEET>.json`` lists every view on the sheet with what happened to it.
No Azure: ``check_walls`` runs with ``--no-vision``.
"""
import argparse
from typing import Optional
import contextlib
import filecmp
import io
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from model3d.build_model import main as build_main  # noqa: E402
from model3d.check_walls import main as check_main  # noqa: E402
from model3d.compare import before_after, build_compare  # noqa: E402
from model3d.heights import sheet_heights  # noqa: E402
from model3d.ifc_export import storey_from_title  # noqa: E402
from model3d import levels as levels_mod  # noqa: E402
from model3d.preview import render_preview  # noqa: E402
from model3d.views import find_views  # noqa: E402
from page_source import open_page  # noqa: E402
from tools.tiling import tile  # noqa: E402

DEFAULT_ROOT = os.path.join(config.VISION_ROOT, "drawings_2d_3d")
BUILD_STATUS = {0: "built", 2: "not a vector PDF", 3: "scale not confirmed", 4: "no walls found"}


def build_sheet(pdf: str, out_root: str, page_no: int = 0, check: bool = True, preview: bool = True,
                quiet: bool = True, levels: Optional[dict] = None) -> dict:
    """Every floor plan on one page -> its model folder. ``levels``: the job's level table
    (``model3d/levels.py``): a floor plan whose storey it prints gets its elevation, and its storey height as
    the wall height when the sheet gives no ceiling height (learning/46)."""
    stem = os.path.splitext(os.path.basename(pdf))[0]
    if page_no:
        stem += f"_p{page_no + 1}"
    summary = {"pdf": os.path.basename(pdf), "page": page_no, "views": []}
    with open_page(pdf, page_no) as page:
        if page.kind != "pdf" or not page.pdf_page.get_drawings():
            summary["status"] = "not a vector PDF (scans and flattened PDFs are out of scope)"
            views = []
        else:
            views = find_views(page)
            if not views:
                summary["status"] = "no titled views found"
            heights = sheet_heights(page, views)
            summary["heights"] = heights
            # how the sheet is drawn against its printed scales: its sections' level marks (learning/48)
            from model3d.sheet_scale import level_gap_factors
            evidence = [e.summary() for e in level_gap_factors(page, views)]
            job_scale = levels_mod.job_scale_for(levels, page.width, page.height)
            if evidence:
                summary["scale_evidence"] = evidence
    for i, v in enumerate(views, 1):
        entry = v.summary()
        if v.kind != "floor_plan":
            entry["status"] = "skipped: " + v.kind.replace("_", " ")
        elif not v.ratio:
            entry["status"] = "skipped: not to scale"
        elif not v.region:
            entry["status"] = "skipped: no frame found"
        else:
            name = f"{stem}_view{v.number or i}_1-{v.ratio}"
            folder = os.path.join(out_root, name)
            d2, d3 = os.path.join(folder, "2d"), os.path.join(folder, "3d")
            os.makedirs(d2, exist_ok=True)
            copy = os.path.join(d2, os.path.basename(pdf))
            # an identical copy stays: it may be open in a viewer, and Windows will not overwrite it
            if os.path.abspath(copy) != os.path.abspath(pdf) and not (
                    os.path.exists(copy) and filecmp.cmp(pdf, copy, shallow=False)):
                shutil.copy2(pdf, copy)
            args = [copy, "--page", str(page_no), "--box", *[repr(x) for x in v.region],
                    "--printed-scale", f"1:{v.ratio}", "--out", d3, "--view-info", json.dumps(v.summary())]
            if evidence:
                args += ["--scale-evidence", json.dumps(evidence)]
            if job_scale:
                args += ["--job-scale", json.dumps(job_scale)]
            # the scale the building's grid on another floor corrected this view to (model3d/floor_scale.py)
            view_scale = levels_mod.view_scale_for(levels, os.path.splitext(os.path.basename(pdf))[0], page_no, v.title)
            if view_scale:
                args += ["--view-scale", json.dumps(view_scale)]
            h = summary["heights"]
            storey = levels_mod.storey_info(levels, storey_from_title(v.title)) if levels else None
            entry["storey"] = storey
            # walls to the ceiling height the ceiling plan gives, else to the storey height the job's level marks
            # give (learning/46); doors to the schedule's height
            if h["ceiling_m"]:
                args += ["--height", repr(h["ceiling_m"]), "--wall-height-source", h["ceiling_source"]]
            elif storey and storey["height_m"]:
                args += ["--height", repr(storey["height_m"]), "--wall-height-source", storey["height_source"]]
            else:
                why = h["ceiling_source"] + (f"; {storey['height_source']}" if storey else "")
                args += ["--wall-height-source", f"default 3.0 m ({why})"]
            if storey:
                args += ["--storey-elevation", repr(storey["elevation_m"]),
                         "--storey-elevation-source", storey["elevation_source"]]
            if h["door_m"]:
                args += ["--door-height", repr(h["door_m"]), "--door-height-source", h["door_source"]]
            else:
                args += ["--door-height-source", f"default 2.134 m ({h['door_source']})"]
            log = io.StringIO()
            with contextlib.redirect_stdout(log) if quiet else contextlib.nullcontext():
                rc = build_main(args)
            with open(os.path.join(d3, "build.log"), "w", encoding="utf-8") as fh:
                fh.write(log.getvalue())
            entry["status"] = BUILD_STATUS.get(rc, f"failed ({rc})")
            if rc != 0:
                shutil.rmtree(folder, ignore_errors=True)
            else:
                entry["folder"] = name
                with open_page(copy, page_no) as page:
                    tile(page, v.region, max_px=2400).image.convert("RGB").save(os.path.join(d2, "plan_view.png"))
                if check:
                    with contextlib.redirect_stdout(io.StringIO()):
                        check_main([d3, "--no-vision"])
                if preview:
                    render_preview(os.path.join(d3, "model.glb"), os.path.join(d3, "preview_3d.png"))
                with open(os.path.join(d3, "report.json"), encoding="utf-8") as fh:
                    rep = json.load(fh)
                entry["result"] = {k: rep.get(k) for k in ("scale_source", "doors", "windows", "fixtures", "quality")}
                if rep.get("rooms"):
                    entry["result"]["rooms"] = {k: rep["rooms"][k] for k in ("count", "named", "total_m2")}
                entry["result"]["walls"] = rep.get("walls")
        summary["views"].append(entry)
    # a demolition plan and its new-construction plan at one scale: one before / after model
    built = [(v, e) for v, e in zip(views, summary["views"]) if e.get("folder")]
    summary["compare"] = []
    for i, (vb, eb) in enumerate(built):
        for va, ea in built[i + 1:]:
            pair = before_after(vb.title, va.title)
            if not pair or vb.ratio != va.ratio:
                continue
            (vb, eb), (va, ea) = ((vb, eb), (va, ea)) if pair[0] == vb.title else ((va, ea), (vb, eb))
            name = f"{stem}_view{vb.number or eb['folder'].split('_view')[1].split('_')[0]}-vs-view" \
                   f"{va.number or ea['folder'].split('_view')[1].split('_')[0]}_1-{vb.ratio}"
            res = build_compare(os.path.join(out_root, eb["folder"]), os.path.join(out_root, ea["folder"]),
                                os.path.join(out_root, name), preview=preview)
            summary["compare"].append({"folder": name, "before": vb.title, "after": va.title,
                                       "areas_m2": res["areas_m2"], "overlap": res["overlap"]})
    os.makedirs(os.path.join(out_root, "sheets"), exist_ok=True)
    with open(os.path.join(out_root, "sheets", f"{stem}.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pdf", nargs="+")
    ap.add_argument("--out-root", default=DEFAULT_ROOT)
    ap.add_argument("--page", type=int, default=0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="show build_model's output")
    ap.add_argument("--levels", help="the job's levels file (model3d/levels.py --out, or a run's 3d_levels.json)")
    ap.add_argument("--levels-from", nargs="+", metavar="PATH",
                    help="read the level marks from these PDFs or folders (the job) first")
    args = ap.parse_args(argv)
    levels = None
    if args.levels:
        levels = levels_mod.load(args.levels) or None
    elif args.levels_from:
        levels = {**levels_mod.level_table(levels_mod.scan(args.levels_from)),
                  "scale": levels_mod.job_scale(levels_mod.scan_scale(args.levels_from))}
    if levels and levels.get("levels"):
        print("levels: " + ", ".join(f"{k} {v['printed']}" for k, v in levels["levels"].items()))
    for pdf in args.pdf:
        s = build_sheet(pdf, args.out_root, args.page, check=not args.no_check, preview=not args.no_preview,
                        quiet=not args.verbose, levels=levels)
        print(f"{s['pdf']}: {len(s['views'])} views" + (f" ({s['status']})" if s.get("status") else ""))
        for v in s["views"]:
            print(f"  {str(v['number']):>4}  {v['kind']:13} {str(v['scale_text']):7} {v['title'][:44]:44} {v['status']}"
                  + (f" -> {v['folder']}" if v.get("folder") else ""))
        for c in s.get("compare", []):
            print(f"  before/after: {c['before'][:30]} -> {c['after'][:30]}: removed {c['areas_m2']['demolished']} m2, "
                  f"new {c['areas_m2']['new']} m2 -> {c['folder']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
