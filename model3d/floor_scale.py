"""A floor's scale corrected by the building's grid on another floor, only when sure (2026-12-23, learning/49).

    vedde-agentic\\Scripts\\python.exe model3d\\floor_scale.py ROOT --levels LEVELS.json [--rebuild]

Grid bays are the same on every floor of a building, so a floor whose grid lines fit the reference floor's (the one
``stack.py`` stacks the others on) only stretched or shrunk is drawn at another scale than its label, or its job's
factor, says. HPHA's Level 7 (HPHA-06816): its six lines A-F, five uneven bays, each 1.0292 times Level 3's, exactly.
HPHA-06867's mechanical layout: lines 2, 3 and 4 at 1.5668, and its 8 doors standard leaf widths at that scale
(100 %), not as built (38 %).

``correction`` decides for one floor, and only when sure:

* the lines one way fit the reference's at one scale exactly and their bays are uneven (``stack.off_scale``: every
  line within 2 cm; evenly spaced lines fit at any scale), more than 1 % from 1; two ways that both fit agree;
* ``MIN_LINES_ALONE`` lines or more, or else the floor's doors are standard leaf widths at that scale and not as
  built (``quality.door_leaves``);
* its doors do not refuse it (standard as built, not at that scale);
* the floor's scale was borrowed (its job's section sheets, its reissues, its bare label), never one its own sheet
  or its dimensions measured.

The reference must be sure too (``trusted``): its own scale measured, or at least two other floors fitting it within
``AGREE``. HPHA's Level 3 (HPHA-06812, its job's sections): Level 6 fits it at 1.000 by 15 grid lines, its other
sheets and Level 4's at 0.997-0.999 by their columns.

``apply`` keeps the corrections in the job's levels file ("view_scales"); a build of that view takes it before its
job's page-size factor ("building grid", ``build_model``); ``rebuild`` builds those views again. Code only, no AI.
"""
import argparse
import csv
import collections
import os
import sys
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MIN_LINES_ALONE = 5   # this many lines one way fitting exactly need no other sign
AGREE = 0.005         # floors fitting the reference within this agree with it


def borrowed(source: str) -> bool:
    """The scale came from elsewhere: the job's section sheets, the views reissued full size, or the bare label."""
    s = source or ""
    return s.startswith(("job sections", "job reissues")) or (
        s.startswith("printed") and "confirmed" not in s and "disagree" not in s)


def correction(ref_lines: Dict[str, tuple], lines: Dict[str, tuple], doors_mm: Sequence[float],
               source: str) -> Optional[dict]:
    """``{scale, lines, axis, residual_m, from, doors}``: multiply the floor's lengths by ``scale``; None when not
    sure. ``doors_mm``: the floor's door widths as built; ``source``: its scale source."""
    from model3d.quality import LEAF_GOOD, door_leaves
    from model3d.stack import grid_scale, off_scale
    if not borrowed(source):
        return None
    fits = [dict(v, axis=a) for a, v in grid_scale(ref_lines, lines).items()]
    sure = [v for v in fits if off_scale(v)]
    if not sure:
        return None
    best = max(sure, key=lambda v: v["lines"])
    clean = [v for v in fits if v["residual_m"] <= 0.02 and v["uneven"]]
    if any(abs(v["scale"] - best["scale"]) > AGREE * best["scale"] for v in clean):
        return None                       # the other way fits too, at another scale
    w = [float(x) for x in doors_mm if x]
    now, then = door_leaves(w), door_leaves([x * best["scale"] for x in w])
    if now and then and now["standard"] >= LEAF_GOOD and now["standard"] - then["standard"] >= 0.3:
        return None                       # the doors are standard leaves as built, not at that scale
    doors_agree = bool(now and then and then["standard"] >= LEAF_GOOD and then["standard"] - now["standard"] >= 0.3)
    if best["lines"] < MIN_LINES_ALONE and not doors_agree:
        return None
    why = f"{best['lines']} grid lines {best['axis']} fit only x{best['scale']:.4f}"
    if doors_agree:
        why += (f", its doors standard leaf widths at that scale ({100 * then['standard']:.0f}% of {then['doors']}, "
                f"{100 * now['standard']:.0f}% as built)")
    return {"scale": round(best["scale"], 4), "lines": best["lines"], "axis": best["axis"],
            "residual_m": best["residual_m"], "from": why,
            "doors": {"as_built": now["standard"], "at_corrected": then["standard"], "doors": now["doors"]} if now else None}


def _doors(floor) -> List[float]:
    path = os.path.join(floor.d3, "doors.csv")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [float(r["width_mm"]) for r in csv.DictReader(fh) if r.get("width_mm")]


def trusted(ref, floors) -> bool:
    """The reference's scale is sure: measured on its own sheet or by its dimensions, or at least two other floors
    (other sheets) fit it within ``AGREE``, by their grid lines or their columns."""
    from model3d import stack
    if not borrowed(ref.report.get("scale_source") or ""):
        return True
    agree = set()
    for f in floors:
        if f is ref or f.sheet == ref.sheet:
            continue
        fit = None
        g = [v for v in stack.grid_scale(ref.lines, f.lines).values() if v["residual_m"] <= 0.02 and v["uneven"]]
        if g:
            fit = max(g, key=lambda v: v["lines"])["scale"]
        elif len(ref.columns) >= stack.MIN_COLUMNS and len(f.columns) >= stack.MIN_COLUMNS:
            shift, _ = stack.align_columns(ref.columns, f.columns)
            if shift is not None:
                fit = (stack.column_scale(ref.columns, f.columns, shift) or {}).get("scale")
        if fit is not None and abs(fit - 1.0) <= AGREE:
            agree.add(f.sheet)
    return len(agree) >= 2


def corrections(root: str, sheets: Optional[set] = None) -> Dict[str, dict]:
    """``{view key: {sheet, page, view, factor, scale, from, reference, ...}}`` for each view under ``root`` (only
    ``sheets``', when given) whose scale the building's grid corrects (``correction``); ``factor`` is over the
    view's printed label."""
    from model3d import calibrate as cal
    from model3d import levels, stack
    groups = collections.defaultdict(list)
    for f in stack.find_floors(root):
        groups[stack._prefix(f.sheet)].append(f)
    out = {}
    for _, floors in sorted(groups.items()):
        stack.read_floors(floors)
        chosen, _ = stack.choose(floors)
        ref = stack.reference([f for f in chosen.values() if stack.can_place(f)])
        if ref is None or not ref.lines or not trusted(ref, floors):
            continue
        for f in floors:
            if f is ref or not f.lines or (sheets is not None and f.sheet not in sheets):
                continue
            c = correction(ref.lines, f.lines, _doors(f), f.report.get("scale_source") or "")
            printed = ((f.report.get("scale_check") or {}).get("printed") or "").split(":")[-1]
            if not c or not printed.isdigit():
                continue
            now = f.report["mm_per_pt"] / cal.mm_per_pt_for_ratio(int(printed))
            page = int(f.report.get("page") or 0)
            out[levels.view_key(f.sheet, page, f.view)] = {
                "sheet": f.sheet, "page": page, "view": f.view, "factor": round(now * c["scale"], 4), **c,
                "reference": f"{ref.storey}, {ref.sheet}", "was": (f.report.get("scale_source") or "")[:80]}
    return out


def apply(root: str, levels_path: str, sheets: Optional[set] = None) -> dict:
    """Find the corrections under ``root`` and keep them in the levels file at ``levels_path``; returns
    ``{corrections, rebuild}``, ``rebuild`` the views to build again."""
    from model3d import levels, stack
    found = corrections(root, sheets)
    if found:
        levels.add_view_scales(levels_path, found)
    targets = []
    for f in stack.find_floors(root):
        if levels.view_key(f.sheet, int(f.report.get("page") or 0), f.view) in found:
            targets.append({"sheet": f.sheet, "view": f.view, "folder": f.folder, "pdf": f.report["pdf"],
                            "page": int(f.report.get("page") or 0), "out_root": os.path.dirname(f.folder)})
    return {"corrections": found, "rebuild": targets}


def rebuild(targets: List[dict], levels: dict, check: bool = False, preview: bool = False) -> list:
    """Build each target's sheet again with ``levels`` (which now holds its corrected scale); one build a sheet."""
    from model3d.twins import rebuild as rebuild_sheets
    return rebuild_sheets(targets, levels, check=check, preview=preview)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the folder holding the built models (drawings_2d_3d, a run's 3D output)")
    ap.add_argument("--levels", required=True, help="the job's levels file (3d_levels.json); the corrections go in it")
    ap.add_argument("--rebuild", action="store_true", help="build again the views whose scale is corrected")
    args = ap.parse_args(argv)
    res = apply(args.root, args.levels)
    for c in res["corrections"].values():
        print(f"  {c['sheet']} {c['view'][:40]}: x{c['scale']:.4f} ({c['from']}; on {c['reference']})")
    print(f"{len(res['corrections'])} view(s) corrected by the building's grid")
    if args.rebuild and res["rebuild"]:
        from model3d import levels
        rebuild(res["rebuild"], levels.load(args.levels))
        print("built again:", ", ".join(sorted({t["sheet"] for t in res["rebuild"]})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
