"""A view printed reduced takes its scale from the same view reissued full size (2026-12-23, learning/49).

    vedde-agentic\\Scripts\\python.exe model3d\\twins.py ROOT --levels LEVELS.json [--rebuild]

HPHA's 11 x 17 sheets (HPHA-06752 to 06761 and 06769) are its 48 x 36 sheets HPHA-06842 to 06851 and 06859 printed
2.1 times smaller, under the same view titles and the same printed scales. Built on their labels they came out
2.1 times too small (areas 4.4 times) and nothing caught it: no dimension to measure, too few doors to check.

A view whose scale is only its printed label (``label_only``) is matched to a view of the same title in the same
job whose scale was measured (``measured``). The pair is an observation of how much smaller the first one's page
size draws when the ratio of their walls' extents agrees within ``EXTENT_TOL`` across and up, and at least
``MIN_LAND`` of the first one's walls, scaled by that ratio, land on the other's (``register.land``). On HPHA:
twins 2.094-2.108 across and up, 73-100 % of the walls landing; views of the same title showing another area
19-34 %.

``apply`` keeps the observations in the job's levels file, where ``levels.job_scale`` turns three or more that
agree within 1 % into a factor for their page size, as section sheets' level marks do for theirs. A build of a
sheet that size then takes it unless its own sizes say otherwise ("job reissues", ``build_model``; its doors can
still refuse it). ``rebuild`` builds again the views built on their label before the factor was known.
Code only, no AI.
"""
import argparse
import collections
import json
import os
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EXTENT_TOL = 0.01   # the walls' extents' ratio across and up agree within this
MIN_LAND = 0.5      # at least this share of the reduced view's walls land on its twin's


def label_only(report: dict) -> bool:
    """The view's scale is its printed label and nothing else (no dimension, size or job factor confirmed it)."""
    s = report.get("scale_source") or ""
    return s.startswith("printed") and "confirmed" not in s and "disagree" not in s


def measured(report: dict) -> bool:
    """The view's scale was measured: its dimensions, its sheet's own sizes, or its job's section sheets."""
    s = report.get("scale_source") or ""
    return s.startswith(("calibrated", "measured", "job sections")) or "confirmed by the sheet" in s


def match(a, b) -> Optional[dict]:
    """``{factor, lands, across, up}``: ``b``'s walls are ``a``'s drawn ``factor`` times larger; None when the
    extents' ratios disagree or too little of ``a`` lands on ``b`` (walls in metres, frames of their own)."""
    from shapely import affinity
    from model3d.register import land
    if a is None or b is None or a.is_empty or b.is_empty:
        return None
    (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = a.bounds, b.bounds
    if min(ax1 - ax0, ay1 - ay0) <= 0:
        return None
    across, up = (bx1 - bx0) / (ax1 - ax0), (by1 - by0) / (ay1 - ay0)
    if abs(across / up - 1.0) > EXTENT_TOL:
        return None
    f = (across + up) / 2
    share, _ = land(affinity.scale(a, f, f, origin=(0, 0)), b)
    if share < MIN_LAND:
        return None
    return {"factor": round(f, 4), "lands": round(share, 2), "across": round(across, 4), "up": round(up, 4)}


def _walls_m(floor):
    from shapely import affinity, wkt
    from shapely.ops import unary_union
    with open(os.path.join(floor.d3, "model_parts.json"), encoding="utf-8") as fh:
        walls = [wkt.loads(w) for w in json.load(fh).get("walls") or []]
    return affinity.scale(unary_union(walls), 0.001, 0.001, origin=(0, 0)) if walls else None


def _page_pt(report: dict) -> Optional[List[float]]:
    import fitz
    try:
        with fitz.open(report["pdf"]) as doc:
            r = doc[int(report.get("page") or 0)].rect
            return [round(r.width, 1), round(r.height, 1)]
    except Exception:  # noqa: BLE001 - a copy that cannot be opened has no page size
        return None


def _title(floor) -> str:
    return " ".join((floor.view or "").upper().split())


def observations(root: str, sheets: Optional[set] = None) -> Dict[str, dict]:
    """``{"<sheet>|<view>": {sheet, view, twin, page_pt, factor, lands, ...}}`` for every view under ``root`` built on
    its label alone that matches a measured view of the same title and job (``match``); only ``sheets``' views when
    given (one job of a run that holds several)."""
    from model3d.stack import _prefix, find_floors
    groups = collections.defaultdict(list)
    for f in find_floors(root):
        if f.view and (sheets is None or f.sheet in sheets):
            groups[(_prefix(f.sheet), _title(f))].append(f)
    out = {}
    for (_, title), floors in sorted(groups.items()):
        reduced = [f for f in floors if label_only(f.report)]
        full = [f for f in floors if measured(f.report)]
        for a in reduced:
            best = None
            for b in full:
                if b.sheet == a.sheet:
                    continue
                m = match(_walls_m(a), _walls_m(b))
                if m and (best is None or m["lands"] > best[1]["lands"]):
                    best = (b, m)
            page = _page_pt(a.report) if best else None
            if best and page:
                b, m = best
                out[f"{a.sheet}|{title}"] = {"sheet": a.sheet, "view": a.view, "twin": b.sheet, "page_pt": page,
                                             **m, "twin_scale": (b.report.get("scale_source") or "")[:80]}
    return out


def apply(root: str, levels_path: str, sheets: Optional[set] = None) -> dict:
    """Observe ``root``'s reissued views (only ``sheets``', when given) into the levels file at ``levels_path``;
    returns ``{observations, scale, rebuild}``, ``rebuild`` the views still on their label whose page size now has
    a reissue factor."""
    from model3d import levels
    from model3d.stack import find_floors
    obs = observations(root, sheets)
    data = levels.add_twins(levels_path, obs)
    targets = []
    for f in find_floors(root):
        if not label_only(f.report) or (sheets is not None and f.sheet not in sheets):
            continue
        page = _page_pt(f.report)
        job = levels.job_scale_for(data, *page) if page else None
        if job and job.get("kind") == "reissued views" and job.get("corrects"):
            targets.append({"sheet": f.sheet, "view": f.view, "folder": f.folder, "pdf": f.report["pdf"],
                            "page": int(f.report.get("page") or 0), "out_root": os.path.dirname(f.folder)})
    return {"observations": obs, "scale": data.get("scale"), "rebuild": targets}


def rebuild(targets: List[dict], levels: dict, check: bool = False, preview: bool = False) -> List[dict]:
    """Build each target's sheet again with ``levels`` (which now holds the reissue factor); one build a sheet."""
    from model3d.build_sheet import build_sheet
    done, out = set(), []
    for t in targets:
        key = (os.path.abspath(t["pdf"]), t["page"], os.path.abspath(t["out_root"]))
        if key in done:
            continue
        done.add(key)
        out.append(build_sheet(t["pdf"], t["out_root"], t["page"], check=check, preview=preview, levels=levels))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", help="the folder holding the built models (drawings_2d_3d, a run's 3D output)")
    ap.add_argument("--levels", required=True, help="the job's levels file (3d_levels.json); the observations go in it")
    ap.add_argument("--rebuild", action="store_true", help="build again the views their reissues correct")
    args = ap.parse_args(argv)
    res = apply(args.root, args.levels)
    for o in res["observations"].values():
        print(f"  {o['sheet']} {o['view'][:40]}: drawn {o['factor']:.3f} times smaller than on {o['twin']} "
              f"({100 * o['lands']:.0f}% of its walls land)")
    for b in (res["scale"] or {}).get("by_page") or []:
        if b.get("kind") == "reissued views":
            print(f"  {b['page_pt'][0]} x {b['page_pt'][1]} pt sheets: x{b['factor']:.3f} of their printed scales "
                  f"({b['twins']} views reissued full size agree)")
    print(f"{len(res['observations'])} view(s) matched to a reissue; {len(res['rebuild'])} to build again")
    if args.rebuild and res["rebuild"]:
        from model3d import levels
        rebuild(res["rebuild"], levels.load(args.levels))
        print("built again:", ", ".join(sorted({t["sheet"] for t in res["rebuild"]})))
    return 0


if __name__ == "__main__":
    sys.exit(main())
