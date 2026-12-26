"""Check a built 3D wall model against its 2D sheet. Nothing is rebuilt: the run's report.json
and walls_overlay.png are read, the wall sources are re-measured from the PDF, and the overlay
goes to the vision model once (LIVE, about CA$0.02).

    veede-api\\Scripts\\python.exe edde-vision\\model3d\\check_walls.py edde-vision\\runs\\3d_UHN-000026_new [--no-vision]

Writes ``check.json`` beside report.json and prints it.

Measured here (never by the model): filled-poche area vs line-pair area, the pair-gap histogram
in mm (a real partition gives a peak; mass spread from ~150 to 600 mm means the pairs are not a
wall thickness), the printed scales near the view, and the calibration the report recorded.
"""

import argparse
import collections
import io
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import fitz  # noqa: E402
from PIL import Image  # noqa: E402
from shapely.geometry import box as shp_box  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

from model3d import walls as W  # noqa: E402
from page_source import open_page  # noqa: E402

PROMPT = (
    "This image is an architectural sheet. Translucent red is a wall footprint taken from the linework. "
    "Blue outlines are holes. Compare the red to the black drawing. Return JSON: verdict (pass or fail), "
    "plan_views (each view you can see, and whether it is painted), false_walls (red that is not a wall of the "
    "one chosen plan: casework, furniture, a reduced or not-to-scale key plan, notes, a neighboring view inside "
    "the crop), missed_walls (wall lines of that one plan that are not red), other (printed scale labels, and any "
    "legend entry for lineweight). Fail when the red is not the walls of exactly one plan view. Do not invent "
    "millimetre sizes. A heavy black line is a wall only when a legend in this image says so; if the legend calls "
    "it duct, rigid duct, or a service, it is not a missed wall. If no legend is visible, say so and do not call "
    "that line a missed wall."
)
BIN_MM = 25


def measure_page(page, region, mm_per_pt: float, model_area_m2=None) -> dict:
    """Wall fill / pair stats inside ``region`` (view fractions) for an open ``Page``."""
    s = float(mm_per_pt)
    clip = fitz.Rect(*page.frac_to_view(region)) * page.pdf_page.derotation_matrix
    clip.normalize()
    match = W._matcher(W.WALL_LAYERS, W.NOT_WALL_FILL_LAYERS)  # the fills the walls are built from (walls.py)
    fills, fill_layers, pattern_fills = [], collections.Counter(), 0
    for path in page.pdf_page.get_drawings():
        if path.get("fill") is None or not match(path.get("layer") or ""):
            continue
        if not fitz.Rect(path["rect"]).intersects(clip):
            continue
        poly = W._path_polygon(path)
        if poly is not None:
            fills.append(poly)
            fill_layers[path.get("layer") or "(none)"] += 1
            pattern_fills += bool(re.search(W.NOT_WALL_LAYERS, path.get("layer") or "", re.I))
    t_min, t_max = 50.0 / s, 600.0 / s
    pairs_match = W._matcher(W.WALL_LAYERS, W.NOT_WALL_LAYERS)  # a hatch's lines are no wall
    rects, gaps = W.pair_rectangles(W.wall_segments(page, clip, pairs_match), t_min, t_max, min_len=2 * t_min)
    cbox = shp_box(clip.x0, clip.y0, clip.x1, clip.y1)
    fill_u = unary_union(fills).intersection(cbox) if fills else None
    pair_u = unary_union(rects).intersection(cbox) if rects else None
    pair_only = pair_u.difference(fill_u) if (pair_u is not None and fill_u is not None) else pair_u
    words = page.pdf_page.get_text("text", clip=clip) or ""
    sheet = page.pdf_page.get_text("text") or ""
    scale_re = r"\b1\s?:\s?\d{1,4}\b|\bNTS\b|NOT TO SCALE"
    hist = collections.Counter(int(g * s // BIN_MM) * BIN_MM for g in gaps)
    total = sum(hist.values()) or 1
    top = hist.most_common(3)
    spread = sum(v for k, v in hist.items() if 150 <= k < 600) / total
    peak_share = top[0][1] / total if top else 0.0
    m2 = s * s / 1e6
    return {
        "fill_polygons": len(fills), "pattern_fill_polygons": pattern_fills, "fill_layers": dict(fill_layers),
        "fill_area_m2": round(fill_u.area * m2, 3) if fill_u is not None else 0.0,
        "pair_rectangles": len(rects),
        "pair_only_area_m2": round(pair_only.area * m2, 3) if pair_only is not None else 0.0,
        "model_area_m2": model_area_m2,
        "gap_hist_mm": {f"{k}-{k + BIN_MM}": v for k, v in sorted(hist.items())},
        "gap_peak_mm": f"{top[0][0]}-{top[0][0] + BIN_MM}" if top else None,
        "gap_peak_share": round(peak_share, 3),
        "gap_share_150_600": round(spread, 3),
        "scales_in_region": sorted(set(m.group(0).replace(" ", "") for m in re.finditer(scale_re, words, re.I))),
        "scales_on_sheet": sorted(set(m.group(0).replace(" ", "") for m in re.finditer(scale_re, sheet, re.I))),
    }


def measure(report: dict) -> dict:
    with open_page(report["pdf"], report.get("page", 0)) as page:
        return measure_page(page, report["region"], report["mm_per_pt"],
                            (report.get("walls") or {}).get("area_m2"))


def metrics_look_ok(measured: dict) -> bool:
    """True when fills dominate and pair gaps (if any) are peaked — skip vision check."""
    fills = int(measured.get("fill_polygons") or 0)
    pairs = int(measured.get("pair_rectangles") or 0)
    if fills <= 0:
        return False
    if pairs == 0:
        return True
    peak = float(measured.get("gap_peak_share") or 0.0)
    spread = float(measured.get("gap_share_150_600") or 0.0)
    return peak >= 0.28 and spread <= 0.55


def ask_vision(overlay: str, long_side: int = 1400) -> dict:
    import base64

    import config
    from agent.client import VisionClient, image_part, parse_json_answer

    img = Image.open(overlay).convert("RGB")
    k = long_side / max(img.size)
    img = img.resize((round(img.width * k), round(img.height * k)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    settings = config.load_settings()
    client = VisionClient(settings, run_id="wallcheck")
    msg = client.complete([{"role": "user", "content": [{"type": "text", "text": PROMPT},
                                                         image_part(url, client.detail)]}],
                          page_key=os.path.basename(os.path.dirname(overlay)), json_answer=True)
    return {"answer": parse_json_answer(msg["content"]), "usage": msg["usage"], "image_px": list(img.size)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--vision-on-fail-only", action="store_true",
                    help="call vision only when fill/pair metrics look bad (default with auto)")
    ap.add_argument("--always-vision", action="store_true",
                    help="always call vision unless --no-vision")
    args = ap.parse_args(argv)
    with open(os.path.join(args.run_dir, "report.json"), encoding="utf-8") as fh:
        report = json.load(fh)
    measured = measure(report)
    out = {"sheet": os.path.splitext(os.path.basename(report["pdf"]))[0], "region": report["region"],
           "scale_source": report.get("scale_source"), "calibration_ok": report["calibration"].get("ok"),
           "calibration_reason": report["calibration"].get("reason"),
           "title_block_scales": report["calibration"].get("title_block_scales"),
           "area_m2": report["walls"].get("area_m2"),
           "median_thickness_mm": report["walls"].get("median_thickness_mm"),
           "height_m": report.get("height_m"), "measured": measured,
           "metrics_ok": metrics_look_ok(measured)}
    # default: vision only when metrics look bad; --always-vision forces a call; --no-vision never
    use_vision = (not args.no_vision) and (args.always_vision or not out["metrics_ok"])
    out["vision_skipped"] = not use_vision
    if use_vision:
        out["vision"] = ask_vision(os.path.join(args.run_dir, "walls_overlay.png"))
    with open(os.path.join(args.run_dir, "check.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
