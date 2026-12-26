"""Takeoff bench: count symbols on labelled sheets; precision / recall, CAD and steps per sheet.

    veede-api\\Scripts\\python.exe edde-vision\\bench\\run_takeoff_bench.py
        [--readers candidates,vision_agent] [--uids ...] [--items FB,RSP]

A label opts in with a ``symbols`` block (see bench/labels.py and
bench/labels_example/takeoff_example.json):

    "symbols": {"FB": {"count": 3, "boxes": [[x0, y0, x1, y1], ...],
                       "example_box": [x0, y0, x1, y1], "description": "floor box"}}

Readers:
- ``candidates``   $0: code only. Vector clusters shaped like ``example_box`` (a legend or
                   plan instance), template matching on scans. Needs ``example_box``.
- ``vision_agent`` LIVE: the symbol_count task (legend, declutter, candidates, mark,
                   view marks, fix, submit).
Matching: a predicted mark is a true positive when its centre falls inside an unmatched
labelled box (grown by 25%). Without boxes only the count error is reported.
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

from bench.labels import load_labels, resolve_file  # noqa: E402
from bench.report import print_table, write_report  # noqa: E402
from page_source import open_page  # noqa: E402
from tools import candidates as cand_mod  # noqa: E402
from tools.coords import center, contains_point  # noqa: E402


def _grow(box, k=0.25):
    w, h = box[2] - box[0], box[3] - box[1]
    return [box[0] - k * w, box[1] - k * h, box[2] + k * w, box[3] + k * h]


def match(pred_boxes, gold_boxes):
    """Greedy centre-in-box matching -> (tp, fp, fn)."""
    free = [_grow(b) for b in gold_boxes]
    tp = 0
    for p in pred_boxes:
        c = center(p)
        hit = next((i for i, g in enumerate(free) if g is not None and contains_point(g, c)), None)
        if hit is not None:
            free[hit] = None
            tp += 1
    return tp, len(pred_boxes) - tp, len(gold_boxes) - tp


def in_region(box, region) -> bool:
    return region is None or contains_point(region, center(box))


def candidates_reader(page, spec):
    """Look-alikes of ``example_box`` (the example counts too when it lies in the region)."""
    ex = spec.get("example_box")
    region = spec.get("region")
    if not ex:
        return None, "no example_box"
    if page.kind == "pdf" and page.pdf_page.get_drawings():
        found = [c.box for c in cand_mod.merge(cand_mod.similar_to(cand_mod.vector_clusters(page), ex),
                                               cand_mod.similar_paths(page, ex))]
        how = "vector"
    else:
        found = [c.box for c in cand_mod.template_matches(page, ex, region=region or (0, 0, 1, 1))]
        how = "template"
    boxes = [b for b in found + [ex] if in_region(b, region)]
    return boxes, how


def score_row(uid, item, reader, spec, boxes, cad=0.0, steps=0, status="", seconds=0.0, error=""):
    gold_n = spec.get("count")
    gold_boxes = spec.get("boxes") or []
    n = len(boxes) if boxes is not None else None
    row = {"uid": uid, "item": item, "reader": reader, "gold_count": gold_n, "pred_count": n,
           "count_error": (n - gold_n) if (n is not None and gold_n is not None) else None,
           "tp": None, "fp": None, "fn": None, "precision": None, "recall": None,
           "cad": cad, "steps": steps, "status": status, "seconds": seconds, "error": error}
    if boxes is not None and gold_boxes:
        tp, fp, fn = match(boxes, gold_boxes)
        row.update(tp=tp, fp=fp, fn=fn,
                   precision=round(tp / (tp + fp), 3) if tp + fp else None,
                   recall=round(tp / (tp + fn), 3) if tp + fn else None)
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readers", default="candidates,vision_agent")
    ap.add_argument("--uids", default="")
    ap.add_argument("--items", default="")
    ap.add_argument("--labels-dir", default=config.LABELS_DIR)
    args = ap.parse_args(argv)

    settings = config.load_settings()
    readers = [r.strip() for r in args.readers.split(",") if r.strip()]
    if "vision_agent" in readers and not settings.vision.configured:
        print("Skipping vision_agent: Azure vision deployment not configured (edde-vision/.env).")
        readers.remove("vision_agent")
    items_filter = {i for i in args.items.split(",") if i}
    labels = [l for l in load_labels(args.labels_dir, [u for u in args.uids.split(",") if u] or None)
              if l.get("symbols")]
    if not labels:
        print("No label has a 'symbols' block yet. Add counts (and boxes) to bench/labels/<uid>.json; "
              "see bench/labels_example/takeoff_example.json.")
        return 2

    from agent.loop import new_run_dir, run_task

    run_dir = new_run_dir(config.RUNS_DIR, "takeoff")
    client = None
    if "vision_agent" in readers:
        from agent.client import VisionClient

        client = VisionClient(settings, run_id=os.path.basename(run_dir))
    rows = []
    for lab in labels:
        path = resolve_file(lab)
        for item, spec in lab["symbols"].items():
            if items_filter and item not in items_filter:
                continue
            for reader in readers:
                t0 = time.time()
                try:
                    with open_page(path, lab.get("page", 0)) as page:
                        if reader == "candidates":
                            boxes, how = candidates_reader(page, spec)
                            rows.append(score_row(lab["uid"], item, reader, spec, boxes, status=how,
                                                  seconds=round(time.time() - t0, 1)))
                        elif reader == "vision_agent":
                            region = spec.get("region")
                            where = (f"only inside page box {region} (fractions x0, y0, x1, y1)"
                                     if region else "")
                            res = run_task(client, page, "symbol_count",
                                           os.path.join(run_dir, f"{lab['uid']}_{item}"),
                                           item=item, description=spec.get("description", ""),
                                           where=where, max_steps=settings.caps.max_steps_per_task,
                                           tile_max_px=settings.caps.tile_max_px)
                            boxes = [m["box"] for m in res.marks
                                     if m["label"].upper() == item.upper() and in_region(m["box"], region)]
                            rows.append(score_row(lab["uid"], item, reader, spec, boxes, cad=res.cad,
                                                  steps=res.steps, status=res.status,
                                                  seconds=res.seconds, error=res.error))
                except Exception as exc:
                    rows.append(score_row(lab["uid"], item, reader, spec, None, status="error",
                                          error=f"{type(exc).__name__}: {exc}"[:300]))
                r = rows[-1]
                print(f"{lab['uid']} {item} {reader}: count {r['pred_count']} / {r['gold_count']} "
                      f"P={r['precision']} R={r['recall']} CA${r['cad']:.4f} {r['status']}")
    df = pd.DataFrame(rows)
    summary = (df.groupby("reader").agg(
        sheets_items=("uid", "size"), exact_counts=("count_error", lambda s: int((s == 0).sum())),
        mean_abs_count_error=("count_error", lambda s: round(s.abs().mean(), 2) if s.notna().any() else None),
        tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"), cad=("cad", "sum"), steps=("steps", "mean"))
        .reset_index())
    summary["precision"] = (summary["tp"] / (summary["tp"] + summary["fp"])).round(3)
    summary["recall"] = (summary["tp"] / (summary["tp"] + summary["fn"])).round(3)
    out = write_report(os.path.join(run_dir, "report.xlsx"), {"summary": summary, "rows": df})
    print_table(summary)
    if client is not None:
        print("vision ledger:", client.ledger.summary())
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
