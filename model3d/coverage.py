"""Coverage of the 2D->3D build on real jobs: how many floor plans the drawings hold, and how many build.

    vedde-agentic\\Scripts\\python.exe model3d\\coverage.py FOLDER_OR_PDF [...] [--out runs\\<date>-coverage]
        [--workers N] [--timeout 600] [--max-pages 10] [--keep-models]

Every PDF under the folders (every page, up to ``--max-pages``) goes through ``build_sheet`` in a
process of its own, so one slow or broken sheet cannot stop the run (``--timeout`` seconds a page),
without the wall check or the preview image. No Azure. Writes to ``--out``:

    coverage.json   totals, totals per job, and every row
    coverage.csv    one row per view (or per page when it has none): job, sheet, kind, status, quality
    summary.md      the totals as tables

The job is the folder given (``SO-20260396``), whatever project folders it holds. ``has_dwg`` says a ``.dwg``
of the same name sits beside the PDF: those sheets can be measured against their DWG
(``model3d/accuracy.py``). Models are built in ``--out/models`` and removed at the end unless
``--keep-models``.
"""
import argparse
import collections
import csv
import datetime
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

BUILD_SHEET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "build_sheet.py")
COLUMNS = ["job", "folder", "sheet", "page", "view", "kind", "title", "scale", "status", "quality",
           "quality_reasons", "doors", "glass_runs", "fixtures", "rooms", "rooms_named", "has_dwg",
           "before_after", "seconds"]


def find_pdfs(paths):
    """(job, pdf) for every PDF under the paths, sorted."""
    found = []
    for path in paths:
        path = os.path.abspath(path)
        if os.path.isfile(path):
            found.append((os.path.basename(os.path.dirname(path)), path))
            continue
        for d, _, files in os.walk(path):
            for f in files:
                if f.lower().endswith(".pdf"):
                    found.append((os.path.basename(path), os.path.join(d, f)))
    return sorted(found)


def _has_dwg(pdf: str) -> bool:
    stem = os.path.splitext(os.path.basename(pdf))[0].lower()
    try:
        return any(os.path.splitext(f)[0].lower() == stem and f.lower().endswith(".dwg")
                   for f in os.listdir(os.path.dirname(pdf)))
    except OSError:
        return False


def _page_count(pdf: str) -> int:
    import fitz
    try:
        with fitz.open(pdf) as doc:
            return doc.page_count
    except Exception:
        return -1


def run_page(task, models_root: str, timeout: int, levels_files: Optional[Dict[str, str]] = None) -> list:
    """Rows for one page of one PDF, built by build_sheet in its own process (with its job's level marks,
    ``levels_files[job]``, learning/46)."""
    n, job, pdf, page = task
    stem = os.path.splitext(os.path.basename(pdf))[0]
    base = {"job": job, "folder": os.path.dirname(pdf), "sheet": stem, "page": page + 1,
            "has_dwg": "yes" if _has_dwg(pdf) else "no"}
    out_root = os.path.join(models_root, f"{n:05d}")
    t0 = time.time()
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    try:
        lv = (levels_files or {}).get(job)
        proc = subprocess.run([sys.executable, BUILD_SHEET, pdf, "--page", str(page), "--out-root", out_root,
                               "--no-check", "--no-preview"] + (["--levels", lv] if lv else []), capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return [dict(base, status=f"timed out (over {timeout} s)", seconds=round(time.time() - t0, 1))]
    secs = round(time.time() - t0, 1)
    sheet_json = os.path.join(out_root, "sheets", f"{stem}{f'_p{page + 1}' if page else ''}.json")
    if proc.returncode != 0 or not os.path.exists(sheet_json):
        last = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:] or ["no output"]
        return [dict(base, status=f"failed: {last[0][:160]}", seconds=secs)]
    with open(sheet_json, encoding="utf-8") as fh:
        sheet = json.load(fh)
    if not sheet["views"]:
        return [dict(base, status=sheet.get("status", "no views"), seconds=secs)]
    rows = []
    for v in sheet["views"]:
        res = v.get("result") or {}
        q = res.get("quality") or {}
        rows.append(dict(base, view=v.get("number") or "", kind=v["kind"], title=v.get("title", ""),
                         scale=v.get("scale_text") or "", status=v["status"], quality=q.get("grade", ""),
                         quality_reasons="; ".join(q.get("reasons", [])),
                         doors=(res.get("doors") or {}).get("count", ""),
                         glass_runs=(res.get("windows") or {}).get("count", ""),
                         fixtures=sum((res.get("fixtures") or {}).values()) if res.get("fixtures") else "",
                         rooms=(res.get("rooms") or {}).get("count", 0 if v["status"] == "built" else ""),
                         rooms_named=(res.get("rooms") or {}).get("named", 0 if v["status"] == "built" else ""),
                         seconds=secs))
    rows[0]["before_after"] = len(sheet.get("compare", []))
    return rows


def totals(rows) -> dict:
    pages = {(r["job"], r["folder"], r["sheet"], r["page"]) for r in rows}
    bad = ("not a vector PDF", "timed out", "failed", "unreadable")
    vector = {(r["job"], r["folder"], r["sheet"], r["page"]) for r in rows if not r["status"].startswith(bad)}
    views = [r for r in rows if r.get("kind")]
    plans = [r for r in views if r["kind"] == "floor_plan"]
    built = [r for r in plans if r["status"] == "built"]
    return {
        "pdfs": len({(r["folder"], r["sheet"]) for r in rows}),
        "pages": len(pages),
        "vector_pages": len(vector),
        "pages_by_status": dict(collections.Counter(r["status"] for r in rows if not r.get("kind"))),
        "views": len(views),
        "views_by_kind": dict(collections.Counter(r["kind"] for r in views)),
        "floor_plans": dict(collections.Counter(r["status"] for r in plans)),
        "quality": dict(collections.Counter(r["quality"] for r in built)),
        "built_with_dwg": sum(1 for r in built if r["has_dwg"] == "yes"),
        "rooms": {"plans_with_rooms": sum(1 for r in built if r.get("rooms")),
                  "rooms": sum(int(r.get("rooms") or 0) for r in built),
                  "named": sum(int(r.get("rooms_named") or 0) for r in built)},
        "before_after": sum(int(r.get("before_after") or 0) for r in rows),
    }


def _md_counts(d: dict) -> str:
    return ", ".join(f"{k}: {v}" for k, v in sorted(d.items(), key=lambda kv: -kv[1])) or "none"


def write_summary(path: str, cov: dict) -> None:
    t = cov["totals"]
    lines = [f"# 2D to 3D coverage, {cov['date']}", "",
             f"Folders: {', '.join(cov['inputs'])}", "",
             "| Job | PDFs | Pages | Vector pages | Views | Floor plans | Built | High | Medium | Low |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for job, jt in list(cov["by_job"].items()) + [("**All**", t)]:
        fp = sum(jt["floor_plans"].values())
        q = jt["quality"]
        lines.append(f"| {job} | {jt['pdfs']} | {jt['pages']} | {jt['vector_pages']} | {jt['views']} | {fp} | "
                     f"{jt['floor_plans'].get('built', 0)} | {q.get('High', 0)} | {q.get('Medium', 0)} | {q.get('Low', 0)} |")
    lines += ["", f"- Views by kind: {_md_counts(t['views_by_kind'])}",
              f"- What became of the floor plans: {_md_counts(t['floor_plans'])}",
              f"- Pages with no view: {_md_counts(t['pages_by_status'])}",
              f"- Built floor plans with a DWG of the same name beside the PDF: {t['built_with_dwg']}",
              f"- Rooms: {t['rooms']['rooms']} in {t['rooms']['plans_with_rooms']} built plans, "
              f"{t['rooms']['named']} named from their tags; before / after models: {t['before_after']}",
              f"- Run time: {cov['seconds'] / 60:.1f} min with {cov['workers']} workers"]
    for job, lv in (cov.get("levels") or {}).items():
        if lv:
            lines.append(f"- Levels printed in {job}: " + ", ".join(f"{k} {v}" for k, v in lv.items()))
    for b in cov.get("stacked") or []:
        lines.append(f"- Stacked: {b['building']}: {', '.join(b['floors'])} -> models/{b['folder']}")
    lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


def rebuild_reissued(tasks: list, rows: list, models_root: str, timeout: int, levels_files: Dict[str, str]) -> List[int]:
    """Each job's views printed reduced (``model3d/twins.py``): their page size's factor from the same views
    reissued full size goes in the job's levels file, and the pages built on their labels are built again, their
    rows replaced (learning/49). Returns the task numbers built again."""
    from model3d import twins
    sheets = _sheets_by_job(tasks)
    return _build_again(tasks, rows, models_root, timeout, levels_files,
                        {job: twins.apply(models_root, path, sheets[job])["rebuild"]
                         for job, path in sorted(levels_files.items())})


def rebuild_by_grid(tasks: list, rows: list, models_root: str, timeout: int, levels_files: Dict[str, str]) -> List[int]:
    """Each job's views whose scale the building's grid on another floor corrects (``model3d/floor_scale.py``, only
    when sure): the correction goes in the job's levels file and those pages are built again, their rows replaced
    (learning/49). Returns the task numbers built again."""
    from model3d import floor_scale
    sheets = _sheets_by_job(tasks)
    return _build_again(tasks, rows, models_root, timeout, levels_files,
                        {job: floor_scale.apply(models_root, path, sheets[job])["rebuild"]
                         for job, path in sorted(levels_files.items())})


def _sheets_by_job(tasks: list) -> Dict[str, set]:
    sheets: Dict[str, set] = collections.defaultdict(set)
    for _, job, pdf, _ in tasks:
        sheets[job].add(os.path.splitext(os.path.basename(pdf))[0])
    return sheets


def _build_again(tasks: list, rows: list, models_root: str, timeout: int, levels_files: Dict[str, str],
                 targets: Dict[str, list]) -> List[int]:
    """Build again the pages of ``targets`` (model folders under ``models_root``), their rows replaced."""
    again = {int(os.path.relpath(t["out_root"], models_root).split(os.sep)[0]) for ts in targets.values() for t in ts}
    for n in sorted(again):
        _, job, pdf, page = tasks[n]
        stem = os.path.splitext(os.path.basename(pdf))[0]
        rows[:] = [r for r in rows if not (r["job"] == job and r["sheet"] == stem and r["page"] == page + 1)]
        rows.extend(run_page(tasks[n], models_root, timeout, levels_files))
    return sorted(again)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default=os.path.join(config.VISION_ROOT, "runs",
                                                  datetime.date.today().strftime("%Y%m%d") + "-coverage"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--timeout", type=int, default=600, help="seconds a page")
    ap.add_argument("--max-pages", type=int, default=10)
    ap.add_argument("--keep-models", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    models_root = os.path.join(args.out, "models")
    tasks, rows = [], []
    for job, pdf in find_pdfs(args.paths):
        n_pages = _page_count(pdf)
        if n_pages < 1:
            rows.append({"job": job, "folder": os.path.dirname(pdf), "sheet": os.path.splitext(os.path.basename(pdf))[0],
                         "page": 1, "status": "unreadable PDF", "has_dwg": "yes" if _has_dwg(pdf) else "no"})
            continue
        for page in range(min(n_pages, args.max_pages)):
            tasks.append((len(tasks), job, pdf, page))
    # each job's level marks first (model3d/levels.py): a floor gets its elevation and storey height from them
    from model3d import levels as levels_mod
    levels_files, levels_by_job = {}, {}
    for job in sorted({t[1] for t in tasks}):
        path = os.path.join(args.out, "levels", f"{job}.json")
        first = [t[2] for t in tasks if t[1] == job and t[3] == 0]
        # and the factor its section sheets are drawn at against their printed scales (learning/48)
        data = levels_mod.save(path, levels_mod.scan(first), levels_mod.scan_scale(first))
        levels_files[job] = path
        levels_by_job[job] = {k: v["printed"] for k, v in data["levels"].items()}
        if data["levels"]:
            print(f"{job}: levels " + ", ".join(f"{k} {v}" for k, v in levels_by_job[job].items()), flush=True)
        for sc in data["scale"]["by_page"]:
            print(f"{job}: {sc['page_pt'][0]} x {sc['page_pt'][1]} pt sheets drawn x{1 / sc['factor']:.3f} their printed "
                  f"scales ({sc['gaps']} storey gaps on {len(sc['sheets'])} sheets)", flush=True)
    t0 = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda t: run_page(t, models_root, args.timeout, levels_files), tasks):
            rows.extend(result)
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} pages, {time.time() - t0:.0f} s", flush=True)
    again = rebuild_reissued(tasks, rows, models_root, args.timeout, levels_files)
    if again:
        print(f"{len(again)} page(s) built again at the scale of the same views reissued full size", flush=True)
    again = rebuild_by_grid(tasks, rows, models_root, args.timeout, levels_files)
    if again:
        print(f"{len(again)} page(s) built again at the scale the building's grid on another floor gives", flush=True)
    for r in rows:
        r["folder"] = os.path.relpath(r["folder"], config.VISION_ROOT) if r["folder"].startswith(config.VISION_ROOT) else r["folder"]
    by_job = collections.OrderedDict((job, totals([r for r in rows if r["job"] == job]))
                                     for job in sorted({r["job"] for r in rows}))
    stacked = []
    if args.keep_models:  # the buildings' floors stacked where their grids place them (model3d/stack.py)
        from model3d.stack import stack_root
        st = stack_root(models_root)
        stacked = [{"building": b["building"], "floors": [f"{p['storey']} ({p['sheet']})" for p in b["placed"]],
                    "folder": b["folder"]} for b in st["buildings"] if b.get("folder")]
    cov = {"date": datetime.date.today().isoformat(), "inputs": args.paths, "workers": args.workers,
           "seconds": round(time.time() - t0, 1), "totals": totals(rows), "by_job": by_job, "rows": rows,
           "levels": levels_by_job, "stacked": stacked}
    with open(os.path.join(args.out, "coverage.json"), "w", encoding="utf-8") as fh:
        json.dump(cov, fh, indent=1)
    with open(os.path.join(args.out, "coverage.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in COLUMNS})
    write_summary(os.path.join(args.out, "summary.md"), cov)
    if not args.keep_models:
        shutil.rmtree(models_root, ignore_errors=True)
    t = cov["totals"]
    print(f"{t['pdfs']} PDFs, {t['pages']} pages ({t['vector_pages']} vector), {t['views']} views, "
          f"floor plans {t['floor_plans']}, quality {t['quality']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
