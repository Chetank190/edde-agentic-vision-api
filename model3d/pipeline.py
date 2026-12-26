"""2D -> 3D for the drawings a run processes, switched on in config.ini.

    [MODEL3D]
    enabled = 1

At the end of an EDDE server wave (``edde_server_entry.py``, after its rows and workbooks are written)
and at the end of a ``run_extract`` run, every drawing the run processed goes through
``model3d/build_sheet.py``: each floor plan drawn to scale on a vector PDF with CAD layers becomes a 3D
model with its viewer, plan overlay, room and door schedules (``build_sheet`` decides what applies;
scans, details, elevations and sheets without a titled plan are listed and skipped). No Azure, no AI:
it costs only time, about 20 s for a page with a floor plan (up to 3 min for a large one) and 2 s for
one without.

It never changes a row: each page runs in its own process with a time limit, a failure is listed and
the run goes on, and a page that prints nothing for a minute gets a line on its behalf (the EDDE server
stops a wave that stays silent for 10 minutes). A run has a time budget too; what it leaves is built by
the next run, and a drawing built before (same size and date) is not built again.

Output (``out_root``): the model folders as ``build_sheet`` writes them (``<SHEET>_view<N>_1-<scale>/``,
``sheets/<SHEET>.json``), in the drawing's own sub-folder, and ``3d_summary.csv`` / ``3d_summary.json``:
one row per view found, what happened to it and where its model is; ``3d_rooms.xlsx``: every model's rooms and
doors in one workbook for a facility manager (``write_rooms_workbook``); each model also has its ``model.ifc``.

Floor heights (learning/46): before building, the level marks the run's drawings print ("LEVEL 3 +23'-0\"" on
section sheets) are added to ``out_root/3d_levels.json`` (``model3d/levels.py``; an earlier wave's sheets still
count), and each floor plan gets its storey's elevation and, when the next level is printed too, its storey
height as the wall height. After building, views printed reduced take the scale of the same views reissued full
size (``model3d/twins.py``: their page size's factor goes in ``3d_levels.json`` and those drawings are built again,
learning/49); then ``stack = 1`` (the default) stacks each building's floors into ``out_root/stacked_3d/``
(``model3d/stack.py``) where their grid lines, columns or named stairs place them for sure; the per-floor folders
are only read.
"""
import collections
import configparser
import csv
import json
import os
import re
import subprocess
import threading
import sys
import time
from dataclasses import asdict, dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD_SHEET = os.path.join(VISION_ROOT, "model3d", "build_sheet.py")
SECTION = "MODEL3D"
DONE_FILE = "3d_done.json"
LEVELS_FILE = "3d_levels.json"
HEARTBEAT_S = 60


@dataclass
class Settings:
    enabled: bool = False
    max_seconds_per_page: int = 300
    max_minutes_per_run: float = 30.0
    max_pages: int = 10
    output_dir: str = ""
    preview: bool = True
    workers: int = 1  # drawings built side by side (each page is its own process)
    stack: bool = True  # floors stacked into out_root/stacked_3d after building (model3d/stack.py, learning/46)
    levels_file: str = ""  # set by build_drawings: the run's level marks (model3d/levels.py), not read from config


def _bool(value: str) -> bool:
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def read_settings(config_ini: Optional[str]) -> Settings:
    """``[MODEL3D]`` of ``config_ini``; off when the file or the section is missing."""
    s = Settings()
    if not config_ini or not os.path.isfile(config_ini):
        return s
    cp = configparser.ConfigParser(interpolation=None)
    try:
        with open(config_ini) as fh:
            cp.read_file(fh)
    except UnicodeDecodeError:
        cp = configparser.ConfigParser(interpolation=None)
        cp.read(config_ini, encoding="utf-8")
    if not cp.has_section(SECTION):
        return s
    sec = cp[SECTION]

    def num(key, default, kind):
        try:
            return kind(sec.get(key, "").strip() or default)
        except ValueError:
            return default
    return Settings(enabled=_bool(sec.get("enabled", "0")),
                    max_seconds_per_page=num("max_seconds_per_page", s.max_seconds_per_page, int),
                    max_minutes_per_run=num("max_minutes_per_run", s.max_minutes_per_run, float),
                    max_pages=num("max_pages", s.max_pages, int),
                    output_dir=sec.get("output_dir", "").strip(),
                    preview=_bool(sec.get("preview", "1")),
                    workers=max(1, num("workers", s.workers, int)),
                    stack=_bool(sec.get("stack", "1")))


def page_count(path: str) -> int:
    try:
        import fitz
        with fitz.open(path) as doc:
            return doc.page_count
    except Exception:  # noqa: BLE001 - not a PDF fitz can open: build_sheet says so
        return 1


def _sheet_summary(out_dir: str, path: str, page: int) -> Optional[dict]:
    stem = os.path.splitext(os.path.basename(path))[0] + (f"_p{page + 1}" if page else "")
    p = os.path.join(out_dir, "sheets", f"{stem}.json")
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def build_page(path: str, page: int, out_dir: str, settings: Settings, name: str,
               log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic) -> dict:
    """``build_sheet`` on one page in its own process: {"page", "status", "views"}."""
    os.makedirs(out_dir, exist_ok=True)
    cmd = [sys.executable, BUILD_SHEET, path, "--out-root", out_dir, "--page", str(page)]
    if settings.levels_file and os.path.isfile(settings.levels_file):
        cmd += ["--levels", settings.levels_file]
    if not settings.preview:
        cmd.append("--no-preview")
    start = clock()
    try:
        proc = subprocess.Popen(cmd, cwd=VISION_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE)
    except OSError as exc:
        return {"page": page + 1, "status": f"failed to start: {exc}", "views": []}
    status = None
    while True:
        try:
            _, err = proc.communicate(timeout=HEARTBEAT_S)
            break
        except subprocess.TimeoutExpired:
            waited = clock() - start
            if waited >= settings.max_seconds_per_page:
                proc.kill()
                proc.communicate()
                status = f"stopped after {settings.max_seconds_per_page} s"
                break
            log(f"  3D: still building {name}" + (f" page {page + 1}" if page else "") + f" ({waited:.0f} s)")
    summary = _sheet_summary(out_dir, path, page)
    views = summary.get("views", []) if summary else []
    if status is None:
        if proc.returncode != 0:
            last = (err or b"").decode("utf-8", errors="replace").strip().splitlines()[-1:] or ["no output"]
            status = f"failed ({last[0][:160]})"
        elif summary is None:
            status = "failed (no sheet summary)"
        else:
            built = [v for v in views if v.get("status") == "built"]
            status = (f"{len(built)} model(s)" if built else summary.get("status")
                      or ("no floor plan drawn to scale" if views else "no titled views"))
    return {"page": page + 1, "status": status, "views": views,
            "compare": (summary or {}).get("compare", []), "seconds": round(clock() - start, 1)}


def page_line(pages: Sequence[dict]) -> str:
    """One drawing's pages in one short line: its own status for one page; for more, the models and on
    which pages, then how many pages ended which way (a 10-page set printed ten statuses)."""
    if len(pages) == 1:
        return pages[0]["status"]
    built = [sum(v.get("status") == "built" for v in (p.get("views") or [])) for p in pages]
    with_models = [i + 1 for i, n in enumerate(built) if n]
    others = collections.Counter(re.sub(r"\s*\(.*\)$", "", p["status"]) for p, n in zip(pages, built) if not n)
    parts = []
    if with_models:
        parts.append(f"{sum(built)} model(s) on page{'s' if len(with_models) > 1 else ''} {', '.join(map(str, with_models))}")
    if others:
        parts.append(f"{len(pages)} pages: " + ", ".join(f"{n} {s}" for s, n in others.most_common()))
    return "; ".join(parts)


def _write_json(path: str, data) -> None:
    """Written whole or not at all: a run stopped mid-write leaves the last good file."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1)
    os.replace(tmp, path)


def _signature(path: str) -> List[int]:
    st = os.stat(path)
    return [st.st_size, int(st.st_mtime)]


def build_drawings(drawings: Sequence[Tuple[str, str]], out_root: str, settings: Settings, *,
                   log: Callable[[str], None] = print, clock: Callable[[], float] = time.monotonic,
                   page_builder=build_page) -> dict:
    """``drawings``: (absolute path, name relative to the run's folder). Each PDF's pages (up to
    ``settings.max_pages``) -> ``out_root/<the drawing's sub-folder>/``. Returns the summary also
    written to ``out_root/3d_summary.json`` and ``.csv``."""
    os.makedirs(out_root, exist_ok=True)
    done_path = os.path.join(out_root, DONE_FILE)
    done: Dict[str, dict] = {}
    if os.path.isfile(done_path):
        try:
            with open(done_path, encoding="utf-8") as fh:
                done = json.load(fh)
        except (OSError, ValueError):
            done = {}
    start, budget = clock(), settings.max_minutes_per_run * 60
    # the levels the drawings print, before any floor is built (learning/46); a failure only costs the heights
    try:
        from model3d import levels as levels_mod
        lv = levels_mod.update(os.path.join(out_root, LEVELS_FILE),
                               [p for p, _ in drawings if p.lower().endswith(".pdf") and os.path.isfile(p)])
        settings = replace(settings, levels_file=os.path.join(out_root, LEVELS_FILE))
        if lv["levels"]:
            log("3D: levels printed: " + ", ".join(f"{k} {v['printed']}" for k, v in lv["levels"].items()))
    except Exception as exc:  # noqa: BLE001
        log(f"3D: level marks not read ({type(exc).__name__}: {exc})")
    n = len(drawings)
    log(f"3D: {n} drawing(s) to look at for floor plans -> {out_root}")
    todo = []
    for i, (path, name) in enumerate(drawings, 1):
        if not path.lower().endswith(".pdf"):
            done[name] = {"sig": None, "pages": [{"page": 1, "status": "not a PDF", "views": []}]}
            continue
        try:
            sig = _signature(path)
        except OSError:
            continue
        prev = done.get(name)
        if prev and prev.get("sig") == sig and not any(p["status"].startswith(("stopped", "failed"))
                                                        for p in prev["pages"]):
            continue  # built in an earlier run, unchanged
        todo.append((i, path, name, sig))
    lock = threading.Lock()
    state = {"built": 0, "left": 0}

    def one(i, path, name, sig):
        sub = os.path.dirname(name.replace("\\", "/"))
        out_dir = os.path.join(out_root, *sub.split("/")) if sub else out_root
        pages = [page_builder(path, p, out_dir, settings, name, log=log, clock=clock)
                 for p in range(max(1, min(page_count(path), settings.max_pages)))]
        models = [v["folder"] for p in pages for v in p["views"] if v.get("status") == "built"]
        with lock:
            done[name] = {"sig": sig, "pages": pages, "sub": sub}
            state["built"] += len(models)
            log(f"  3D [{i}/{n}] {os.path.basename(name)}: {page_line(pages)}" + (f" -> {', '.join(models)}" if models else ""))
            _write_json(done_path, done)

    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    with ThreadPoolExecutor(max_workers=max(1, settings.workers)) as pool:
        running = set()
        for k, job in enumerate(todo):
            while len(running) >= max(1, settings.workers):  # a free place first, then the clock
                finished, running = wait(running, return_when=FIRST_COMPLETED)
                for fut in finished:
                    fut.result()
            if clock() - start > budget:  # the run's time is used: the rest is the next run's
                state["left"] = len(todo) - k
                log(f"3D: this run's {settings.max_minutes_per_run:g} min are used; {state['left']} drawing(s) left for the next run")
                break
            running.add(pool.submit(one, *job))
        for fut in running:
            fut.result()
    # a view printed reduced takes its scale from the same view reissued full size: the reissues' factor for its
    # page size goes in the levels file, and the drawings built on their labels are built again (learning/49)
    if settings.levels_file and not state["left"]:
        try:
            from model3d import twins
            tw = twins.apply(out_root, settings.levels_file)
            again = {os.path.basename(t["pdf"]).lower() for t in tw["rebuild"]}
            redo = [(i, path, name, _signature(path)) for i, (path, name) in enumerate(drawings, 1)
                    if os.path.basename(path).lower() in again and os.path.isfile(path)]
            for job in redo:
                one(*job)
            if redo:
                log(f"3D: {len(redo)} drawing(s) built again at the scale of the same views reissued full size")
        except Exception as exc:  # noqa: BLE001 - the models stand on their labels
            log(f"3D: reissued views not matched ({type(exc).__name__}: {exc})")
        # a floor drawn off its scale, its grid lines fitting another floor's only stretched: corrected when sure
        try:
            from model3d import floor_scale
            fs = floor_scale.apply(out_root, settings.levels_file)
            again = {os.path.basename(t["pdf"]).lower() for t in fs["rebuild"]}
            redo = [(i, path, name, _signature(path)) for i, (path, name) in enumerate(drawings, 1)
                    if os.path.basename(path).lower() in again and os.path.isfile(path)]
            for job in redo:
                one(*job)
            if redo:
                log(f"3D: {len(redo)} drawing(s) built again at the scale the building's grid on another floor gives")
        except Exception as exc:  # noqa: BLE001 - the models stand as built
            log(f"3D: building grid scales not checked ({type(exc).__name__}: {exc})")
    built_now, left = state["built"], state["left"]
    summary = write_summary(out_root, done, settings)
    if settings.stack:  # each building's floors in out_root/stacked_3d; the floors' folders are only read
        try:
            from model3d.stack import stack_root
            summary["stacked"] = stack_root(out_root, log=lambda m: log("3D: " + m))["stacked"]
        except Exception as exc:  # noqa: BLE001 - the floors stand on their own
            log(f"3D: floors not stacked ({type(exc).__name__}: {exc})")
    summary.update({"built_this_run": built_now, "left_for_next_run": left})
    log(f"3D: {built_now} model(s) built in this run, {summary['models']} in all"
        + (f"; {left} drawing(s) left for the next run" if left else ""))
    return summary


def write_summary(out_root: str, done: Dict[str, dict], settings: Settings) -> dict:
    """``3d_summary.csv``: one row per view found (or per page with none), with its model folder."""
    rows = []
    for name, rec in sorted(done.items()):
        sub = rec.get("sub", "")
        for p in rec.get("pages", []):
            views = p.get("views") or []
            if not views:
                rows.append({"drawing": name, "page": p.get("page", 1), "view": "", "kind": "", "scale": "",
                             "status": p.get("status", ""), "model": "", "quality": "", "doors": "", "rooms": ""})
            for v in views:
                res = v.get("result") or {}
                folder = v.get("folder") or ""
                rows.append({"drawing": name, "page": p.get("page", 1), "view": v.get("title", ""),
                             "kind": v.get("kind", ""), "scale": v.get("scale_text", ""), "status": v.get("status", ""),
                             "model": "/".join(x for x in (sub, folder) if x) if folder else "",
                             "quality": (res.get("quality") or {}).get("grade", ""),
                             "doors": (res.get("doors") or {}).get("count", ""),
                             "rooms": (res.get("rooms") or {}).get("count", "")})
    fields = ["drawing", "page", "view", "kind", "scale", "status", "model", "quality", "doors", "rooms"]
    with open(os.path.join(out_root, "3d_summary.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    summary = {"drawings": len(done), "models": sum(1 for r in rows if r["model"]), "settings": asdict(settings),
               "views": rows}
    with open(os.path.join(out_root, "3d_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    try:
        summary["rooms_workbook"] = write_rooms_workbook(out_root, rows)
    except Exception as exc:  # noqa: BLE001 - the models and the summary stand
        summary["rooms_workbook"] = f"not written ({type(exc).__name__}: {exc})"
    return summary


ROOM_COLUMNS = ["Drawing", "Floor", "View", "Room number", "Room name", "Net area m2 (measured)", "Perimeter m",
                "Ceiling height m", "Pressure (as printed)", "Scale", "Model grade", "Model folder"]
DOOR_COLUMNS = ["Drawing", "Floor", "Door", "Width mm", "Swings into", "Other side", "In a fire separation",
                "How its swing was found", "Model folder"]
ROOMS_README = [
    ("What this is", "Every room and door the 2D -> 3D models of this run found, one row each (edde-agentic-vision-api "
                     "model3d; learning/45)."),
    ("Room number, Room name", "As printed in the room's tag on the drawing; blank where the drawing prints none "
                               "inside the room."),
    ("Net area, perimeter", "Both measured on the drawing at its scale, inside the walls: not surveyed. The scale is the "
                            "printed one, checked against the view's dimensions where it has some (see Model grade)."),
    ("Floor", "Read from the view's title (LEVEL 3 FLOOR PLAN -> Level 3); blank when the title names none."),
    ("Model grade", "High: scale and walls confirmed. Medium: something only printed or guessed (the model's "
                    "report.json says what). Low: a check failed; do not use its sizes."),
    ("COBie", "The Rooms sheet maps onto COBie's Space sheet: Room number -> Name, Room name -> Description, "
              "Floor -> FloorName, Net area -> NetArea. Each model's model.ifc holds the same rooms as IfcSpace."),
]


def write_rooms_workbook(out_root: str, rows: Sequence[dict]) -> str:
    """``3d_rooms.xlsx`` in ``out_root``: the Rooms and Doors of every model listed in ``rows`` (``write_summary``'s),
    from each model's ``rooms.csv`` / ``doors.csv`` / ``report.json``, and a Read me. Returns its path."""
    import openpyxl
    from openpyxl.styles import Font

    from model3d.ifc_export import storey_from_title
    wb = openpyxl.Workbook()
    rooms_ws, doors_ws = wb.active, wb.create_sheet("Doors")
    rooms_ws.title = "Rooms"
    rooms_ws.append(ROOM_COLUMNS)
    doors_ws.append(DOOR_COLUMNS)
    for r in rows:
        if not r.get("model"):
            continue
        d3 = os.path.join(out_root, *r["model"].split("/"), "3d")
        try:
            with open(os.path.join(d3, "report.json"), encoding="utf-8") as fh:
                rep = json.load(fh)
        except OSError:
            continue
        floor = storey_from_title(r.get("view") or "")
        scale = r.get("scale") or ""
        grade = (rep.get("quality") or {}).get("grade", "")
        height = (rep.get("heights") or {}).get("wall_m")
        for name, ws, build in (("rooms.csv", rooms_ws, lambda x: [
                r["drawing"], floor, r.get("view", ""), x.get("number", ""), x.get("name", ""),
                float(x["area_m2"]) if x.get("area_m2") else None,
                float(x["perimeter_m"]) if x.get("perimeter_m") else None, height, x.get("pressure", ""),
                scale, grade, r["model"]]),
                                ("doors.csv", doors_ws, lambda x: [
                r["drawing"], floor, x.get("door", ""), int(x["width_mm"]) if x.get("width_mm") else None,
                x.get("swings_into", ""), x.get("other_side", ""), x.get("fire_separation", ""),
                x.get("how_found", ""), r["model"]])):
            path = os.path.join(d3, name)
            if os.path.exists(path):
                with open(path, encoding="utf-8", newline="") as fh:
                    for x in csv.DictReader(fh):
                        ws.append(build(x))
    readme = wb.create_sheet("Read me")
    for row in ROOMS_README:
        readme.append(list(row))
    for ws in (rooms_ws, doors_ws):
        for c in ws[1]:
            c.font = Font(bold=True)
        ws.freeze_panes = "A2"
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(48, max(10, max(len(str(c.value or "")) for c in col) + 2))
    readme.column_dimensions["A"].width, readme.column_dimensions["B"].width = 24, 110
    path = os.path.join(out_root, "3d_rooms.xlsx")
    wb.save(path)
    return path


def output_root(settings: Settings, default: str, run_name: str) -> str:
    """Where a run's models go: ``output_dir/<run_name>`` when set (relative to this folder), else
    ``default``."""
    if not settings.output_dir:
        return default
    base = settings.output_dir if os.path.isabs(settings.output_dir) else os.path.join(VISION_ROOT, settings.output_dir)
    return os.path.join(base, run_name)


def main(argv=None) -> int:
    """The same by hand, for a job: every PDF under the folders (or the PDFs) given -> ``--out``.

        vedde-agentic\\Scripts\\python.exe model3d\\pipeline.py SO-20260400 --out runs\\SO-20260400-3d

    Stopped or run again, it carries on: a drawing built before (same size and date) is not built again."""
    import argparse
    ap = argparse.ArgumentParser(description="2D -> 3D for every PDF under the folders given")
    ap.add_argument("paths", nargs="+", help="folders (searched with their sub-folders) or PDFs")
    ap.add_argument("--out", required=True, help="where the models and 3d_summary.csv go")
    ap.add_argument("--config", default=os.path.join(VISION_ROOT, "config.ini"),
                    help="[MODEL3D] limits from this file (its enabled switch is not needed here)")
    ap.add_argument("--no-preview", action="store_true")
    ap.add_argument("--workers", type=int, default=0, help="drawings built side by side (default: [MODEL3D] workers)")
    args = ap.parse_args(argv)
    settings = read_settings(args.config)
    settings.enabled = True
    settings.max_minutes_per_run = float("inf")  # by hand there is no wave to finish
    if args.no_preview:
        settings.preview = False
    if args.workers:
        settings.workers = args.workers
    drawings = []
    for p in args.paths:
        if os.path.isdir(p):
            for root, dirs, files in os.walk(p):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for f in sorted(files):
                    if f.lower().endswith(".pdf"):
                        full = os.path.join(root, f)
                        drawings.append((os.path.abspath(full), os.path.relpath(full, p).replace(os.sep, "/")))
        elif p.lower().endswith(".pdf"):
            drawings.append((os.path.abspath(p), os.path.basename(p)))
    build_drawings(drawings, args.out, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
