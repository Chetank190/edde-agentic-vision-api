"""model3d/pipeline.py: 2D -> 3D for the drawings a run processes, switched on in config.ini [MODEL3D]."""
import json
import os
import sys

import pytest

from test_vision_model3d_detail import make_detail_sheet


def _ini(tmp_path, body):
    p = tmp_path / "config.ini"
    p.write_text(body, encoding="utf-8")
    return str(p)


def test_settings_are_off_unless_config_ini_switches_them_on(tmp_path):
    from model3d.pipeline import read_settings
    assert read_settings(None).enabled is False
    assert read_settings(str(tmp_path / "missing.ini")).enabled is False
    assert read_settings(_ini(tmp_path, "[PIPELINE_SETTINGS]\nazure_tier = F0\n")).enabled is False
    assert read_settings(_ini(tmp_path, "[MODEL3D]\nenabled = 0\n")).enabled is False


def test_settings_read_the_model3d_section(tmp_path):
    from model3d.pipeline import read_settings
    s = read_settings(_ini(tmp_path, "[MODEL3D]\nenabled = 1\nmax_seconds_per_page = 120\nmax_minutes_per_run = 5\n"
                                     "max_pages = 2\noutput_dir = models\npreview = 0\n"))
    assert (s.enabled, s.max_seconds_per_page, s.max_minutes_per_run, s.max_pages, s.output_dir, s.preview) == (
        True, 120, 5.0, 2, "models", False)
    bad = read_settings(_ini(tmp_path, "[MODEL3D]\nenabled = yes\nmax_seconds_per_page = soon\n"))
    assert bad.enabled is True and bad.max_seconds_per_page == 300  # a bad number keeps the default


def _fake_builder(calls, status="1 model(s)"):
    def build(path, page, out_dir, settings, name, log=print, clock=None):
        calls.append((os.path.basename(path), page, out_dir))
        return {"page": page + 1, "status": status, "views": [{"title": "PLAN", "kind": "floor_plan", "status": "built",
                                                                "folder": os.path.splitext(os.path.basename(path))[0] + "_view1_1-50",
                                                                "scale_text": "1:50", "result": {}}]}
    return build


def _pdf(path):
    import fitz
    os.makedirs(os.path.dirname(path), exist_ok=True)
    doc = fitz.open(); doc.new_page(); doc.save(path)
    return path


def test_each_drawing_is_built_once_and_again_when_it_changes(tmp_path):
    from model3d.pipeline import Settings, build_drawings
    a, b = _pdf(str(tmp_path / "in" / "A.pdf")), _pdf(str(tmp_path / "in" / "sub" / "B.pdf"))
    tif = str(tmp_path / "in" / "C.tif"); open(tif, "wb").write(b"II*")
    out, calls = str(tmp_path / "3d"), []
    drawings = [(a, "A.pdf"), (b, "sub/B.pdf"), (tif, "C.tif")]
    s = build_drawings(drawings, out, Settings(enabled=True), log=lambda m: None, page_builder=_fake_builder(calls))
    assert [c[:2] for c in calls] == [("A.pdf", 0), ("B.pdf", 0)]
    assert calls[1][2] == os.path.join(out, "sub")  # a drawing's models stay in its own sub-folder
    assert s["models"] == 2 and s["built_this_run"] == 2
    rows = open(os.path.join(out, "3d_summary.csv"), encoding="utf-8").read()
    assert "sub/B_view1_1-50" in rows and "C.tif" in rows and "not a PDF" in rows
    calls.clear()
    assert build_drawings(drawings, out, Settings(enabled=True), log=lambda m: None,
                          page_builder=_fake_builder(calls))["built_this_run"] == 0 and calls == []
    with open(a, "ab") as fh:  # the drawing changed: built again
        fh.write(b"\n% revised\n")
    build_drawings(drawings, out, Settings(enabled=True), log=lambda m: None, page_builder=_fake_builder(calls))
    assert [c[0] for c in calls] == ["A.pdf"]


def test_a_failed_page_is_tried_again_in_the_next_run(tmp_path):
    from model3d.pipeline import Settings, build_drawings
    a = _pdf(str(tmp_path / "in" / "A.pdf"))
    calls = []
    build_drawings([(a, "A.pdf")], str(tmp_path / "3d"), Settings(enabled=True), log=lambda m: None,
                   page_builder=_fake_builder(calls, status="stopped after 300 s"))
    build_drawings([(a, "A.pdf")], str(tmp_path / "3d"), Settings(enabled=True), log=lambda m: None,
                   page_builder=_fake_builder(calls))
    assert len(calls) == 2


def test_a_run_stops_starting_drawings_when_its_time_is_used(tmp_path):
    from model3d.pipeline import Settings, build_drawings
    paths = [(_pdf(str(tmp_path / "in" / f"{c}.pdf")), f"{c}.pdf") for c in "ABC"]
    now = [0.0]

    def builder(path, page, out_dir, settings, name, log=print, clock=None):
        now[0] += 400  # each page takes 400 s
        return {"page": 1, "status": "no floor plan drawn to scale", "views": []}
    lines = []
    s = build_drawings(paths, str(tmp_path / "3d"), Settings(enabled=True, max_minutes_per_run=10), log=lines.append,
                       clock=lambda: now[0], page_builder=builder)
    assert s["left_for_next_run"] == 1 and any("left for the next run" in m for m in lines)


def test_build_page_builds_a_floor_plan_in_its_own_process(tmp_path):
    from model3d.pipeline import Settings, build_page
    pdf = make_detail_sheet(str(tmp_path / "detail.pdf"))
    res = build_page(pdf, 0, str(tmp_path / "3d"), Settings(enabled=True, preview=False), "detail.pdf", log=lambda m: None)
    assert res["status"] == "1 model(s)"
    assert (tmp_path / "3d" / "detail_view1_1-50" / "3d" / "viewer.html").exists()
    assert [v["status"] for v in res["views"]][0] == "built"


def test_build_page_stops_a_page_that_runs_too_long_and_says_it_is_alive(tmp_path, monkeypatch):
    import model3d.pipeline as pl
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    monkeypatch.setattr(pl, "BUILD_SHEET", str(slow))
    monkeypatch.setattr(pl, "HEARTBEAT_S", 0.3)
    lines = []
    res = pl.build_page(_pdf(str(tmp_path / "A.pdf")), 0, str(tmp_path / "3d"),
                        pl.Settings(enabled=True, max_seconds_per_page=1), "A.pdf", log=lines.append)
    assert res["status"] == "stopped after 1 s"
    assert any(m.startswith("  3D: still building A.pdf") for m in lines)


def test_output_root_puts_each_run_in_its_own_folder_under_output_dir(tmp_path):
    from model3d.pipeline import VISION_ROOT, Settings, output_root
    assert output_root(Settings(), "default/3d", "Holy Angels") == "default/3d"
    assert output_root(Settings(output_dir=str(tmp_path)), "x", "Holy Angels") == os.path.join(str(tmp_path), "Holy Angels")
    assert output_root(Settings(output_dir="models"), "x", "R1") == os.path.join(VISION_ROOT, "models", "R1")


def test_run_extract_builds_3d_for_its_drawings_only_when_switched_on(tmp_path, monkeypatch):
    import model3d.pipeline as pl
    from extract import run_extract as rx
    a = _pdf(str(tmp_path / "in" / "A.pdf"))
    jobs = [(a, 0, "uhn", "A"), (a, 1, "uhn", "A")]  # two pages of one drawing: one build
    run_dir = str(tmp_path / "runs" / "20261221-extract")
    assert rx.build_3d_for_run(jobs, run_dir, _ini(tmp_path, "[MODEL3D]\nenabled = 0\n")) is None
    assert not os.path.exists(os.path.join(run_dir, "3d"))
    seen = {}
    monkeypatch.setattr(pl, "build_drawings", lambda drawings, out, settings, **kw: seen.update(d=drawings, out=out) or {"models": 0})
    rx.build_3d_for_run(jobs, run_dir, _ini(tmp_path, "[MODEL3D]\nenabled = 1\n"))
    assert seen == {"d": [(a, "A.pdf")], "out": os.path.join(run_dir, "3d")}


def test_pipeline_command_builds_a_whole_folder_and_resumes(tmp_path, capsys):
    # the next 2D -> 3D job by hand: model3d/pipeline.py <job folder> --out <dir>
    from model3d.pipeline import main
    job = tmp_path / "SO-1"
    (job / "Arch").mkdir(parents=True)
    make_detail_sheet(str(job / "Arch" / "detail.pdf"))
    out = tmp_path / "out"
    assert main([str(job), "--out", str(out), "--no-preview"]) == 0
    assert (out / "Arch" / "detail_view1_1-50" / "3d" / "viewer.html").exists()
    assert "Arch/detail.pdf" in (out / "3d_summary.csv").read_text(encoding="utf-8")
    assert main([str(job), "--out", str(out)]) == 0
    assert "0 model(s) built in this run, 1 in all" in capsys.readouterr().out



def test_a_drawings_pages_are_summed_up_in_one_short_line():
    # a 10-page set printed ten statuses in one line of the log and the summary
    from model3d.pipeline import page_line
    pages = [{"status": "no titled views found", "views": []}] * 8 + [
        {"status": "not a vector PDF (scans and flattened PDFs are out of scope)", "views": []},
        {"status": "2 model(s)", "views": [{"status": "built"}, {"status": "built"}]}]
    assert page_line(pages) == "2 model(s) on page 10; 10 pages: 8 no titled views found, 1 not a vector PDF"
    assert page_line([{"status": "no titled views found", "views": []}]) == "no titled views found"


def test_drawings_are_built_side_by_side_with_workers(tmp_path):
    import threading
    from model3d.pipeline import Settings, build_drawings
    paths = [(_pdf(str(tmp_path / "in" / f"{c}.pdf")), f"{c}.pdf") for c in "ABCD"]
    seen, lock = set(), threading.Lock()

    def builder(path, page, out_dir, settings, name, log=print, clock=None):
        with lock:
            seen.add(threading.get_ident())
        import time; time.sleep(0.3)
        return {"page": 1, "status": "1 model(s)", "views": [{"status": "built", "folder": name[0] + "_view1_1-50"}]}
    s = build_drawings(paths, str(tmp_path / "3d"), Settings(enabled=True, workers=2), log=lambda m: None, page_builder=builder)
    assert s["built_this_run"] == 4 and len(seen) == 2
    assert json.load(open(tmp_path / "3d" / "3d_done.json", encoding="utf-8")).keys() == {"A.pdf", "B.pdf", "C.pdf", "D.pdf"}


def test_run_extract_keeps_two_drawings_of_the_same_name_apart(tmp_path, monkeypatch):
    import model3d.pipeline as pl
    from extract import run_extract as rx
    a = _pdf(str(tmp_path / "job1" / "A-101.pdf")); b = _pdf(str(tmp_path / "job2" / "A-101.pdf"))
    seen = {}
    monkeypatch.setattr(pl, "build_drawings", lambda drawings, out, settings, **kw: seen.update(d=drawings) or {"models": 0})
    rx.build_3d_for_run([(a, 0, "x", "A-101"), (b, 0, "x", "A-101")], str(tmp_path / "run"), _ini(tmp_path, "[MODEL3D]\nenabled = 1\n"))
    assert [n for _, n in seen["d"]] == ["job1/A-101.pdf", "job2/A-101.pdf"]


def test_run_extract_can_force_3d_on_for_one_run(tmp_path, monkeypatch):
    import model3d.pipeline as pl
    from extract import run_extract as rx
    a = _pdf(str(tmp_path / "in" / "A.pdf"))
    seen = {}
    monkeypatch.setattr(pl, "build_drawings", lambda drawings, out, settings, **kw: seen.update(on=settings.enabled) or {"models": 0})
    rx.build_3d_for_run([(a, 0, "x", "A")], str(tmp_path / "run"), _ini(tmp_path, "[MODEL3D]\nenabled = 0\n"), force=True)
    assert seen == {"on": True}


def test_a_run_lists_every_models_rooms_and_doors_in_one_workbook(tmp_path):
    # 2026-12-22 (learning/45): a facility manager's room list, shaped like COBie's Space sheet (floor, number,
    # name, net area) with the doors beside it; every area measured on the drawing, and the workbook says so
    import openpyxl
    from model3d.pipeline import main
    from test_vision_model3d_detail import make_rooms_sheet
    job = tmp_path / "SO-1"
    (job / "Arch").mkdir(parents=True)
    make_rooms_sheet(str(job / "Arch" / "rooms.pdf"))
    out = tmp_path / "out"
    assert main([str(job), "--out", str(out), "--no-preview"]) == 0
    wb = openpyxl.load_workbook(str(out / "3d_rooms.xlsx"))
    assert wb.sheetnames == ["Rooms", "Doors", "Read me"]
    rows = list(wb["Rooms"].values)
    head = rows[0]
    assert head[:6] == ("Drawing", "Floor", "View", "Room number", "Room name", "Net area m2 (measured)")
    got = {(r[3], r[4]): r for r in rows[1:]}
    office = got[("2NU101", "OFFICE")]
    assert office[0] == "Arch/rooms.pdf" and office[1] == "Level 2" and office[5] > 0
    doors = list(wb["Doors"].values)
    assert doors[0][:4] == ("Drawing", "Floor", "Door", "Width mm") and len(doors) == 2
    notes = " ".join(str(c) for r in wb["Read me"].values for c in r if c)
    assert "measured on the drawing" in notes and "COBie" in notes


# --- floor heights and stacked floors in a run (learning/46) ---

def test_stacking_is_on_unless_config_turns_it_off(tmp_path):
    from model3d.pipeline import read_settings
    assert read_settings(_ini(tmp_path, "[MODEL3D]\nenabled = 1\n")).stack is True
    assert read_settings(_ini(tmp_path, "[MODEL3D]\nenabled = 1\nstack = 0\n")).stack is False


def test_a_run_reads_the_level_marks_before_it_builds_and_keeps_them(tmp_path):
    from test_model3d_levels import _section_sheet
    from model3d.pipeline import LEVELS_FILE, Settings, build_drawings
    (tmp_path / "in").mkdir()
    s1 = _section_sheet(str(tmp_path / "in" / "S-301.pdf"))
    s2 = _section_sheet(str(tmp_path / "in" / "S-302.pdf"))
    a = _pdf(str(tmp_path / "in" / "A.pdf"))
    seen = []

    def build(path, page, out_dir, settings, name, log=print, clock=None):
        seen.append(settings.levels_file)
        return {"page": page + 1, "status": "no titled views found", "views": []}
    out = str(tmp_path / "3d")
    s = build_drawings([(s1, "S-301.pdf"), (s2, "S-302.pdf"), (a, "A.pdf")], out, Settings(enabled=True),
                       log=lambda m: None, page_builder=build)
    data = json.load(open(os.path.join(out, LEVELS_FILE), encoding="utf-8"))
    assert list(data["levels"]) == ["Level 2", "Level 3", "Level 4"] and set(data["observations"]) == {"S-301", "S-302"}
    assert seen and all(p == os.path.join(out, LEVELS_FILE) for p in seen)  # every page is built knowing them
    assert s["stacked"] == []                                                # no floor built: nothing stacked
    # a later wave without the section sheets still knows the levels
    build_drawings([(a, "A2.pdf")], out, Settings(enabled=True), log=lambda m: None, page_builder=build)
    assert list(json.load(open(os.path.join(out, LEVELS_FILE), encoding="utf-8"))["levels"]) == ["Level 2", "Level 3", "Level 4"]


def test_build_page_hands_the_levels_to_build_sheet(tmp_path, monkeypatch):
    import subprocess
    from model3d import pipeline
    lv = tmp_path / "3d_levels.json"
    lv.write_text("{}", encoding="utf-8")
    got = {}

    class Done:
        returncode, stderr = 0, None

        def __init__(self, cmd, **kw):
            got["cmd"] = cmd

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def kill(self):
            pass

        def communicate(self, timeout=None):
            return b"", b""
    monkeypatch.setattr(subprocess, "Popen", Done)
    pipeline.build_page(str(tmp_path / "A.pdf"), 0, str(tmp_path), pipeline.Settings(levels_file=str(lv)), "A.pdf",
                        log=lambda m: None)
    assert got["cmd"][got["cmd"].index("--levels") + 1] == str(lv)


# --- views printed reduced take their reissues' scale (model3d/twins.py, learning/49) ---

def test_a_run_builds_again_the_drawings_their_reissues_correct(tmp_path, monkeypatch):
    from model3d import twins
    from model3d.pipeline import Settings, build_drawings
    (tmp_path / "in").mkdir()
    a, b = _pdf(str(tmp_path / "in" / "A-301.pdf")), _pdf(str(tmp_path / "in" / "A-201.pdf"))
    calls = []

    def build(path, page, out_dir, settings, name, log=print, clock=None):
        calls.append(os.path.basename(path))
        return {"page": page + 1, "status": "no titled views found", "views": []}
    seen = {}

    def fake_apply(root, levels_path, sheets=None):
        seen["levels"] = levels_path
        return {"observations": {}, "scale": None,
                "rebuild": [{"sheet": "A-301", "pdf": os.path.join(root, "A-301_view1_1-50", "2d", "A-301.pdf"),
                             "page": 0, "out_root": root, "folder": "", "view": "LEVEL 2 FLOOR PLAN"}]}
    monkeypatch.setattr(twins, "apply", fake_apply)
    out = str(tmp_path / "3d")
    build_drawings([(a, "A-301.pdf"), (b, "A-201.pdf")], out, Settings(enabled=True), log=lambda m: None,
                   page_builder=build)
    assert sorted(calls) == ["A-201.pdf", "A-301.pdf", "A-301.pdf"]       # the reduced one built twice
    assert seen["levels"].endswith("3d_levels.json")


def test_a_run_builds_again_the_drawings_the_buildings_grid_corrects(tmp_path, monkeypatch):
    from model3d import floor_scale, twins
    from model3d.pipeline import Settings, build_drawings
    (tmp_path / "in").mkdir()
    a, b = _pdf(str(tmp_path / "in" / "A-207.pdf")), _pdf(str(tmp_path / "in" / "A-203.pdf"))
    calls = []

    def build(path, page, out_dir, settings, name, log=print, clock=None):
        calls.append(os.path.basename(path))
        return {"page": page + 1, "status": "no titled views found", "views": []}
    monkeypatch.setattr(twins, "apply", lambda root, levels_path, sheets=None: {"observations": {}, "scale": None, "rebuild": []})
    monkeypatch.setattr(floor_scale, "apply", lambda root, levels_path, sheets=None: {
        "corrections": {}, "rebuild": [{"sheet": "A-207", "pdf": os.path.join(root, "x", "2d", "A-207.pdf"), "page": 0,
                                        "out_root": root, "folder": "", "view": "LEVEL 7 FLOOR PLAN"}]})
    build_drawings([(a, "A-207.pdf"), (b, "A-203.pdf")], str(tmp_path / "3d"), Settings(enabled=True), log=lambda m: None,
                   page_builder=build)
    assert sorted(calls) == ["A-203.pdf", "A-207.pdf", "A-207.pdf"]
