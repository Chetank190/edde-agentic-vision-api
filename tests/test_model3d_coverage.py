"""The coverage run builds again the pages their reissues correct (model3d/coverage.py, learning/49)."""
import os


def test_pages_their_reissues_correct_are_built_again_and_their_rows_replaced(tmp_path, monkeypatch):
    from model3d import coverage, twins
    models = str(tmp_path / "models")
    tasks = [(0, "JOB-A", str(tmp_path / "A-301.pdf"), 0), (1, "JOB-A", str(tmp_path / "A-201.pdf"), 0),
             (2, "JOB-B", str(tmp_path / "B-101.pdf"), 0)]
    rows = [{"job": "JOB-A", "sheet": "A-301", "page": 1, "quality": "Low"},
            {"job": "JOB-A", "sheet": "A-201", "page": 1, "quality": "Medium"},
            {"job": "JOB-B", "sheet": "B-101", "page": 1, "quality": "High"}]
    asked = []

    def fake_apply(root, levels_path, sheets=None):
        asked.append((os.path.basename(levels_path), sorted(sheets)))
        out = os.path.join(root, "00000")
        hit = [{"sheet": "A-301", "pdf": os.path.join(out, "A-301_view1_1-96", "2d", "A-301.pdf"), "page": 0,
                "out_root": out, "folder": "", "view": "PARTIAL LEVEL 4 LIGHTING LAYOUT"}]
        return {"observations": {}, "scale": None, "rebuild": hit if "A-301" in sheets else []}
    monkeypatch.setattr(twins, "apply", fake_apply)
    monkeypatch.setattr(coverage, "run_page", lambda task, *a, **k: [{"job": task[1], "sheet": "A-301", "page": 1,
                                                                      "quality": "Medium", "again": True}])
    levels_files = {"JOB-A": str(tmp_path / "JOB-A.json"), "JOB-B": str(tmp_path / "JOB-B.json")}
    again = coverage.rebuild_reissued(tasks, rows, models, 60, levels_files)
    assert again == [0]
    assert asked == [("JOB-A.json", ["A-201", "A-301"]), ("JOB-B.json", ["B-101"])]   # each job its own sheets
    # A-301's row is replaced by its new build's; the others stay
    assert sorted((r["sheet"], r["quality"], bool(r.get("again"))) for r in rows) == [
        ("A-201", "Medium", False), ("A-301", "Medium", True), ("B-101", "High", False)]


def test_pages_the_buildings_grid_corrects_are_built_again(tmp_path, monkeypatch):
    from model3d import coverage, floor_scale
    models = str(tmp_path / "models")
    tasks = [(0, "JOB-A", str(tmp_path / "A-207.pdf"), 0), (1, "JOB-A", str(tmp_path / "A-203.pdf"), 0)]
    rows = [{"job": "JOB-A", "sheet": "A-207", "page": 1, "quality": "Medium"},
            {"job": "JOB-A", "sheet": "A-203", "page": 1, "quality": "Medium"}]

    def fake_apply(root, levels_path, sheets=None):
        out = os.path.join(root, "00000")
        return {"corrections": {}, "rebuild": [{"sheet": "A-207", "pdf": os.path.join(out, "A-207_view1_1-96", "2d", "A-207.pdf"),
                                                "page": 0, "out_root": out, "folder": "", "view": "LEVEL 7 FLOOR PLAN"}]}
    monkeypatch.setattr(floor_scale, "apply", fake_apply)
    monkeypatch.setattr(coverage, "run_page", lambda task, *a, **k: [{"job": task[1], "sheet": "A-207", "page": 1,
                                                                      "quality": "Medium", "again": True}])
    assert coverage.rebuild_by_grid(tasks, rows, models, 60, {"JOB-A": str(tmp_path / "JOB-A.json")}) == [0]
    assert sorted((r["sheet"], bool(r.get("again"))) for r in rows) == [("A-203", False), ("A-207", True)]
