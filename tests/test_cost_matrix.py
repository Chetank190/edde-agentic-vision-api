"""scripts/cost_matrix.py: the per-drawing cost table (CAD) from the reads a run keeps (learning/42)."""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _reads(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def test_cost_table_counts_each_drawing_once_at_its_latest_read(tmp_path):
    from scripts.cost_matrix import cost_rows, summarize
    p = str(tmp_path / "jobA" / ".edde_vision" / "reads.jsonl")
    _reads(p, [{"rel": "A.pdf", "usage": {"cad": 0.10}, "escalated": True, "sheet_kind": {"kind": "scan"}, "seconds": 9},
               {"rel": "A.pdf", "usage": {"cad": 0.004}, "escalated": False, "sheet_kind": {"kind": "scan"}, "seconds": 8},
               {"rel": "B.pdf", "usage": {"cad": 0.002}, "escalated": False, "sheet_kind": "searchable", "seconds": 6},
               {"rel": "C.pdf", "usage": {"cad": 0.06}, "escalated": True, "sheet_kind": "searchable", "seconds": 12}])
    rows = cost_rows({"job A": p})
    assert len(rows) == 3  # A counted once, at its latest read
    s = summarize(rows)
    assert s["n"] == 3 and s["min"] == 0.002 and s["max"] == 0.06 and s["escalated"] == 1
    assert round(s["per_1000"], 2) == 22.0


def test_cost_matrix_command_prints_a_markdown_table(tmp_path):
    p = str(tmp_path / "jobA" / ".edde_vision" / "reads.jsonl")
    _reads(p, [{"rel": "B.pdf", "usage": {"cad": 0.002}, "escalated": False, "sheet_kind": "searchable", "seconds": 6}])
    out = subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "cost_matrix.py"), str(tmp_path / "jobA")],
                         capture_output=True, text=True, cwd=ROOT).stdout
    assert "| Group | Drawings | Mean | Median | Min | 90 % under | Max | Per 1,000 (mean) | To Terra |" in out
    assert "| jobA | 1 | 0.0020 |" in out
