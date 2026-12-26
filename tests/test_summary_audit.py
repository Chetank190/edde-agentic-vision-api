"""scripts/summary_audit.py: an LLM judge's audit of kept summaries (2026-12-22, learning/45)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "scripts"))


def test_the_judges_answer_is_read_and_odd_kinds_are_other():
    from summary_audit import parse_answer
    ans = json.dumps({"unsupported": [{"words": "serving the OR", "kind": "relation", "why": "not printed"},
                                      {"words": "patient rooms", "kind": "rooms?", "why": ""},
                                      {"words": "", "kind": "word"}]})
    assert parse_answer(ans) == [{"words": "serving the OR", "kind": "relation", "why": "not printed"},
                                 {"words": "patient rooms", "kind": "other", "why": ""}]
    assert parse_answer("not json") == [] and parse_answer('Here: {"unsupported": []}') == []


def test_one_judge_call_a_sheet_with_the_text_and_the_summary():
    from summary_audit import judge
    seen = {}

    class Client:
        def complete(self, messages, **kw):
            seen.update(kw, messages=messages)
            return {"content": '{"unsupported": [{"words": "new", "kind": "status", "why": "not printed"}]}',
                    "usage": {"cad": 0.0021}}
    found, cad = judge(Client(), "New power plan.", "POWER PLAN LEVEL 2")
    assert found == [{"words": "new", "kind": "status", "why": "not printed"}] and cad == 0.0021
    assert seen["json_answer"] is True and "POWER PLAN LEVEL 2" in seen["messages"][1]["content"]


def test_the_audit_book_counts_findings_by_kind(tmp_path):
    import openpyxl
    from summary_audit import write_book
    f = [{"uid": "A-1", "source": "ocr", "summary": "s", "words": "new", "kind": "status", "why": ""},
         {"uid": "A-1", "source": "ocr", "summary": "s", "words": "3 pumps", "kind": "count", "why": ""}]
    p = str(tmp_path / "audit.xlsx")
    write_book(p, f, [{"uid": "A-1"}, {"uid": "A-2"}], 0.01, {"seed": 1, "table": "t.csv", "deployment": "luna"})
    wb = openpyxl.load_workbook(p)
    rows = {r[0]: r for r in wb["By kind"].values}
    assert rows["status"][1] == 1 and rows["all"][1:] == (2, 1) and rows["audited"][1] == 2
