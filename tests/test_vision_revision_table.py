"""The text layer's revision table (extract/revision_table.py) and the cleaner rules that use it (learning/34)."""

import datetime

import fitz
import pytest

from extract import revision_table as rt
from extract.clean import clean_answer, part_of_project_title, printed_only_with_time, revision_from_table


def _sheet(rows, rotation=0, x=2300, y0=900, step=14, notes=True):
    """A 36 x 24 in page with a revision table (one text line per cell, as CAD exports them) at ``x``, rows top
    to bottom; each row is ``(mark or None, date, description, by)``."""
    doc = fitz.open()
    page = doc.new_page(width=2592, height=1728)
    for i, (mark, date, desc, by) in enumerate(rows):
        yy = y0 + i * step
        if mark is not None:
            page.insert_text(fitz.Point(x, yy), mark, fontsize=7)
        page.insert_text(fitz.Point(x + 18, yy), date, fontsize=7)
        page.insert_text(fitz.Point(x + 70, yy), desc, fontsize=7)
        if by:
            page.insert_text(fitz.Point(x + 200, yy), by, fontsize=7)
    if notes:
        page.insert_textbox(fitz.Rect(100, 100, 900, 600), "GENERAL NOTES: VERIFY ALL DIMENSIONS ON SITE. "
                            "DO NOT SCALE THE DRAWINGS. ISSUED 2021-01-01 FOR REFERENCE ONLY.", fontsize=7)
    if rotation:
        page.set_rotation(rotation)
    return doc


MATTER = [("11", "2024.04.17", "DESIGN SIGN OFF", "JD"), ("13", "2024.05.15", "COSTING 90%", "JD"),
          ("14", "2024.06.21", "CLIENT REVIEW", "JD"), ("15", "2024.07.31", "TENDER", "JD"),
          ("16", "2024.09.19", "PERMIT", "JD"), ("17", "2024.10.08", "CONSTRUCTION", "JD")]
CHORLEY = [(None, "2025.04.10", "AS-BUILT BY: ARCON ELECTRIC LTD.", None),
           ("3.", "2024.10.15", "ISSUED FOR CONSTRUCTION", "C&B"),
           ("2.", "2024.09.09", "AS PER ADDENDUM 1", "C&B"), ("1.", "2024.07.23", "TENDER", "C&B")]


@pytest.mark.parametrize("rotation", [0, 180])
def test_reads_a_numbered_table_on_an_upright_and_a_rotated_page(rotation):
    table = rt.read(_sheet(MATTER, rotation=rotation)[0])
    assert table is not None and len(table.rows) == 6 and rt.fully_numbered(table)
    newest = table.newest
    assert (newest.mark, newest.date, newest.name) == ("17", datetime.date(2024, 10, 8), "CONSTRUCTION")


def test_an_unnumbered_line_added_on_top():
    table = rt.read(_sheet(CHORLEY)[0])
    assert table is not None and rt.added_on_top(table) and not rt.fully_numbered(table)
    assert table.newest.mark is None and table.newest.name == "AS-BUILT BY: ARCON ELECTRIC LTD."
    assert [r.mark for r in table.numbered] == ["3", "2", "1"]


def test_a_date_glued_to_the_description_is_split():
    rows = [("2.", "2024.09.09", "AS PER ADDENDUM 1", None), ("3.", "2024.10.15", "ISSUED FOR CONSTRUCTION", None)]
    doc = fitz.open()
    page = doc.new_page(width=2592, height=1728)
    for i, (mark, date, desc, _) in enumerate(rows):
        page.insert_text(fitz.Point(2300, 900 + 14 * i), mark, fontsize=7)
        page.insert_text(fitz.Point(2318, 900 + 14 * i), date + desc, fontsize=7)   # no space after the date
    table = rt.read(page)
    assert table is not None and table.newest.mark == "3" and table.newest.name == "ISSUED FOR CONSTRUCTION"


def test_no_table_from_a_lone_date_or_two_tables():
    assert rt.read(_sheet([("1", "2024.07.23", "TENDER", None)])[0]) is None
    doc = _sheet(MATTER[:3])
    page = doc[0]
    for i, (m, d, n, _) in enumerate(MATTER[3:]):
        page.insert_text(fitz.Point(300, 1500 + 14 * i), m, fontsize=7)
        page.insert_text(fitz.Point(318, 1500 + 14 * i), d, fontsize=7)
        page.insert_text(fitz.Point(370, 1500 + 14 * i), n, fontsize=7)
    assert rt.read(page) is None                                  # two tables on one page: no answer


def test_ambiguous_day_and_month_give_no_table():
    rows = [("1", "05/06/23", "TENDER", None), ("2", "07/06/23", "CONSTRUCTION", None)]
    # 05/06 and 07/06 run upward both day first and month first, and the newest is a different day each way
    assert rt.read(_sheet(rows)[0]) is None


def _table(rows):
    return rt.Table(tuple(rt.Row(m, d, datetime.date.fromisoformat(i), n) for m, d, i, n in rows), "ymd")


FULL = _table([("1", "2024.07.23", "2024-07-23", "TENDER"), ("2", "2024.10.15", "2024-10-15", "IFC"),
               ("3", "2025.01.10", "2025-01-10", "AS-BUILT")])
ADDED = _table([(None, "2025.04.10", "2025-04-10", "AS-BUILT BY: ARCON"), ("3", "2024.10.15", "2024-10-15", "IFC"),
                ("2", "2024.09.09", "2024-09-09", "ADDENDUM 1"), ("1", "2024.07.23", "2024-07-23", "TENDER")])
LOOSE = _table([(None, "2024.07.23", "2024-07-23", "TENDER"), ("2", "2024.10.15", "2024-10-15", "IFC"),
                (None, "2025.04.10", "2025-04-10", "AS-BUILT")])


def test_rules_on_a_fully_numbered_table():
    rule, ch = revision_from_table({}, FULL)                                       # nothing read
    assert rule == "table_newest_row" and ch["revision_number"] == "3" and ch["revision_date_iso"] == "2025-01-10"
    rule, ch = revision_from_table({"revision_number": "3"}, FULL)                 # the mark without its date
    assert rule == "table_newest_row_date" and ch["revision_date_iso"] == "2025-01-10" and ch["revision_name"] == "AS-BUILT"
    # a reading the table agrees with, or an older numbered row read on a fully numbered table: left alone
    assert revision_from_table({"revision_number": "3", "revision_date_iso": "2025-01-10"}, FULL) is None
    assert revision_from_table({"revision_number": "2", "revision_date_iso": "2024-10-15"}, FULL) is None


def test_rules_on_a_line_added_on_top():
    rule, ch = revision_from_table({}, ADDED)
    assert rule == "table_newest_row" and ch["revision_number"] is None and ch["revision_date_iso"] == "2025-04-10"
    rule, ch = revision_from_table({"revision_number": "2", "revision_date_iso": "2025-04-10"}, ADDED)
    assert rule == "mark_of_another_row" and ch == {"revision_number": None}
    rule, ch = revision_from_table({"revision_number": "3", "revision_date_iso": "2024-10-15"}, ADDED)
    assert rule == "newer_unnumbered_row" and ch["revision_number"] is None and ch["revision_name"] == "AS-BUILT BY: ARCON"
    # a mark no row carries (CN Tower's 15 on its own AS-BUILT row, its mark not in the text layer): kept
    assert revision_from_table({"revision_number": "15", "revision_date_iso": "2025-04-10"}, ADDED) is None


def test_no_rule_on_a_table_with_unnumbered_rows_inside():
    assert revision_from_table({}, LOOSE) is None
    assert revision_from_table({}, None) is None


def test_clean_answer_fills_the_revision_from_the_table():
    text = "11 2024.04.17 DESIGN SIGN OFF\n17 2024.10.08 CONSTRUCTION\nAG101"
    table = _table([("11", "2024.04.17", "2024-04-17", "DESIGN SIGN OFF"), ("16", "2024.09.19", "2024-09-19", "PERMIT"),
                    ("17", "2024.10.08", "2024-10-08", "CONSTRUCTION")])
    out = clean_answer({"document_number": "AG101", "title": "GENERAL NOTES"},
                       {"has_text": True, "document_number": "printed"}, text, revision_table=table)
    v = out.values
    assert (v["revision_number"], v["revision_date_iso"], v["revision_name"]) == ("17", "2024-10-08", "CONSTRUCTION")
    assert any("table_newest_row" in n for n in out.notes)
    # a partial text layer proves nothing: no rule
    out = clean_answer({"document_number": "AG101"}, {"has_text": True, "text_incomplete": True}, text,
                       revision_table=table)
    assert out.values["revision_number"] is None


def test_plot_stamp_is_no_issue_date():
    text = "DATE:\n2024-10-08 2:51:15 PM\n17 2024.10.08 CONSTRUCTION"
    assert printed_only_with_time("2024-10-08", text)
    assert not printed_only_with_time("2024.10.08", text)
    assert not printed_only_with_time("2024-10-08", text + "\nISSUE DATE 2024-10-08")
    out = clean_answer({"issue_date_printed": "2024-10-08 2:51:15 PM", "issue_date_iso": "2024-10-08"},
                       {"has_text": True}, text)
    assert out.values["issue_date_iso"] is None and out.values["issue_date_printed"] is None


def test_document_number_from_the_project_title_is_blanked():
    assert part_of_project_title("A1-938", "LHSC VH LRCP ETHOS A1-938 INTERIOR RENOVATION")
    assert not part_of_project_title("A1-93", "LHSC VH LRCP ETHOS A1-938 INTERIOR RENOVATION")
    assert not part_of_project_title("AG101", "LHSC VH LRCP ETHOS A1-938 INTERIOR RENOVATION")
    out = clean_answer({"document_number": "A1-938", "project_name": "ETHOS A1-938 INTERIOR RENOVATION"},
                       {"has_text": False}, "")
    assert out.values["document_number"] is None
