"""extract/job_arbitrate.py: which sheets of a job a third (terra) read settles, and what it replaces (no Azure)."""

import os
import sys

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if VISION not in sys.path:
    sys.path.insert(0, VISION)

from extract.job_arbitrate import disputed_groups, merge, title_differs, title_is_owner  # noqa: E402


def _row(**kw):
    base = {"Document #": "M-1", "Description": "LEVEL 2 PLAN", "Creation Date": "1991-04-01",
            "Revision Number": "A", "Revision Date": "1991-05-01", "Project": "91035 - RENOVATIONS LEVEL 2",
            "Site": "General Campus"}
    base.update(kw)
    return base


def test_punctuation_and_wording_noise_is_no_dispute():
    a = _row(**{"Document #": "OE-1741 SHT. 1", "Description": "Overhead argmt. Elevator no.: 1 & 2."})
    b = _row(**{"Document #": "OE-1741-SHT.1", "Description": "Overhead armgt. Elevator no. 1 & 2"})
    assert disputed_groups(a, b) == []
    # the project's name is the prompt's to settle, its number is a read
    assert disputed_groups(_row(), _row(Project="91035 - OTTAWA GENERAL HOSPITAL RENOVATIONS LEVEL 2")) == []
    assert disputed_groups(_row(), _row(Project="91036 - RENOVATIONS LEVEL 2")) == ["project"]


def test_real_differences_are_disputes():
    b = _row(**{"Document #": "None Assigned", "Description": "CONTROL SYSTEM No 8", "Revision Date": "0000-00-00",
                "Site": "Civic Campus"})
    a = _row(Description="OTTAWA GENERAL HOSPITAL")
    assert disputed_groups(a, b) == ["document", "title", "revision", "site"]
    assert title_differs("SECOND FLOOR PLAN", "")
    assert not title_differs("", "None Assigned")


def test_a_title_that_is_the_owner_name_is_a_dispute_even_when_both_reads_agree():
    ans = {"title": "OTTAWA GENERAL HOSPITAL", "project_name": "OTTAWA GENERAL HOSPITAL", "client": None}
    assert title_is_owner(ans)
    assert disputed_groups(_row(Description="OTTAWA GENERAL HOSPITAL"), _row(Description="OTTAWA GENERAL HOSPITAL"),
                           ans) == ["title"]
    assert not title_is_owner({"title": "OTTAWA GENERAL HOSPITAL LEVEL 9 COL 1-7 D-G",
                               "project_name": "OTTAWA GENERAL HOSPITAL"})
    assert not title_is_owner({"title": "SITE PLAN", "project_name": "SITE WORK & SERVICES"})


def test_only_the_disputed_groups_are_replaced():
    base = {"document_number": "M-1", "title": "OTTAWA GENERAL HOSPITAL", "revision_number": "A",
            "revision_date_iso": "1991-05-01", "site": "Civic Campus", "client": None}
    other = {"document_number": "M-7", "title": "CONTROL SYSTEM No 8", "revision_number": "B",
             "revision_date_iso": None, "site": "OTTAWA GENERAL HOSPITAL", "client": "OTTAWA GENERAL HOSPITAL"}
    out = merge(base, other, ["title", "site"])
    assert out["title"] == "CONTROL SYSTEM No 8" and out["site"] == "OTTAWA GENERAL HOSPITAL"
    assert out["document_number"] == "M-1" and out["revision_number"] == "A"
    assert merge(base, None, ["title"]) == base


def test_a_group_the_third_read_left_blank_keeps_the_base():
    base = {"revision_number": "R", "revision_date_iso": "1978-07-08", "revision_name": None,
            "revision_date_printed": "JULY 8/78", "revision_status": None, "document_number": "DE-1741-SHT-21"}
    other = {"revision_number": None, "revision_date_iso": None, "revision_name": None, "revision_date_printed": None,
             "revision_status": None, "document_number": None}
    assert merge(base, other, ["revision", "document"]) == base
    other["revision_number"] = "S"
    assert merge(base, other, ["revision"])["revision_number"] == "S"
    assert merge(base, other, ["revision"])["revision_date_iso"] is None  # the row moves together
