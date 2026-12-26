"""Two reads, a third where they disagree (extract/arbitrate.py)."""

from extract.arbitrate import GROUPS, disagreeing_groups, merge_answer, norm


def test_norm_ignores_case_space_and_blanks():
    assert norm("  a-101 \n") == norm("A-101") == "A-101"
    assert norm(None) == norm(float("nan")) == ""


def test_disagreeing_groups_by_cleaned_column():
    a = {"Document #": "A-101", "Description": "FLOOR PLAN", "Project": "21-15", "Creation Date": "2024-01-05",
         "Revision Number": "2", "Revision Date": "2024-03-01", "Revision Status": "Construction"}
    b = dict(a, **{"Description": "floor  plan", "Revision Date": "2024-03-02"})
    assert disagreeing_groups(a, b) == {"revision"}            # case / spaces are not a disagreement
    assert disagreeing_groups(a, dict(a, Project=None)) == {"project"}
    assert disagreeing_groups(a, b, groups=["document", "title"]) == set()
    assert set(GROUPS) == {"document", "title", "project", "issue_date", "revision"}


def test_merge_takes_the_third_read_for_the_disagreeing_groups_only():
    base = {"document_number": "A-101", "title": "PLAN", "revision_number": "1", "revision_date_iso": "2024-01-01",
            "revision_status": None, "site": "TGH"}
    third = {"document_number": "A-999", "title": "OTHER", "revision_number": "2", "revision_date_iso": "2024-02-02",
             "revision_status": "Construction", "revision_name": "IFC", "site": "TWH"}
    out = merge_answer(base, third, {"revision"})
    # the revision row moves as a whole; everything else stays the base's
    assert (out["revision_number"], out["revision_date_iso"], out["revision_status"], out["revision_name"]) == \
        ("2", "2024-02-02", "Construction", "IFC")
    assert (out["document_number"], out["title"], out["site"]) == ("A-101", "PLAN", "TGH")
    assert base["revision_number"] == "1"                     # the base dict is not changed
    assert merge_answer(base, None, {"revision"}) == base     # a failed re-read keeps the base
