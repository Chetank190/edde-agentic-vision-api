"""Extract cascade routing and org prompt block."""

from types import SimpleNamespace

from extract.cascade import (CHEAP, ESCALATE, FULL, needs_escalate, org_prompt_block, plan_for,
                             should_escalate)
from sheet_kind import SheetKind


def _kind(**kwargs):
    base = dict(kind="searchable", has_text=True, has_vectors=True, has_layers=True,
                word_count=100, drawing_count=10, route="cheap_first", vector_plan=True)
    base.update(kwargs)
    return SheetKind(**base)


def test_plan_searchable_auto_is_cheap():
    p = plan_for(_kind(), "auto")
    assert p.label == "cheap"
    assert p.escalate is True
    assert p.overview_max_px < FULL.overview_max_px


def test_plan_scan_is_full():
    p = plan_for(_kind(kind="scan", has_text=False, route="full_agent", vector_plan=False), "auto")
    assert p == FULL


def test_plan_always_agent():
    assert plan_for(_kind(), "always_agent") == FULL


def test_needs_escalate_blank_title():
    assert needs_escalate({"document_number": "A-1", "title": None}, "submitted")
    assert needs_escalate({"document_number": "A-1", "title": "  "}, "submitted")
    assert not needs_escalate({"document_number": "A-1", "title": "PLAN"}, "submitted")
    assert needs_escalate({"document_number": "A-1", "title": "PLAN"}, "error")


def test_should_escalate_with_and_without_a_second_model():
    blank = {"document_number": None, "title": "PLAN"}
    full = {"document_number": "A-1", "title": "PLAN"}
    # one model: only the cheap pass escalates (a full pass would only repeat itself)
    assert should_escalate(CHEAP, blank, "submitted", other_model=False)
    assert not should_escalate(FULL, blank, "submitted", other_model=False)
    # a second model (luna first, terra after): any first pass with a blank escalates, scans too
    assert should_escalate(FULL, blank, "submitted", other_model=True)
    assert not should_escalate(FULL, full, "submitted", other_model=True)
    assert should_escalate(CHEAP, full, "budget", other_model=True)


def test_a_revision_row_read_without_its_mark_goes_to_the_second_model():
    """SO-20260396 S101-S103 (GEN-07267..69): the revision table is drawn as lines, luna read row 8's description
    and date but no mark, three times; terra read 8 on all three. Only with a second model, and only when the
    row is not in the text layer (there cleaning finds the mark itself: the PDF revision-row rule; learning/30)."""
    a = {"document_number": "S101", "title": "PARTIAL BASEMENT PLANS", "revision_number": None,
         "revision_name": "ISSUED FOR AS-BUILT DRAWINGS", "revision_date_printed": "SEPT 05/25"}
    notes_only = "GENERAL NOTES\nCONTRACTOR SHALL VERIFY ALL DIMENSIONS"
    assert should_escalate(FULL, a, "submitted", other_model=True, text=notes_only)
    assert not should_escalate(FULL, a, "submitted", other_model=False, text=notes_only)
    assert not should_escalate(FULL, a, "submitted", other_model=True, text="8\nISSUED FOR AS-BUILT DRAWINGS\nSEPT 05/25")
    assert not should_escalate(FULL, dict(a, revision_number="8"), "submitted", other_model=True, text=notes_only)
    assert not should_escalate(FULL, dict(a, revision_name=None, revision_date_printed=None), "submitted",
                               other_model=True, text=notes_only)


def test_org_prompt_block_sites_and_statuses():
    ctx = SimpleNamespace(
        site_names=["Toronto General", "Princess Margaret"],
        revision_statuses=[{"name": "AS-BUILT", "document_count": 3}, {"name": "FOR TENDER"}],
    )
    block = org_prompt_block(SimpleNamespace(ctx=ctx), disciplines=["Architectural", "Electrical"])
    assert "Toronto General" in block
    assert "AS-BUILT" in block
    assert "Architectural" in block and "Electrical" in block
    assert "authors" not in block.lower() or "Author" not in block


def test_org_prompt_block_empty():
    assert org_prompt_block(None) == ""
    assert org_prompt_block(SimpleNamespace(ctx=None)) == ""
    assert org_prompt_block(None, disciplines=["Mechanical"]).startswith("Org context")


def test_escalate_plan_is_full_settings():
    assert ESCALATE.overview_max_px == FULL.overview_max_px
    assert ESCALATE.escalate is False
    assert CHEAP.digest_chars > FULL.digest_chars


def test_a_manual_without_a_document_number_does_not_need_the_second_model():
    """A manual (SO-20260396 GEN-07372 / 07373, read from page 1) has no Document #: not a reason for terra."""
    manual = {"document_number": None, "title": "Project Manual", "document_type": "manual"}
    assert not should_escalate(FULL, manual, "submitted", other_model=True)
    assert should_escalate(FULL, dict(manual, title=None), "submitted", other_model=True)
    assert should_escalate(FULL, dict(manual, document_type="drawing"), "submitted", other_model=True)
