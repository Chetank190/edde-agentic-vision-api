import json

import pandas as pd
import pytest

import config
from agent import loop
from agent.client import VisionClient
from extract import workbooks as wb
from extract.clean import clean_answer, iso_supported, load_org_context
from extract.evidence import authors_list, printed_in, verify_extract
from extract.echo_rules import project_cell
from extract.schema import CLEANED_COLUMNS, NO_DATE, iso_date, size_letter
from page_source import open_page
from test_vision_agent import FakeSDK, _settings


def _answer(**kw):
    a = {"document_number": "A-101", "title": "GENERAL NOTES", "issue_date_printed": None, "issue_date_iso": None,
         "project_number": None, "project_name": None, "client": None, "site": None, "building_address": None,
         "authors": [], "revision_number": None, "revision_date_printed": None, "revision_date_iso": None,
         "revision_name": None, "revision_status": None, "scale": "1:50", "drawn_by": None, "checked_by": None,
         "discipline_printed": None, "document_type": "drawing", "summary": "A test sheet.", "notes": None,
         "evidence": {"document_number": "pdf_text"}}
    a.update(kw)
    return a


def test_printed_in_rules():
    text = "DRAWING NO. A-101\nSCALE 1:50\nREVISION 2\n06 2017\nHANSON AND JUNG ARCHITECTS INC.\nGENERAL NOTES"
    assert printed_in("A-101", text, "document_number")
    assert printed_in("A101", text, "document_number")          # squashed: a hyphen is not evidence
    assert not printed_in("A-999", text, "document_number")
    assert printed_in("1:50", text, "scale")
    assert printed_in("2", text, "revision_number")             # a short mark only as its own word
    assert not printed_in("3", text, "revision_number")
    assert printed_in("06 2017", text, "issue_date_printed")
    assert not printed_in("06/19/2017", text, "issue_date_printed")   # 19 is not printed
    assert printed_in("Hanson and Jung Architects Inc.", text, "authors")
    assert not printed_in("Kasian Architecture", text, "authors")


def test_printed_in_a_date_glued_to_the_next_cell():
    # Chorley + Bisset's revision rows (SO-20260391 VH-32667..71): the text layer has no space after the date
    text = "3.\n2024.10.15ISSUED FOR CONSTRUCTION\nC&B\nA1-938 LIGHTING"
    assert printed_in("2024.10.15", text, "revision_date_printed")
    assert printed_in("ISSUED FOR CONSTRUCTION", text, "revision_name")
    assert not printed_in("2024.10.16", text, "revision_date_printed")
    assert printed_in("A1-938", text, "document_number")           # ids are untouched


def test_verify_extract_statuses(sheet):
    with open_page(sheet) as p:
        ev = verify_extract(_answer(title="GENERAL NOTES VERIFY ALL DIMENSIONS", scale="1:99",
                                    authors=["Nobody Ltd"]), p)
    assert ev["has_text"] is True
    assert ev["document_number"] == "printed" and ev["title"] == "printed"
    assert ev["scale"] == "not_printed" and ev["project_number"] == "empty"
    assert ev["authors"] == "not_printed" and ev["authors_each"] == {"Nobody Ltd": "not_printed"}


def test_authors_list_accepts_string_and_drops_blanks():
    assert authors_list({"authors": "Acme Ltd; Beta Inc\nAcme Ltd"}) == ["Acme Ltd", "Beta Inc"]
    assert authors_list({"authors": ["", None, "None Assigned", "X  Y"]}) == ["X Y"]


def test_iso_helpers():
    assert iso_date("2017-06-19") == "2017-06-19"
    assert iso_date("2017-13-19") is None and iso_date("2999-01-01") is None and iso_date("06/19/2017") is None
    assert iso_supported("2017-06-19", "06/19/2017") and iso_supported("2017-06-19", "JUN 19, 2017")
    assert not iso_supported("2017-06-01", "06 2017")           # the day is not printed
    assert iso_supported("2023-05-30", "23/05/30")              # two-digit year
    assert project_cell("21-15", None) == "21-15 - None Assigned" and project_cell(None, None) == "None Assigned"
    assert size_letter(2592, 1728) == "D" and size_letter(612, 792) == "A" and size_letter(0, 10) is None


def test_echo_rules_from_edde_dataclean():
    from extract import echo_rules as er

    # EDDE's tidy: ;; and edge ;, space after a comma (not between digits), quotes, inches
    assert er.tidy("  A,B ;; C ; ") == "A, B;C"
    assert er.tidy("1,000 GPM") == "1,000 GPM"
    assert er.tidy('2" PIPE') == "2 inches PIPE"
    assert er.tidy('"X";"Y"') == "X;Y"
    assert er.tidy("   ") is None
    # Echo's limits, cut at a word boundary
    s, cut = er.clip("word " * 80, 255)
    assert cut and len(s) <= 255 and not s.endswith(" ")
    assert er.clip("short", 255) == ("short", False)
    # Unique ID dash
    assert er.fix_unique_id("UHN000015") == "UHN-000015" and er.fix_unique_id("UHN-000015") == "UHN-000015"
    assert er.fix_unique_id("CNT8936A") == "CNT-8936A" and er.fix_unique_id("weird name") == "weird name"
    assert er.pdf_name("UHN-1") == "UHN-1.pdf"
    # Project: EDDE's create_project_string
    assert er.project_cell("21-15", "SINK") == "21-15 - SINK"
    assert er.project_cell("21-15/21-16;21-15", "SINK") == "21-15 - SINK;21-16 - SINK"
    assert er.project_cell(None, "SINK") == "None Assigned - SINK"
    assert er.project_cell(None, None) == "None Assigned" and er.project_cell("21-15", None) == "21-15 - None Assigned"
    # project values tidied: typographic dashes / quotes, a closing period, stray punctuation round a number
    assert er.plain_punctuation("BUILDING ’H’ — LEVEL 2") == "BUILDING 'H' - LEVEL 2"
    assert er.without_closing_period("Ottawa General Hospital.") == "Ottawa General Hospital"
    assert er.without_closing_period("SMITH CO. LTD.") == "SMITH CO. LTD."
    assert [er.tidy_project_number(n) for n in ("VT-7887.", "620250-", "-88260-1", "A.10.21")] == [
        "VT-7887", "620250", "88260-1", "A.10.21"]


def test_clean_answer_applies_echo_rules(sheet):
    ans = _answer(title="GENERAL NOTES", site="Some Site", project_number="21-15;21-15",
                  project_name="SOME SITE", authors=["", "X" * 300])
    with open_page(sheet) as p:
        out = clean_answer(ans, {"has_text": False}, "", None)
    # a project name that only repeats the site is kept: it is what the sheet prints as the project (learning/35)
    assert out.values["project_name"] == "SOME SITE" and not any("project_name" in b for b in out.blanked)
    assert out.values["project_number"] == "21-15"
    assert len(out.values["authors"][0]) <= 255 and any("clipped" in n for n in out.notes)


def test_summary_check_grounded_and_dropped():
    from extract.summary_check import check_summary, specific_terms

    text = "PRINCESS MARGARET CANCER CENTRE\nSINK REPLACEMENT 14TH FLOOR\nHOARDING PLAN\nMOUNTING HEIGHTS"
    ans = {"title": "COVER SHEET", "site": "Princess Margaret Cancer Centre"}
    ok = "Cover sheet for the Princess Margaret Cancer Centre sink replacement on the 14TH floor."
    assert check_summary(ok, text, ans, True)["status"] == "grounded"
    bad = ok + " It also covers the Siemens MRI suite in Level 9."
    r = check_summary(bad, text, ans, True)
    assert r["status"] == "partly_dropped" and r["kept"] == ok
    assert "Siemens" in r["unsupported"] and "MRI" in r["unsupported"]
    # Scan with nothing to check against (2026-12-22): the summary is written from the fields
    r = check_summary(bad, "", ans, False)
    assert (r["status"], r["kept"]) == ("from_fields", "Cover sheet at Princess Margaret Cancer Centre.")
    assert "Siemens" in r["unsupported"] and r.get("proof") == "vision_fields"
    assert check_summary(None, text, ans, True)["status"] == "empty"
    assert specific_terms("Plan of Level 9.") == ["level 9"]
    r = check_summary("Siemens MRI suite.", text, ans, True)  # nothing printed: the fields' summary, never empty
    assert r["status"] == "from_fields" and r["kept"] == "Cover sheet at Princess Margaret Cancer Centre."
    # a scan's sentences can not be checked: from the fields, even when they look grounded
    r = check_summary(ok, "", ans, False)
    assert r["status"] == "from_fields" and r["kept"] == "Cover sheet at Princess Margaret Cancer Centre."


def test_bulletin_status_stays_bulletin_not_collapsed_to_general():
    """Echo uses both Bulletin N and General Revisions on MBS — keep the named bulletin."""
    import field_corrections as fc
    from extract.clean import clean_answer

    ctx = fc.FieldCorrectionContext(
        site_names=["Mercedes-Benz Stadium"],
        revision_statuses=[
            {"name": "General Revisions", "document_count": 200},
            {"name": "Bulletin 194", "document_count": 5},
            {"name": "As Built", "document_count": 40},
        ],
        org_db="mbs",
    )
    org = type("Org", (), {"ctx": ctx, "org": "mbs", "summary": {}})()
    ans = _answer(title="MECHANICAL PLAN", revision_number="6", revision_name="BULLETIN 194",
                  revision_status=None)
    out = clean_answer(ans, {"has_text": False}, "", org)
    assert out.values["revision_status"] == "Bulletin 194"


def test_revision_date_requires_printed_and_not_collapsed_to_issue():
    from extract.clean import clean_answer

    # ISO without a printed revision date is dropped (plot stamp / model invent).
    ans = _answer(title="PLAN", revision_number="2", revision_date_iso="2021-08-10",
                  revision_date_printed=None, issue_date_printed="05 JUL 21",
                  issue_date_iso="2021-07-05")
    out = clean_answer(ans, {"has_text": False}, "")
    assert out.values["revision_date_iso"] is None
    assert any("revision_date" in b for b in out.blanked)

    # Printed revision date distinct from issue must not collapse to the issue ISO.
    ans = _answer(title="PLAN", revision_number="C", revision_name="AS BUILT",
                  revision_date_printed="10 AUG 2021", revision_date_iso="2021-07-05",
                  issue_date_printed="05 JUL 21", issue_date_iso="2021-07-05")
    out = clean_answer(ans, {"has_text": False}, "")
    assert out.values["revision_date_iso"] == "2021-08-10"
    assert any("revision_date" in n.lower() or "collapsed" in n.lower() or "re-resolv" in n.lower()
               for n in out.notes + out.blanked) or out.values["revision_date_iso"] == "2021-08-10"


def test_summary_strips_filler_and_enriches_title_echo():
    from extract.summary_check import check_summary, strip_filler, title_echo_ratio

    cleaned = strip_filler(
        "Architectural specification sheet for the TGH Change Room, covering finishes and "
        "related architectural work for change rooms and associated areas.")
    assert cleaned and "related architectural work" not in cleaned.lower()
    assert "associated areas" not in cleaned.lower()
    assert "TGH Change Room" in cleaned

    title = "GANTRY TRACK LOAD TEST"
    echo = "As-built gantry track load test drawing for the CN Tower."
    assert title_echo_ratio(echo, title) >= 0.75
    ans = {"title": title, "site": "CN Tower",
           "key_details": ["DETAIL: EXISTING TOP TRACK - GANTRY", "DETAIL: EXISTING MID TRACK - GANTRY"]}
    r = check_summary(echo, "AS-BUILT GANTRY TRACK LOAD TEST\nCN TOWER", ans, True)
    assert r["status"] == "grounded"
    # flagged, never padded: headings pasted on in capitals ("including BULLETIN 157;CONSTRUCTION;HWS",
    # "including AS-BUILT") read worse than the title echo on every sheet seen (learning/30)
    assert r["kept"] == echo
    assert r.get("title_echo") is True


def test_key_details_must_be_printed_on_text_sheets(sheet):
    ans = _answer(key_details=["GENERAL NOTES", "Invented schedule heading", "GENERAL NOTES", ""])
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        out = clean_answer(ans, {"has_text": True}, text, None)
        scan = clean_answer(ans, {"has_text": False}, "", None)
    assert out.values["key_details"] == ["GENERAL NOTES"]
    assert any("Invented schedule heading" in b for b in out.blanked)
    assert scan.values["key_details"] == ["GENERAL NOTES", "Invented schedule heading"]


def test_key_details_kept_when_the_layer_does_not_cover_them(sheet):
    ans = _answer(key_details=["GENERAL NOTES", "DIVISION 9 - FINISHES", "DIVISION 10 - SPECIALTIES",
                               "DIVISION 11 - EQUIPMENT"])
    with open_page(sheet) as p:
        out = clean_answer(ans, {"has_text": True}, p.pdf_page.get_text("text"), None)
    assert len(out.values["key_details"]) == 4 and any("does not cover" in n for n in out.notes)


def test_title_is_not_blanked_by_the_text_layer(sheet):
    ev = {"has_text": True, "title": "not_printed", "scale": "not_printed"}
    out = clean_answer(_answer(title="DEMOLITION", scale="1:99"), ev, "some text", None)
    assert out.values["title"] == "DEMOLITION" and out.values["scale"] is None


def test_summary_sentences_and_terms():
    from extract.summary_check import check_summary, sentences, specific_terms

    s = "Stair plans, showing Stairs No. 8, 9 and 10. Work includes Inc. Smith, Ltd. fittings. Done."
    assert sentences(s) == ["Stair plans, showing Stairs No. 8, 9 and 10.",
                            "Work includes Inc. Smith, Ltd. fittings.", "Done."]
    assert specific_terms("It shows Levels 2 and 3.") == ["level 2"]
    assert specific_terms("VOIP/data outlets") == ["VOIP"]
    text = "LEVEL 2 STAIR NO. 8 VOIP DATA OUTLETS"
    assert check_summary("Stair No. 8 at Levels 2 and 3. VOIP/data outlets.", text, {}, True)["status"] == "grounded"


def test_text_digest_drops_numbers_and_repeats():
    from extract.text_digest import digest

    d = digest("LEVEL 2 123 456 PC350 " + "VALVE " * 10 + "A-TGH 101", max_chars=200)
    assert "LEVEL 2" in d and "PC350" in d and "A-TGH" in d and " 123 " not in f" {d} "
    assert d.count("VALVE") == 3
    assert len(digest("word " * 1000, 100)) <= 100


def test_random_sample_is_seeded_stratified_and_skips_used(tmp_path):
    import csv
    from extract.run_extract import random_sample

    src = tmp_path / "src"
    rows = []
    for org in ("uhn", "mbs"):
        (src / org).mkdir(parents=True)
        for i in range(8):
            role = "scan_control" if i == 0 else "text_layer"
            f = f"{org.upper()}-{i}.pdf"
            (src / org / f).write_bytes(b"x")
            rows.append({"org": org, "uid": f[:-4], "file": f, "role": role,
                         "label_document_number": f"A-{i}", "label_title": f"T{i}"})
    man = tmp_path / "m.csv"
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    a = random_sample(6, 1, ["uhn", "mbs"], {"UHN-1"}, str(man), str(src))
    b = random_sample(6, 1, ["uhn", "mbs"], {"UHN-1"}, str(man), str(src))
    assert [x["uid"] for x in a] == [x["uid"] for x in b] and len(a) == 6
    assert "UHN-1" not in [x["uid"] for x in a]
    assert sum(x["role"] != "text_layer" for x in a) == 1
    assert {x["org"] for x in a} == {"uhn", "mbs"}
    assert a[0]["fields"]["document_number"] and a[0]["page"] == 0


def test_org_date_order_is_learned_from_unambiguous_dates():
    from extract.clean import date_order_vote, org_date_orders, resolve_date

    assert date_order_vote("09/24/2021") == "MDY" and date_order_vote("24/09/2021") == "DMY"
    assert date_order_vote("05/05/2025") is None and date_order_vote("09/24/21") is None   # day = month / 2-digit year
    assert date_order_vote("19 JUN 2017") is None
    assert org_date_orders({"cn": ["09/24/2021", "10/30/2022", "05/05/25"], "x": ["09/24/2021"],
                            "mix": ["09/24/2021", "24/09/2021", "10/30/2022"]}) == {"cn": "MDY"}
    # 05/05/25 is 2005-05-25 (year first) or 2025-05-05 (day first and month first agree); the org's order settles it
    iso, why = resolve_date(None, "05/05/25", None, "MDY")
    assert iso == "2025-05-05" and "org convention MDY" in why
    # the sheet's own format still wins over the org's
    assert resolve_date(None, "05/05/25", "YY/MM/DD", "MDY")[0] == "2005-05-25"
    # same date under two orders (day = month) is not ambiguous
    assert resolve_date(None, "06/06/2021", None)[0] == "2021-06-06"


def test_partial_text_layer_is_not_evidence(sheet):
    ans = _answer(document_number="Z-999", title="NOT ON THE SHEET AT ALL", project_number="987654",
                  project_name="MADE UP", revision_name="Bulletin 77", scale="1:77")
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ev = verify_extract(ans, p, text)
        out = clean_answer(ans, ev, text, None)
    assert ev["has_text"] and ev["text_incomplete"] is True
    assert ev["document_number"] == "text_incomplete" and ev["title"] == "text_incomplete"
    assert out.values["document_number"] == "Z-999" and out.values["title"] == "NOT ON THE SHEET AT ALL"
    # ... while one or two values missing from a good text layer are still blanked
    with open_page(sheet) as p2:
        ev2 = verify_extract(_answer(scale="1:77"), p2, None)
    assert ev2["text_incomplete"] is False and ev2["scale"] == "not_printed"


def test_reclean_rebuilds_the_workbooks_without_azure(tmp_path, sheet, monkeypatch):
    import extract.run_extract as rx

    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        read = rx.read_of(p, sheet, 0, "", "sheet", _answer(), "submitted", "", 2, 1.0,
                          {"cad": 0.03, "input_tokens": 100, "cached_tokens": 0, "output_tokens": 10}, text)
    raw_rows, clean_rows, orders, cleaneds = rx.assemble([read], {"": type("O", (), {"ctx": None, "summary": {}, "org": ""})()},
                                                          "run1", "model")
    run = tmp_path / "run"
    run.mkdir()
    wb.frame(raw_rows, wb.RAW_COLUMNS).to_excel(run / "x_vision_combined.xlsx", index=False)
    args = type("A", (), {"reclean": str(run), "name": "x", "edde_xlsx": None, "random": 0,
                                         "no_classify": True})()
    assert rx.reclean(args, {}) == 0
    out = tmp_path / "run_reclean"
    assert (out / "x_vision_combined_dataclean.xlsx").exists()
    cleaned = pd.read_excel(out / "x_vision_combined_dataclean.xlsx", dtype=str)
    assert cleaned.loc[0, "Document #"] == "A-101" and list(cleaned.columns) == CLEANED_COLUMNS


def test_date_readings_and_format_hint():
    from extract.clean import date_readings, hint_order, resolve_date

    assert date_readings("12-02-19") == {"YMD": "2012-02-19", "DMY": "2019-02-12", "MDY": "2019-12-02"}
    assert date_readings("24/05/30") == {"YMD": "2024-05-30"}          # day 24 / month 24 / 2030 are not real
    assert date_readings("2017-06-19") == {"YMD": "2017-06-19"}
    assert date_readings("19 JUN 2017") == {} and date_readings("06 2017") == {}
    assert hint_order("YY/MM/DD") == "YMD" and hint_order("DD-MM-YYYY") == "DMY"
    assert hint_order("MM/DD/YY") == "MDY" and hint_order("DY MM YR") == "DMY" and hint_order("as noted") is None
    # one reading: used, the model's guess cannot override it
    assert resolve_date("2030-05-24", "24/05/30", None) == ("2024-05-30", "'24/05/30' -> 2024-05-30 (the only real reading)")
    # ambiguous: blank unless the sheet states its format
    iso, why = resolve_date("2019-02-12", "12-02-19", None)
    assert iso is None and "ambiguous" in why and "2019-12-02" in why
    assert resolve_date("2019-12-02", "12-02-19", "MM-DD-YY")[0] == "2019-12-02"
    assert resolve_date(None, "12-02-19", "DD-MM-YY")[0] == "2019-02-12"
    # a month name or a partial date keeps the model's ISO only if its parts are printed
    assert resolve_date("2017-06-19", "JUN 19, 2017", None) == ("2017-06-19", "")
    assert resolve_date("2017-06-01", "06 2017", None)[0] is None
    assert resolve_date(None, None, None) == (None, "")


def test_ambiguous_date_is_blanked_in_the_cleaned_values(sheet):
    ans = _answer(title="GENERAL NOTES", issue_date_printed="06-07-2021", issue_date_iso="2021-07-06",
                  scale=None, document_number=None)
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        out = clean_answer(ans, {"has_text": True}, text)
    assert out.values["issue_date_iso"] is None
    assert any("ambiguous" in b and "2021-06-07" in b and "2021-07-06" in b for b in out.blanked)


def test_org_status_list_maps_and_unlisted_status_is_blank(sheet):
    import field_corrections as fc

    ctx = fc.FieldCorrectionContext(revision_statuses=[{"name": "As Built", "document_count": 40}], org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        listed = clean_answer(_answer(revision_status="AS BUILTS"), {"has_text": True}, text, org)
        unlisted = clean_answer(_answer(revision_status="NOT FOR CONSTRUCTION"), {"has_text": True}, text, org)
    assert listed.values["revision_status"] == "As Built"
    assert unlisted.values["revision_status"] is None
    # a negated stamp never becomes the status it denies
    ctx.revision_statuses = [{"name": "Construction", "document_count": 90}]
    with open_page(sheet) as p:
        neg = clean_answer(_answer(revision_status="NOT FOR CONSTRUCTION"), {"has_text": True},
                           p.pdf_page.get_text("text"), org)
    assert neg.values["revision_status"] is None
    assert any("not_in_org_list" in n for n in unlisted.notes)


def test_status_falls_back_to_the_stamp_and_reads_bulletin_numbers(sheet):
    # UHN-000093 / CNT-09066: the revision row names no status, the stamp says AS BUILT (scans);
    # BENZ-007487: "BULLETIN NO. 157" is Echo's "Bulletin 157"
    import field_corrections as fc
    from extract.clean import bulletin_plain

    assert bulletin_plain("BULLETIN NO. 157") == "BULLETIN 157" and bulletin_plain("Bulletin #12") == "BULLETIN 12"
    ctx = fc.FieldCorrectionContext(revision_statuses=[{"name": "As Built", "document_count": 40},
                                                       {"name": "Bulletin 157", "document_count": 9},
                                                       {"name": "Construction", "document_count": 90}], org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    scan = {"has_text": False}
    stamp = clean_answer(_answer(revision_name="AS PER SITE DIM.", revision_status="AS BUILTS"), scan, "", org)
    bulletin = clean_answer(_answer(revision_name="BULLETIN NO. 157"), scan, "", org)
    denied = clean_answer(_answer(revision_name="REVISED", revision_status="NOT FOR CONSTRUCTION"), scan, "", org)
    assert stamp.values["revision_status"] == "As Built"
    assert bulletin.values["revision_status"] == "Bulletin 157"
    assert denied.values["revision_status"] is None
    # the row's own wording still wins over any other stamp
    ctx.revision_statuses.append({"name": "Tender", "document_count": 30})
    with open_page(sheet) as p:
        row_first = clean_answer(_answer(revision_name="ISSUED FOR CONSTRUCTION", revision_status="FOR TENDER"),
                                 {"has_text": False}, p.pdf_page.get_text("text"), org)
    assert row_first.values["revision_status"] == "Construction"


def test_a_stamp_keeps_what_it_says_after_its_negation(sheet):
    # STM-0219 and 13 other Blue Imp layouts: the stamp "PRELIMINARY / NOT FOR CONSTRUCTION". Given whole, the
    # status was blank (the negated CONSTRUCTION wins EDDE's lifecycle, then the negation drops it); the agent
    # gave one line or the other run to run, so Preliminary came and went (learning/25).
    org = _status_org("Preliminary", "Construction", "Review")
    scan = {"has_text": False}
    whole = clean_answer(_answer(revision_status="PRELIMINARY - NOT FOR CONSTRUCTION"), scan, "", org)
    review = clean_answer(_answer(revision_status="ISSUED FOR REVIEW, NOT FOR CONSTRUCTION"), scan, "", org)
    alone = clean_answer(_answer(revision_status="NOT FOR CONSTRUCTION"), scan, "", org)
    assert whole.values["revision_status"] == "Preliminary"
    assert review.values["revision_status"] == "Review"
    assert alone.values["revision_status"] is None


def test_a_scans_document_number_is_checked_against_its_ocr_text():
    # CN Tower Downsview scan P101 (learning/25): the agent read "PI01", the Buildings pass's Read OCR text prints
    # "P101". EDDE's own check (document_number_check), letter read for a printed digit only, never a blank.
    from extract.clean import Cleaned, document_number_from_ocr

    ocr = "EXTERIOR LIGHTING DIAGRAM\nDOWNSVIEW GATEWAYS\nP101\nJANET ROSENBERG + ASSOCIATES"
    c = Cleaned({"document_number": "PI01"})
    document_number_from_ocr(c, ocr)
    assert c.values["document_number"] == "P101" and any("OCR text" in n for n in c.notes)
    printed = Cleaned({"document_number": "P101"})
    document_number_from_ocr(printed, ocr)
    assert printed.values["document_number"] == "P101" and not printed.notes
    unseen = Cleaned({"document_number": "LG-220"})      # OCR missed it: kept, never blanked
    document_number_from_ocr(unseen, ocr)
    assert unseen.values["document_number"] == "LG-220"
    nothing = Cleaned({"document_number": "PI01"})
    document_number_from_ocr(nothing, "")
    assert nothing.values["document_number"] == "PI01"
    # OCR text is not exact like a text layer: HS-0071 prints LAYOUT # "I14591" (a plain capital I, then a 1
    # with its flag) and Read OCR gives "114591". A leading letter is the number's prefix: never changed.
    prefix = Cleaned({"document_number": "I14591"})
    document_number_from_ocr(prefix, "LAYOUT #: 114591\nJOB #: J08985")
    assert prefix.values["document_number"] == "I14591"


def test_a_project_number_equal_to_the_files_own_id_is_the_filing_sticker():
    # MEX-03944 and 4 other Coca-Cola scans (learning/26): the filing sticker "MEX-03944" was read as the project
    # number. A file is named after its sticker; no project number is the sheet's own filing ID.
    ans = _answer(project_number="MEX-03944", project_name="OFICINAS / LABORATORIO")
    out = clean_answer(ans, {"has_text": False}, "", file_stem="MEX-03944")
    assert out.values["project_number"] is None and any("filing" in b for b in out.blanked)
    other = clean_answer(_answer(project_number="J07604"), {"has_text": False}, "", file_stem="MEX-03944")
    assert other.values["project_number"] == "J07604"
    unknown = clean_answer(ans, {"has_text": False}, "")
    assert unknown.values["project_number"] == "MEX-03944"


def _status_org(*names):
    import field_corrections as fc

    ctx = fc.FieldCorrectionContext(revision_statuses=[{"name": n, "document_count": 40} for n in names],
                                    org_db="uhn")
    return type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()


def test_an_as_built_stamp_beats_an_earlier_revision_row(sheet):
    # UHN-000096..107: a contractor's AS-BUILT stamp box (an image: not in the text layer) above a revision
    # table whose last row is ISSUED FOR CONSTRUCTION; UHN-000116: a FURCON AS-BUILT stamp over a PRICING row.
    # The stamp is put on after construction, so it is the sheet's state (EDDE's lifecycle: the later stage).
    org = _status_org("As Built", "Construction", "Pricing")
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ifc = _answer(revision_name="ISSUED FOR CONSTRUCTION", revision_status="AS-BUILT")
        ev = verify_extract(ifc, p, text)
        out = clean_answer(ifc, ev, text, org)
        pricing = _answer(revision_name="PRICING", revision_status="As Built")
        out2 = clean_answer(pricing, verify_extract(pricing, p, text), text, org)
        denied = _answer(revision_name="ISSUED FOR CONSTRUCTION", revision_status="NOT AN AS-BUILT")
        out3 = clean_answer(denied, {"has_text": False}, "", org)  # a scan: stamp and row are all there is
    assert ev["revision_status"] == "not_printed"
    assert out.values["revision_status"] == "As Built"
    assert any("as_built_stamp" in n for n in out.notes)
    assert out2.values["revision_status"] == "As Built"
    assert out3.values["revision_status"] == "Construction"


def test_as_built_in_the_notes_does_not_make_the_sheet_an_as_built(sheet):
    # CNT-09143: spec notes "24. AS-BUILTS / 24.1. AT THE COMPLETION OF WORK ... PROVIDE AS-BUILTS" read as a
    # revision row "AS BUILT 24" and turned the row ISSUED FOR TENDER into As Built; CNT-09155 "CAD AS-BUILT
    # DRAWINGS shall be completed utilizing Autocad" filled a blank; "PREPARE RECORD DRAWINGS" too (a synonym).
    org = _status_org("As Built", "Tender", "Construction")
    notes = ("GENERAL NOTES\n24.\nAS-BUILTS\n24.1.\nAT THE COMPLETION OF WORK AND BEFORE FINAL ACCEPTANCE\n"
             "PROVIDE AS-BUILTS OF THE INSTALLATION IN AUTOCAD\n14. AS BUILT DRAWINGS\n14.1. MAINTAIN A RECORD OF "
             "ALL REVISIONS. PREPARE RECORD DRAWINGS.\nCAD AS-BUILT DRAWINGS shall be completed utilizing Autocad.\n"
             # UHN-000098: the words broken over two lines of the notes
             "ON COMPLETION OF WORK, SUBMIT TO THE ENGINEER ONE HARD COPY OF AS\nBUILT DRAWINGS (IN AUTOCAD).\n")
    tender = clean_answer(_answer(revision_name="ISSUED FOR TENDER"), {"has_text": True}, notes, org)
    blank = clean_answer(_answer(), {"has_text": True}, notes, org)
    assert tender.values["revision_status"] == "Tender"
    assert blank.values["revision_status"] is None
    # an AS-BUILT on a dated line is a revision row and still counts (UHN-000049: "7  2023-02-02  AS-BUILT")
    row = notes + "REV  DATE  DESCRIPTION\n6  2022-02-03  ISSUED FOR CONSTRUCTION\n7             2023-02-02      AS-BUILT\n"
    dated = clean_answer(_answer(), {"has_text": True}, row, org)
    assert dated.values["revision_status"] == "As Built"
    # ... even when it is the text's last line and the agent read the row below it (UHN-000049: the red row
    # 7 AS-BUILT over 6 ISSUED FOR CONSTRUCTION; the agent gave row 6 and "Issued for Construction")
    last = "AS-BUILT\n6  2022-02-03  ISSUED FOR CONSTRUCTION\n7             2023-02-02      AS-BUILT"
    missed = clean_answer(_answer(revision_status="Issued for Construction"), {"has_text": True}, last, org)
    assert missed.values["revision_status"] == "As Built"
    assert any("as_built_revision_row" in n for n in missed.notes)


def test_unprinted_author_comes_back_only_as_an_org_author(sheet):
    # CNT-09142: "MULVEY & BANANI" is the consultant's logo, drawn, not in the text layer
    import field_corrections as fc

    index = fc.build_author_index([{"name": "Mulvey & Banani", "document_count": 30, "sites": {"CN Tower": 30}}])
    ctx = fc.FieldCorrectionContext(authors=index, site_names=["CN Tower"], org_db="cn_tower")
    org = type("Org", (), {"ctx": ctx, "org": "cn_tower", "summary": {}})()
    ans = _answer(authors=["MULVEY & BANANI", "Nobody Consulting Ltd"])
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ev = verify_extract(ans, p, text)
        out = clean_answer(ans, ev, text, org)
    assert ev["authors_each"] == {"MULVEY & BANANI": "not_printed", "Nobody Consulting Ltd": "not_printed"}
    assert out.values["authors"] == ["Mulvey & Banani"]
    assert any("org_author_in_image" in n for n in out.notes)
    # without the org's list both stay dropped (the evidence rule alone)
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        alone = clean_answer(ans, verify_extract(ans, p, text), text)
    assert alone.values["authors"] == []


SNCDSB_SITES = ["Saint Martin Catholic School", "Holy Angels' Catholic School", "Our Lady of Fatima Catholic School",
                "Holy Saviour Catholic School", "Our Lady of Lourdes Catholic School",
                "Superior North Catholic District School Board"]


def _site_org(projects=()):
    import field_corrections as fc

    ctx = fc.FieldCorrectionContext(site_names=list(SNCDSB_SITES), projects=list(projects), org_db="sncdsb")
    return type("Org", (), {"ctx": ctx, "org": "sncdsb", "summary": {}})()


def test_a_site_named_by_its_own_words_is_the_orgs_site():
    # The 35 new sncdsb drawings (learning/24) print the school as "HOLY SAVIOUR", "Holy Saviour School",
    # "HOLY SAVIOUR SCHOOL/ECOLE CATHOLIQUE VAL-DES-BOIS", "ST. MARTIN SCHOOL", "Our Lady of Fatima": the
    # org's sites without their generic words (Catholic, School), ST for SAINT. Exactly one site must match.
    from extract.clean import site_by_words

    for printed, site in [("HOLY SAVIOUR", "Holy Saviour Catholic School"),
                          ("Holy Saviour School/Ecole Catholique Val-Des-Bois", "Holy Saviour Catholic School"),
                          ("ST. MARTIN SCHOOL", "Saint Martin Catholic School"),
                          ("Our Lady of Fatima", "Our Lady of Fatima Catholic School"),
                          ("HOLY ANGELS SEPARATE SCHOOL", "Holy Angels' Catholic School")]:
        assert site_by_words(printed, SNCDSB_SITES) == site, printed
    assert site_by_words("OUR LADY", SNCDSB_SITES) is None             # Fatima or Lourdes: not one site
    assert site_by_words("MARTIN", SNCDSB_SITES) is None               # one word is not a name
    assert site_by_words("SUPERIOR NORTH CATHOLIC DISTRICT SCHOOL BOARD", SNCDSB_SITES) == \
        "Superior North Catholic District School Board"
    out = clean_answer(_answer(site="ST. MARTIN SCHOOL"), {"has_text": False}, "", _site_org())
    assert out.values["site"] == "Saint Martin Catholic School"
    assert any("site_words_in_value" in n for n in out.notes)


def test_the_school_named_in_the_project_beats_a_project_list_match():
    # OLF-0119: project "Our Lady Of Fatima Junior Playground Replacement" matched the org project
    # "Junior Playground Replacement" (Holy Saviour's) and the site became Holy Saviour.
    projects = [{"name": "Junior Playground Replacement", "document_count": 5,
                 "sites": {"Holy Saviour Catholic School": 5}}]
    ans = _answer(site=None, project_name="Our Lady Of Fatima Junior Playground Replacement, Longlac, ON")
    out = clean_answer(ans, {"has_text": False}, "", _site_org(projects))
    assert out.values["site"] == "Our Lady of Fatima Catholic School"
    assert any("site_words_in_project" in n for n in out.notes)


def test_an_org_author_named_only_in_the_notes_is_not_an_author():
    # HA-0063 and 8 other sncdsb sheets: note 6 "COORDINATE CONSTRUCTION OF ALL WORK WITH ARCHITECTURAL, / CIVIL,
    # BLUE IMP DRAWINGS: SHOWN ON OTHER CONTRACT" made EDDE's match_authors add "Blue Imp" beside the sheet's
    # author, ABLE Energy. A name counts from the text only on a line it is most of (a title-block entry).
    import field_corrections as fc

    index = fc.build_author_index([{"name": "Blue Imp", "document_count": 20, "sites": {}},
                                   {"name": "ABLE Energy Management & Design", "document_count": 40, "sites": {}},
                                   {"name": "Khafra Engineering Consultants", "document_count": 9, "sites": {}}])
    ctx = fc.FieldCorrectionContext(authors=index, site_names=["Holy Angels' Catholic School"], org_db="sncdsb")
    org = type("Org", (), {"ctx": ctx, "org": "sncdsb", "summary": {}})()
    notes = ("6. COORDINATE CONSTRUCTION OF ALL WORK WITH ARCHITECTURAL,\nCIVIL, BLUE IMP DRAWINGS: SHOWN ON OTHER "
             "CONTRACT\nDOCUMENT DRAWINGS.\nABLE Energy\nManagement & Design\n")
    out = clean_answer(_answer(authors=["ABLE Energy Management & Design"]), {"has_text": False}, notes, org)
    assert out.values["authors"] == ["ABLE Energy Management & Design"]
    # a consultant list entry in the text still adds the firm the agent left out (BENZ consultant lists)
    listed = notes + "mechanical / electrical / plumbing:\nKhafra Engineering Consultants, Inc.\n"
    out2 = clean_answer(_answer(authors=["ABLE Energy Management & Design"]), {"has_text": False}, listed, org)
    assert out2.values["authors"] == ["ABLE Energy Management & Design", "Khafra Engineering Consultants"]


def test_sheet_own_unambiguous_dates_settle_the_order():
    import datetime
    from extract.clean import resolve_date, sheet_date_order

    today = datetime.date(2026, 11, 17)
    # CNT-09142: "28/03/24" (only day-first) in the same column as "03/04/24"
    assert sheet_date_order("03/04/24", "ISSUED FOR REVIEW 28/03/24\nISSUED FOR TENDER 03/04/24", today) == "DMY"
    # CNT-08988: "09/13/22" (only month-first) next to "05/05/25"
    assert sheet_date_order("05/05/25", "12/03/21\n09/13/22\n05/05/25", today) == "MDY"
    # other shapes, or dates that disagree, say nothing
    assert sheet_date_order("03/04/24", "2024-03-28 13/02/2024", today) is None
    assert sheet_date_order("03/04/24", "28/03/24 09/13/22", today) is None
    assert resolve_date(None, "05/05/25", None, None, "MDY")[0] == "2025-05-05"
    # a printed format still wins over the sheet's other dates
    assert resolve_date(None, "03/04/24", "MM/DD/YY", None, "DMY")[0] == "2024-03-04"


def test_a_format_label_the_text_layer_garbles_still_counts_as_printed():
    # UHN-000109..115 (PMH, Zdesign+): the sheet prints "(yy/mm/dd)" under DATE; its text layer has
    # "(n,/rrm/dd)". The agent read yy/mm/dd from the image, the evidence rule blanked it, and 24/10/18
    # (2024-10-18 or 2018-10-24) went blank. A format-shaped token whose readable parts agree is enough.
    garbled = "DATE\n(n,/rrm/dd)\nISSUED FOR"
    assert printed_in("yy/mm/dd", garbled, "date_format_printed")
    assert printed_in("DD/MM/YY", "REV DATE (DD/MM/YY)", "date_format_printed")
    assert not printed_in("yy/mm/dd", "DATE ISSUED FOR REV", "date_format_printed")   # no format printed
    assert not printed_in("DD/MM/YY", "DATE (MM/DD/YY)", "date_format_printed")        # a different order
    assert not printed_in("yy/mm/dd", "DATE (n,-rrm-dd)", "date_format_printed")       # another separator


def _dated_sheet(tmp_path, items):
    import fitz

    path = str(tmp_path / "dates.pdf")
    doc = fitz.open()
    page = doc.new_page(width=1200, height=800)
    for (x, y), s in items:
        page.insert_text((x, y), s, fontsize=8)
    doc.save(path)
    doc.close()
    with open_page(path) as p:
        return p.pdf_page.get_text("text"), p.pdf_page.get_text("words")


def test_a_format_label_printed_near_the_date_settles_its_order(tmp_path):
    # UHN-000018 / 000019 (EDDE's rule, field_corrections.nearby_date_order): "DY MM YR" heads the
    # sheet-issuance column above the revision dates "06-07-2021" (6 July); the title block's
    # "08-04-2021", a third of the sheet away, is not read by that label (user decision 2026-11-21).
    from extract.clean import nearby_label_order

    text, words = _dated_sheet(tmp_path, [((1000, 100), "DY MM YR   ISSUED FOR"), ((1000, 130), "06-07-2021  REVIEW"),
                                          ((300, 760), "DATE: 08-04-2021"), ((40, 40), "GENERAL NOTES")])
    assert nearby_label_order("06-07-2021", words) == "DMY"
    assert nearby_label_order("08-04-2021", words) is None
    assert nearby_label_order("06-07-2021", None) is None
    out = clean_answer(_answer(revision_date_printed="06-07-2021", revision_date_iso="2021-06-07",
                               issue_date_printed="08-04-2021", revision_name="REVIEW"),
                       {"has_text": True}, text, pdf_words=words)
    assert out.values["revision_date_iso"] == "2021-07-06"
    assert out.values["issue_date_iso"] is None


def test_a_format_label_its_own_column_contradicts_is_not_used(tmp_path):
    # UHN-000062: the template heading "DY MM YR" sits over rows "22 10 05" and "23 05 31"; 23 05 31 cannot be
    # day-month-year (day 23, month 05, year 2031), so the consultant wrote YY MM DD and the label says nothing.
    from extract.clean import nearby_label_order

    text, words = _dated_sheet(tmp_path, [((1000, 100), "DY MM YR   Issued for"), ((1000, 130), "Issued for REVIEW"),
                                          ((1100, 130), "22 10 05"), ((1000, 145), "Issued for TENDER"),
                                          ((1100, 145), "23 05 31"), ((40, 40), "GENERAL NOTES")])
    assert nearby_label_order("22 10 05", words) is None


def test_the_same_date_printed_plainly_elsewhere_settles_an_ambiguous_one(tmp_path):
    # CNT-08936 / 08930 ... (superkul, CN Tower 2nd floor): revision row "2  01.10.2021  Issued for Construction"
    # and the plot stamp "2021-10-01 5:05:35 PM": 1 October, not 10 January.
    import datetime
    from extract.clean import resolve_date, unambiguous_dates

    today = datetime.date(2026, 11, 28)
    sheet = "No. Date Issue/Revision\n1 06.08.2021 Issued for Building Permit\n2 01.10.2021 Issued for Construction\n" \
            "2021-10-01 5:05:35 PM C:\\Users\\x\\plot.dwg"
    assert unambiguous_dates(sheet, today) == {"2021-10-01"}
    assert unambiguous_dates("FEB 15, 2024 and 13/02/2024 and 06.08.2021", today) == {"2024-02-15", "2024-02-13"}
    assert resolve_date(None, "01.10.2021", None, same_dates={"2021-10-01"})[0] == "2021-10-01"
    # both readings printed elsewhere, or neither: still blank
    assert resolve_date(None, "01.10.2021", None, same_dates={"2021-10-01", "2021-01-10"})[0] is None
    assert resolve_date(None, "01.10.2021", None, same_dates=set())[0] is None
    out = clean_answer(_answer(revision_date_printed="01.10.2021", revision_date_iso="2021-01-10",
                               revision_name="Issued for Construction"), {"has_text": False}, sheet)
    assert out.values["revision_date_iso"] == "2021-10-01"


def test_revision_mark_comes_from_the_pdf_row(tmp_path):
    # UHN-000057: the agent read the row's description and date but no mark; EDDE's
    # revision_number_from_pdf_row finds the mark printed at the start of that row
    import fitz

    path = str(tmp_path / "rev.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    page.insert_text((300, 300), "0   2023-02-10   ISSUED FOR REVIEW", fontsize=8)
    page.insert_text((300, 312), "1   2023-05-31   ISSUED FOR TENDER", fontsize=8)
    page.insert_textbox(fitz.Rect(20, 20, 280, 200), "GENERAL NOTES " * 20, fontsize=6)
    doc.save(path)
    doc.close()
    with open_page(path) as p:
        text, words = p.pdf_page.get_text("text"), p.pdf_page.get_text("words")
    ev = {"has_text": True}
    blank_mark = clean_answer(_answer(revision_name="ISSUED FOR TENDER", revision_date_printed="2023-05-31",
                                      revision_date_iso="2023-05-31"), ev, text, pdf_words=words)
    wrong_mark = clean_answer(_answer(revision_name="ISSUED FOR TENDER", revision_date_printed="2023-05-31",
                                      revision_number="0"), ev, text, pdf_words=words)
    no_words = clean_answer(_answer(revision_name="ISSUED FOR TENDER", revision_date_printed="2023-05-31"), ev, text)
    assert blank_mark.values["revision_number"] == "1" and any("pdf_revision_row" in n for n in blank_mark.notes)
    assert wrong_mark.values["revision_number"] == "1"
    assert no_words.values["revision_number"] is None


def test_image_quality_fills_echo_quality(sheet):
    from extract.schema import quality

    assert quality("good") == "Good" and quality(" WORST ") == "Worst" and quality("fine") is None and quality(None) is None
    with open_page(sheet) as p:
        cleaned = clean_answer(_answer(image_quality="Bad"), {"has_text": True}, p.pdf_page.get_text("text"))
        row = wb.cleaned_row(path=p.path, page=p, cleaned=cleaned)
    assert row["Quality"] == "Bad"


def test_own_org_is_not_an_author(sheet):
    import field_corrections as fc

    ctx = fc.FieldCorrectionContext(org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    ans = _answer(authors=["UHN FM-PRO Facilities Management", "Hanson and Jung Architects"])
    with open_page(sheet) as p:
        out = clean_answer(ans, {"has_text": True}, p.pdf_page.get_text("text"), org)
    assert out.values["authors"] == ["Hanson and Jung Architects"]
    assert any("own_org" in n for n in out.notes)


def test_clean_blanks_what_is_not_printed(sheet):
    ans = _answer(document_number="A-999", title="GENERAL NOTES", issue_date_printed="06 2017",
                  issue_date_iso="2017-06-19", authors=["Nobody Ltd"])
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ev = verify_extract(ans, p, text)
        out = clean_answer(ans, ev, text)
    assert out.values["document_number"] is None and out.values["authors"] == []
    assert out.values["title"] == "GENERAL NOTES"
    assert out.values["issue_date_iso"] is None
    assert any("A-999" in b for b in out.blanked) and any("Nobody" in b for b in out.blanked)


def test_clean_keeps_org_site_not_in_text_layer(sheet):
    import field_corrections as fc
    from extract.clean import matches_org_site

    assert matches_org_site("Toronto General Hospital",
                            ["Toronto General Hospital", "Princess Margaret Cancer Centre"])
    ctx = fc.FieldCorrectionContext(
        site_names=["Toronto General Hospital", "Princess Margaret Cancer Centre"], org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    ans = _answer(title="GENERAL NOTES", site="Toronto General Hospital", document_number="A-1")
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ev = {"has_text": True, "site": "not_printed", "document_number": "printed", "title": "printed"}
        out = clean_answer(ans, ev, text, org)
    assert out.values["site"] == "Toronto General Hospital"
    assert not any(b.startswith("site:") for b in out.blanked)
    assert any("kept org site" in n for n in out.notes)


def test_fix_confusable_document_number_on_scan():
    from extract.clean import fix_confusable_id

    assert fix_confusable_id("707-04-WD-9.1", "907.04") == "907-04-WD-9.1"
    assert fix_confusable_id("907-04-WD-9.1", "907.04") is None
    assert fix_confusable_id("A-101", "B-202") is None
    ans = _answer(document_number="707-04-WD-9.1", project_number="907.04", title="PLAN")
    ev = {"has_text": False, "document_number": "image_only", "project_number": "image_only"}
    out = clean_answer(ans, ev, "")
    assert out.values["document_number"] == "907-04-WD-9.1"
    assert any("confusable_digit" in n for n in out.notes)


def test_clean_scan_is_left_as_read(sheet, monkeypatch):
    with open_page(sheet) as p:
        monkeypatch.setattr(type(p), "has_text", property(lambda self: False))
        ans = _answer(document_number="Z-1", authors=["Some Firm"])
        ev = verify_extract(ans, p, "")
    assert ev["document_number"] == "image_only" and ev["authors"] == "image_only"
    out = clean_answer(ans, ev, "")
    assert out.values["document_number"] == "Z-1" and out.values["authors"] == ["Some Firm"] and not out.blanked


def test_org_rules_apply_through_edde_functions(sheet):
    import field_corrections as fc

    ctx = fc.FieldCorrectionContext(site_names=["Princess Margaret Cancer Centre", "Toronto General Hospital"],
                                    revision_statuses=[{"name": "As Built", "document_count": 40}], org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    ans = _answer(title="GENERAL NOTES", site="TGH", revision_name="AS-BUILT", revision_number="9 8",
                  authors=["S.M."])
    with open_page(sheet) as p:
        text = p.pdf_page.get_text("text")
        ev = {"has_text": True}
        out = clean_answer(ans, ev, text, org)
    assert out.values["site"] == "Toronto General Hospital"      # initials_in_site
    assert out.values["revision_status"] == "As Built"
    assert out.values["revision_number"] == "9"
    assert out.values["authors"] == []                           # drafter initials dropped
    assert {"Site", "Revision Status", "Revision Number", "Authors"} <= {n.split(":")[0] for n in out.notes}


def test_site_from_project_reads_the_title_block_project_not_every_word():
    # 2026-11-19, terra on responses: Site left blank, then EDDE's project rule matched org projects
    # named like ordinary sheet words ("Floor Plate" at TGH, "Nurses Station" at PMCC) and wrote the
    # wrong site on UHN-000026 / 52 / 54, whose title block says "TWH UHN Fluoroscopy"
    import field_corrections as fc

    sites = ["Toronto General Hospital", "Toronto Western Hospital", "Princess Margaret Cancer Centre"]
    projects = [{"name": "Floor Plate", "document_count": 19, "sites": {"Toronto General Hospital": 19}},
                {"name": "Nurses Station", "document_count": 25, "sites": {"Princess Margaret Cancer Centre": 25}},
                {"name": "UHN Fluoroscopy", "document_count": 22,
                 "sites": {"Toronto General Hospital": 16, "Toronto Western Hospital": 6}},
                {"name": "Lobby Renewal", "document_count": 5, "sites": {"Princess Margaret Cancer Centre": 5}}]
    ctx = fc.FieldCorrectionContext(site_names=sites, projects=projects, org_db="uhn")
    org = type("Org", (), {"ctx": ctx, "org": "uhn", "summary": {}})()
    text = "LEVEL 4 FLOOR PLATE NURSES STATION TWH UHN FLUOROSCOPY A-101"
    ev = {"has_text": True}
    # a site's initials in the project name the model read
    out = clean_answer(_answer(title="PLAN", project_name="TWH UHN Fluoroscopy"), ev, text, org)
    assert out.values["site"] == "Toronto Western Hospital"
    assert any("initials_in_project" in n for n in out.notes)
    # a one-site org project in that name
    out = clean_answer(_answer(title="PLAN", project_name="LOBBY RENEWAL PHASE 2"), ev, text, org)
    assert out.values["site"] == "Princess Margaret Cancer Centre"
    assert any("project_in_answer" in n for n in out.notes)
    # EDDE's whole-text project rule stays the last resort: one project printed -> its site ...
    out = clean_answer(_answer(title="PLAN", project_name="UHN Fluoroscopy"), ev, "LEVEL 4 FLOOR PLATE", org)
    assert out.values["site"] == "Toronto General Hospital"
    assert any("project_named_in_ocr" in n for n in out.notes)
    # ... but never before the title block's own initials (the UHN-000052 case)
    out = clean_answer(_answer(title="PLAN", project_name="TWH UHN Fluoroscopy"), ev, "LEVEL 4 FLOOR PLATE", org)
    assert out.values["site"] == "Toronto Western Hospital"
    # two projects at two sites printed: no site
    out = clean_answer(_answer(title="PLAN", project_name="UHN Fluoroscopy"), ev, text, org)
    assert out.values["site"] is None
    # a site printed by name still wins first (named_in_ocr), as in EDDE
    out = clean_answer(_answer(title="PLAN", project_name="TWH UHN Fluoroscopy"), ev,
                       text + " PRINCESS MARGARET CANCER CENTRE", org)
    assert out.values["site"] == "Princess Margaret Cancer Centre"


def test_no_org_means_only_the_evidence_rule():
    org = load_org_context("")
    assert org.ctx is None and "no org" in org.summary["note"]


def test_jobs_only_from_a_job_numbered_folder():
    from extract.schema import job_cell

    assert job_cell("SO-20260391") == "SO-20260391"
    assert job_cell("SO-20260258 - Baseline Operation Drawings") == "SO-20260258 - Baseline Operation Drawings"
    assert job_cell("G-CP-552 MRL Project, Bunker 11") is None
    assert job_cell("edde_api_test") is None and job_cell(None) is None
    assert job_cell("SO-202603911") is None                          # 9 digits: no job number


def test_doc_type_follows_edde_letter_rule():
    assert wb.doc_type("drawing", 612, 792, "pdf") == "Manual"      # letter page
    # ... unless vision reads a drawing with a sheet number on it: a drawing printed small (SO-20260391 VH-32672)
    assert wb.doc_type("drawing", 792, 612, "pdf", "E301") == "Drawing"
    assert wb.doc_type("other", 792, 612, "pdf", "E301") == "Manual"
    assert wb.doc_type("drawing", 792, 612, "pdf", "None Assigned") == "Manual"
    assert wb.doc_type("drawing", 2592, 1728, "pdf") == "Drawing"
    # a page of notes or a specification on a 36 x 24 in sheet is filed by Echo as a Drawing
    assert wb.doc_type("manual", 2592, 1728, "pdf") == "Drawing"
    assert wb.doc_type("manual", 792, 1224, "pdf") == "Manual"      # 11 x 17: what vision says
    assert wb.doc_type("other", 2592, 1728, "pdf") == "Drawing"
    assert wb.doc_type("manual", 10800, 7200, "raster") == "Drawing"  # a 36 x 24 in scan at 300 DPI


def test_extract_task_end_to_end_workbooks(sheet, tmp_path):
    submit = _answer(title="GENERAL NOTES", authors=["Nobody Ltd"], issue_date_printed="06 2017",
                     issue_date_iso="2017-06-19", summary="Notes sheet.")
    sdk = FakeSDK([
        {"calls": [("view_tile", {"cells": "I9:J10"}), ("pdf_text", {"cells": "I1:J3"})]},
        {"calls": [("submit", {"answer": submit})]},
    ])
    client = VisionClient(_settings(), sdk_client=sdk, run_id="r1")
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "extract_all", str(tmp_path / "run"), max_steps=5)
        text = p.pdf_page.get_text("text")
        ev = verify_extract(res.answer, p, text)
        cleaned = clean_answer(res.answer, ev, text)
        usage = client.ledger.summary()
        raw = wb.raw_row(path=sheet, page=p, answer=res.answer, status=res.status, error=res.error, steps=res.steps,
                         seconds=res.seconds, usage=usage, evidence=ev, cleaned=cleaned, model="fake", run_id="r1",
                         org="")
        clean = wb.cleaned_row(path=sheet, page=p, cleaned=cleaned)
    assert [t["function"]["name"] for t in sdk.requests[0]["tools"]] == ["view_tile", "pdf_text", "submit"]
    assert res.status == "submitted"
    assert "Task: read everything this sheet prints" in json.dumps(sdk.requests[0]["messages"])
    # raw: as read, with the audit
    assert raw["Document #"] == "A-101" and raw["Authors"] == "Nobody Ltd" and raw["Architect 1"] == "Nobody Ltd"
    assert raw["Creation Date"] == "2017-06-19" and raw["vision_evidence_authors"] == "not_printed"
    assert raw["vision_status"] == "submitted" and raw["vision_steps"] == 2 and raw["vision_cad"] > 0
    assert "Nobody Ltd" in raw["vision_blanked_in_cleaned"] and json.loads(raw["vision_answer_json"])["title"]
    assert list(raw) == wb.RAW_COLUMNS
    # cleaned: EDDE's columns, order and formats
    assert list(clean) == CLEANED_COLUMNS
    assert clean["Document #"] == "A-101" and clean["Authors"] == "None Assigned"
    assert clean["Creation Date"] == NO_DATE and clean["Revision Date"] == NO_DATE
    # the 600 x 400 pt test sheet is smaller than letter, but read as a drawing with a sheet number (A-101): a
    # drawing printed small is a Drawing (EDDE's size rule alone would say Manual)
    assert clean["Project"] == "None Assigned" and clean["Document Type"] == "Drawing"
    assert clean["Publishing Status"] == "Published" and clean["Admin Status"] == "Master"
    # QC's fixed values (SO-20260396 / SO-20260391, learning/34); no job folder here, so no Jobs
    assert clean["Markups"] == "No" and clean["HC Available"] == "No" and clean["Jobs"] is None
    assert clean["Markup Revision Contents"] == clean["Markup Revision Type"] == "None Assigned"
    assert clean["Revision Number"] == clean["Revision Name"] == "None Assigned"
    assert clean["Revision Status"] is None                            # an unprinted status stays blank (2026-11-28)
    # no org on baseline-cad-api has Available Revisions; Hardcopy Location is Toronto Zoo's only (2026-12-08)
    assert "Available Revisions" not in clean and "Hardcopy Location" not in clean
    assert "HC Loc or Orig File Name" in CLEANED_COLUMNS and len(CLEANED_COLUMNS) == 30
    assert clean["Unique ID"] == "sheet" and clean["Available Files"] == "sheet.pdf"
    # no engine passed: Disciplines / Buildings stay "None Assigned"; Quality is EDDE's own measure
    assert clean["Disciplines"] == "None Assigned" and clean["Quality"] is None


def test_compare_with_edde_and_labels():
    vision = pd.DataFrame([{**{c: None for c in CLEANED_COLUMNS}, "Unique ID": "UHN-1", "Document #": "A-001",
                            "Description": "COVER SHEET", "Authors": "Acme Ltd;Beta Inc", "Size": "D"}])
    edde = pd.DataFrame([{"Available Files": "UHN-1.pdf", "Document #": "A001", "Description": "COVER",
                          "Authors": "Beta Inc;Acme Ltd", "Size": "D"}])
    labels = {"UHN-1": {"fields": {"document_number": "A-001", "title": "COVER SHEET"}}}
    cmp = wb.compare_frame(vision, edde, labels).set_index("field")
    assert cmp.loc["Document #", "agreement"] == "same" and cmp.loc["Authors", "agreement"] == "same"
    assert cmp.loc["Description", "agreement"] == "different" and cmp.loc["Size", "agreement"] == "same"
    assert cmp.loc["Description", "vision_right"] and not cmp.loc["Description", "edde_right"]
    assert cmp.loc["Site", "agreement"] == "both_blank"
    assert wb.compare_frame(vision, None).iloc[0]["agreement"] == "no_edde_row"


def test_day_equal_to_month_takes_the_year_last_reading():
    """``05/05/25``: day first and month first give the same date, the only other reading is year first. With no
    printed format, no other date on the sheet and no org convention it was left blank (0000-00-00); Echo has the
    year-last date on 12 of 12 such labelled dates (CNT-08965 ... 09009), year first on none (learning/22)."""
    from extract.clean import resolve_date

    iso, why = resolve_date(None, "05/05/25", None)
    assert iso == "2025-05-05" and "day and month" in why
    assert resolve_date(None, "08.08.24", None)[0] == "2024-08-08"
    # what the sheet says still wins: its printed format, its own other dates
    assert resolve_date(None, "05/05/25", "YY/MM/DD")[0] == "2005-05-25"
    assert resolve_date(None, "05/05/25", None, None, "YMD")[0] == "2005-05-25"
    # not for a real three-way or a year-first-or-day-first choice: UHN prints 24/10/18 year first (Echo 2024-10-18)
    assert resolve_date(None, "12-02-19", None)[0] is None
    assert resolve_date(None, "24/10/18", None)[0] is None


def test_a_date_printed_as_month_and_year_is_the_first_of_that_month():
    """``NOVEMBER 2022`` was blanked: no day is printed, so the model's ISO day could not be checked. Echo has the
    1st of the month on 9 of 10 labelled such dates (UHN-000014, 055, 095, 096...101), and EDDE writes the 1st
    (``utils.month_name_date``, copied as ``extract.month_names``). 51 issue dates read so far were month + year."""
    from extract.clean import resolve_date

    assert resolve_date("2022-11-01", "NOVEMBER 2022", None)[0] == "2022-11-01"
    assert resolve_date("2022-11-30", "NOVEMBER 2022", None)[0] == "2022-11-01"   # a day the sheet does not print
    assert resolve_date(None, "Feb 2021", None)[0] == "2021-02-01"
    assert resolve_date(None, "November, 2021", None)[0] == "2021-11-01"
    assert resolve_date(None, "SEPT. 2000", None)[0] == "2000-09-01"
    # Spanish and French month names, as EDDE reads them (Coca-Cola, Mexico)
    assert resolve_date(None, "DICIEMBRE / 2011", None)[0] == "2011-12-01"
    assert resolve_date(None, "AGOSTO 2014", None)[0] == "2014-08-01"
    assert resolve_date(None, "21 DE JUNIO 2010", None)[0] == "2010-06-21"
    # numbers only still name no month for sure, and a date in the future is no issue date
    assert resolve_date("2017-06-01", "06 2017", None)[0] is None
    assert resolve_date(None, "MARCH 2099", None)[0] is None


# --- SO-20260396 (toh, Elekta vendor sheets), 2026-12-02: learning/30 ---------------------------------------


def _elekta_sheet(tmp_path):
    """An Elekta title block as its text layer has it: the revision table (REV, BY initials, dd/mm/yy date,
    description), the drawing number in two pieces and the sheet code printed on its own beside the title."""
    import fitz

    path = str(tmp_path / "elekta.pdf")
    doc = fitz.open()
    page = doc.new_page(width=600, height=400)
    lines = [((300, 280), "REV   BY   DATE   REVISION DESCRIPTION"),
             ((300, 292), "A   CM   12/05/23   FINAL DRAWINGS - FIRST ISSUE"),
             ((300, 304), "B   CM   13/06/23   ARCHITECTURE UPDATED"),
             ((300, 316), "C   CM   03/10/23   CONTROL ROOM UPDATED"),
             ((300, 340), "ELEKTA LIMITED"),
             ((300, 352), "THE OTTAWA HOSPITAL CANCER CENTRE"),
             ((300, 364), "003750"),
             ((360, 364), "-ELK-XX-XX-DR-E.10"),
             ((40, 360), "E.10"),
             ((40, 372), "Non - Compliant Power Schematic")]
    for (x, y), s in lines:
        page.insert_text((x, y), s, fontsize=8)
    doc.save(path)
    doc.close()
    with open_page(path) as p:
        return p.pdf_page.get_text("text"), p.pdf_page.get_text("words")


def _elekta_answer(**kw):
    a = _answer(document_number="003750-ELK-XX-XX-DR-E.10", title="Non - Compliant Power Schematic",
                revision_number="C", revision_name="CONTROL ROOM UPDATED", revision_date_printed="03/10/23",
                revision_date_iso="2023-10-03", client="THE OTTAWA HOSPITAL CANCER CENTRE",
                authors=["ELEKTA LIMITED"])
    a.update(kw)
    return a


def _toh_org():
    import field_corrections as fc
    from extract.clean import OrgContext

    ctx = fc.FieldCorrectionContext(
        site_names=["Civic Campus", "General Campus", "User Admin Training Site", "University of Ottawa Heart Institute",
                    "Queensway Carleton Hospital"],
        authors=fc.build_author_index([{"name": "Elekta, Inc", "document_count": 17, "sites": {"General Campus": 17}},
                                       {"name": "Cleland Jardine Engineering Ltd", "document_count": 40,
                                        "sites": {"General Campus": 40}},
                                       # toh draws in-house too, but its name in the client line is no authorship
                                       {"name": "The Ottawa Hospital", "document_count": 112,
                                        "sites": {"Civic Campus": 104, "General Campus": 7}}]),
        # Echo has a toh project named after the org itself, filed under its training site
        projects=[{"name": "THE OTTAWA HOSPITAL", "document_count": 7, "sites": {"User Admin Training Site": 7}}],
        org_db="toh")
    # toh's location tree (baseline-cad-api /taxonomy, 2026-12-03): the Cancer Center is a building of General
    # Campus; Queensway Carleton has a building "Cancer Centre" of its own
    buildings = [("The Ottawa Hospital Cancer Center", "General Campus"), ("Main", "General Campus"),
                 ("None Assigned", "General Campus"), ("Cancer Centre", "Queensway Carleton Hospital")]
    return OrgContext(org="toh", ctx=ctx, buildings=buildings)


def test_the_revision_mark_is_a_number_or_one_letter_never_the_by_initials(tmp_path):
    """GEN-07332..07371: the row prints ``C  CM  03/10/23  CONTROL ROOM UPDATED``; EDDE's row rule took ``CM`` (the
    BY column, next to the date) as the mark. A revision mark is a number or one letter (Echo: 197,345 of the
    marks are; the rest are mostly words like Stamped / N/A)."""
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(), {"has_text": True}, text, pdf_words=words)
    assert c.values["revision_number"] == "C"
    blank = clean_answer(_elekta_answer(revision_number=None), {"has_text": True}, text, pdf_words=words)
    assert blank.values["revision_number"] == "C"


def test_revision_dates_in_sequence_settle_the_date_order(tmp_path):
    """``03/10/23`` alone could be 2003-10-23, 2023-03-10 or 2023-10-03, and the sheet's ``13/06/23`` could be
    year-first too. Rows A, B, C dated 12/05/23, 13/06/23, 03/10/23 run in order only day-first."""
    from extract.clean import revision_sequence_order

    rows = "A CM 12/05/23 FIRST ISSUE\nB CM 13/06/23 UPDATED\nC CM 03/10/23 CONTROL ROOM UPDATED"
    assert revision_sequence_order("03/10/23", rows) == "DMY"
    assert revision_sequence_order("03/10/23", "B 13/06/23\nC 03/10/23") is None  # two dates settle nothing
    assert revision_sequence_order("2023-10-03", rows) is None  # not the shape of the table's dates
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(), {"has_text": True}, text, pdf_words=words)
    assert c.values["revision_date_iso"] == "2023-10-03"


def test_a_document_number_printed_in_pieces_is_the_sheet_code_printed_on_its_own(tmp_path):
    """GEN-07363: the model read ``003750-ELK-XX-XX-DR-E.10``, printed as ``003750`` and ``-ELK-XX-XX-DR-E.10``,
    so the evidence rule blanked it. The sheet code ``E.10`` is printed on its own line beside the title, and
    Echo files toh's Elekta sheets by that code (C1, A1, E2a...)."""
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(), {"has_text": True, "document_number": "not_printed"}, text, pdf_words=words)
    assert c.values["document_number"] == "E.10"
    # a last part that is only a number is no sheet code
    c = clean_answer(_elekta_answer(document_number="003750-ELK-XX-XX-DR-10"),
                     {"has_text": True, "document_number": "not_printed"}, text + "\n10", pdf_words=words)
    assert c.values["document_number"] is None
    ev = {"has_text": True, "document_number": "not_printed"}
    # ... unless the full number is printed, in pieces: GEN-07332, the coversheet, prints 003750 and
    # -ELK-XX-XX-DR-00.00, and 00.00 on its own
    cover = "Coversheet\n003750\nELEKTA UNITY MR LINAC\n-ELK-XX-XX-DR-00.00\n00.00"
    c = clean_answer(_answer(document_number="003750-ELK-XX-XX-DR-00.00", title="Coversheet"), ev, cover)
    assert c.values["document_number"] == "00.00"
    # GEN-07345: the number field prints -ELK-XX-XX-DR-A.10 (copied from GEN-07344, A.10 Supplementary Design
    # Details); the code beside the title, and the coversheet register, say A.11: the sheet's own code wins
    a11 = "003750\n-ELK-XX-XX-DR-A.10\nA.11\nInstallation A-Frame Exclusion Zone"
    c = clean_answer(_answer(document_number="003750-ELK-XX-XX-DR-A.10", title="Installation A-Frame Exclusion Zone"),
                     ev, a11)
    assert c.values["document_number"] == "A.11"
    assert any("A.10" in n and "A.11" in n for n in c.notes)


def test_a_printed_building_of_the_org_gives_its_site(tmp_path):
    """toh's Echo has a project named "THE OTTAWA HOSPITAL" (7 drawings, User Admin Training Site); found inside
    the printed client "THE OTTAWA HOSPITAL CANCER CENTRE" it wrote that training site on 40 Elekta sheets. The
    org's own name is no project evidence. The printed client names toh's building "The Ottawa Hospital Cancer
    Center", which is under General Campus (/taxonomy): the site is General Campus. Until 2026-12-03 the building
    itself was written as the Site, which is none of toh's sites: the wizard's upload check rejects it, and QC
    wrote General Campus on all 40 (SO-20260396)."""
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(), {"has_text": True}, text, _toh_org(), pdf_words=words)
    assert c.values["site"] == "General Campus"
    assert any("site_of_printed_building" in n for n in c.notes)
    # an org site the sheet does not print loses to the building it does print (GEN-07346, second run: the model
    # wrote "University of Ottawa Heart Institute")
    c = clean_answer(_elekta_answer(site="University of Ottawa Heart Institute"),
                     {"has_text": True, "site": "not_printed"}, text, _toh_org(), pdf_words=words)
    assert c.values["site"] == "General Campus"
    # the building read into Site in capitals gives the same site (14 of 39 sheets, second run)
    c = clean_answer(_elekta_answer(site="THE OTTAWA HOSPITAL CANCER CENTRE"), {"has_text": True}, text, _toh_org(),
                     pdf_words=words)
    assert c.values["site"] == "General Campus"
    # the org alone, or another firm, names no building and so no site
    for client in ("THE OTTAWA HOSPITAL", "ELEKTA LIMITED"):
        c = clean_answer(_elekta_answer(client=client), {"has_text": True}, text, _toh_org(), pdf_words=words)
        assert c.values["site"] is None


def test_site_of_printed_building_needs_one_named_building_of_one_site():
    from extract.clean import site_of_printed_building

    tree = _toh_org().buildings
    assert site_of_printed_building(["THE OTTAWA HOSPITAL CANCER CENTRE"], tree) == (
        "General Campus", "The Ottawa Hospital Cancer Center")
    # the longer name holds Queensway's "Cancer Centre": General Campus, not both sites
    assert site_of_printed_building(["The Ottawa Hospital Cancer Center"], tree)[0] == "General Campus"
    assert site_of_printed_building(["QUEENSWAY CARLETON HOSPITAL - CANCER CENTRE"], tree)[0] == (
        "Queensway Carleton Hospital")
    # a one-word building and a placeholder node name nothing on their own; nor does a word inside another word
    assert site_of_printed_building(["MAIN", "NONE ASSIGNED"], tree) is None
    assert site_of_printed_building(["CANCER CENTREVILLE"], tree) is None
    assert site_of_printed_building([None, ""], tree) is None
    # two buildings of two sites printed: no site
    two = tree + [("Heart Institute Annex", "University of Ottawa Heart Institute")]
    assert site_of_printed_building(["THE OTTAWA HOSPITAL CANCER CENTRE / HEART INSTITUTE ANNEX"], two) is None


def test_site_is_one_of_the_org_sites_or_blank():
    """Echo has no Site outside the org's own list, and the wizard's upload check rejects any other value, letter
    case included. A new client (no site list yet) keeps the value as read."""
    import field_corrections as fc
    from extract.clean import OrgContext

    org = _toh_org()
    c = clean_answer(_answer(site="TORONTO WESTERN HOSPITAL"), {"has_text": False}, "", org)
    assert c.values["site"] is None
    assert any("not one of the org's sites" in b for b in c.blanked)
    c = clean_answer(_answer(site="GENERAL CAMPUS"), {"has_text": False}, "", org)
    assert c.values["site"] == "General Campus"
    new_client = OrgContext(org="newco", ctx=fc.FieldCorrectionContext(site_names=[], org_db="newco"))
    c = clean_answer(_answer(site="TORONTO WESTERN HOSPITAL"), {"has_text": False}, "", new_client)
    assert c.values["site"] == "TORONTO WESTERN HOSPITAL"


def test_a_project_named_after_the_org_still_gives_its_real_site():
    """coca_cola's Echo project "COCA-COLA DE MEXICO" (EDDE counts it as the org's own name) has 342 of 346
    drawings at Ruben Dario, where Echo files Coca-Cola Mexico's sheets (JAN7071, a scan). Only a training / test
    site is never inferred, and the org's name plus a country is no facility."""
    import field_corrections as fc
    from extract.clean import OrgContext, org_facility

    ctx = fc.FieldCorrectionContext(
        site_names=["Ruben Dario", "Atlanta Office Complex"],
        projects=[{"name": "COCA-COLA DE MEXICO", "document_count": 346, "sites": {"Ruben Dario": 342}}],
        org_db="coca_cola")
    a = _answer(client="COCA-COLA de MEXICO", project_name="COCA-COLA de MEXICO", project_number="MEX-05151")
    c = clean_answer(a, {"has_text": False}, "", OrgContext(org="coca_cola", ctx=ctx))
    assert c.values["site"] == "Ruben Dario"
    assert org_facility("COCA-COLA de MEXICO", "coca_cola") is None
    assert org_facility("THE OTTAWA HOSPITAL CANCER CENTRE", "toh") == "THE OTTAWA HOSPITAL CANCER CENTRE"


def test_an_author_printed_on_the_sheet_keeps_its_own_company_type(tmp_path):
    """The sheet prints ELEKTA LIMITED; the org list's "Elekta, Inc" is another Elekta company (Inc, not
    Limited). Printed in the text layer, the sheet wins: "Elekta Limited". A name read only from a logo still
    takes the org's spelling (Cleland Jardine Engineering Inc. -> Ltd)."""
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(), {"has_text": True}, text, _toh_org(), pdf_words=words)
    assert c.values["authors"] == ["Elekta Limited"]
    logo = clean_answer(_elekta_answer(authors=["Cleland Jardine Engineering Inc."]), {"has_text": True}, text,
                        _toh_org(), pdf_words=words)
    assert logo.values["authors"] == ["Cleland Jardine Engineering Ltd"]
    # no author read (GEN-07356, second run): the org firm printed on a line of its own with its company type
    none_read = clean_answer(_elekta_answer(authors=[]), {"has_text": True}, text, _toh_org(), pdf_words=words)
    assert none_read.values["authors"] == ["Elekta Limited"]
    # a firm under a form label is a role, not the author: CN Tower submittals print "Submitted To: / Superkul Inc."
    # and "Reviewed By: / Superkul Inc." (the architect reviewing; 5 sheets of the stored sets)
    from extract.clean import org_firm_printed_alone

    index = _toh_org().ctx.authors
    assert org_firm_printed_alone("Reviewed By:\nELEKTA LIMITED\nReviewed On:", index, "toh") is None
    assert org_firm_printed_alone("REVISION DESCRIPTION\nELEKTA LIMITED\nMEDICAL FACILITIES DESIGN", index, "toh") \
        == "Elekta Limited"


ELEKTA_REVISION_CELLS = ("REV ISSUED\nBY\nDATE\nREVISION DESCRIPTION\nA\nCM\n12/05/23\nFINAL DRAWINGS - FIRST ISSUE\n"
                         "B\nCM\n13/06/23\nARCHITECTURE UPDATED. CRANE\nWALL SETTING OUT REVISED.\n"
                         "C\nCM\n03/10/23\nCONTROL ROOM UPDATED\n01 Architectural\nA\n02\nTreatment Room Layout")


def test_the_latest_revision_row_of_the_table_is_the_revision():
    """GEN-07336 (first run) and GEN-07361 (second run) print rows A 12/05/23, B 13/06/23, C 03/10/23; the model read
    row A. A later row of the same table, with a mark over its date, is the sheet's revision (learning/30)."""
    a = _answer(revision_number="A", revision_date_printed="12/05/23", revision_date_iso="2023-05-12",
                revision_name="FINAL DRAWINGS - FIRST ISSUE")
    c = clean_answer(a, {"has_text": True}, ELEKTA_REVISION_CELLS)
    assert (c.values["revision_number"], c.values["revision_date_iso"], c.values["revision_name"]) == \
        ("C", "2023-10-03", "CONTROL ROOM UPDATED")
    # the latest row read: nothing changes
    a = _answer(revision_number="C", revision_date_printed="03/10/23", revision_date_iso="2023-10-03",
                revision_name="CONTROL ROOM UPDATED")
    c = clean_answer(a, {"has_text": True}, ELEKTA_REVISION_CELLS)
    assert c.values["revision_number"] == "C" and not any("later revision row" in n for n in c.notes)
    # marks and dates must run the same way: CN Tower's rev 1 06.08.2021 / rev 2 01.10.2021, read month first, put
    # rev 1 last; the marks say otherwise, so nothing changes (7 CNT sheets of the stored sets went wrong without it)
    cnt = "Date\nIssue/Revision\n1\n06.08.2021\nIssued for Building Permit\n2\n01.10.2021\nIssued for Construction"
    c = clean_answer(_answer(revision_number="2", revision_date_printed="01.10.2021", revision_date_iso="2021-01-10",
                             revision_name="Issued for Construction", date_format_printed="MM.DD.YYYY"),
                     {"has_text": True}, cnt)
    assert c.values["revision_number"] == "2"
    # a row added later on one line: UHN-000049 prints rows 1-6 cell by cell and "7  2023-02-02  AS-BUILT" (red)
    uhn = ("REVISION / DRAWING ISSUE\nREVIEW\n1\n2021-07-21\nISSUED FOR 100% DD\n2\n2021-09-10\nISSUED FOR COSTING\n"
           "3\n2021-10-04\nISSUED FOR TENDER/PERMIT REVIEW\n6\n2022-02-03\nISSUED FOR CONSTRUCTION\n"
           "TORONTO WESTERN HOSPITAL SITE PLAN\n7             2023-02-02      AS-BUILT")
    c = clean_answer(_answer(revision_number="3", revision_date_printed="2021-10-04", revision_date_iso="2021-10-04",
                             revision_name="ISSUED FOR TENDER/PERMIT REVIEW"), {"has_text": True}, uhn)
    assert (c.values["revision_number"], c.values["revision_date_iso"], c.values["revision_name"]) == \
        ("7", "2023-02-02", "AS-BUILT")
    # dates without a mark over them (a plot stamp, notes) are no revision rows
    loose = "PLOTTED\n12/05/23\nNOTES\n03/10/23\nSEE SPEC"
    c = clean_answer(_answer(revision_number="A", revision_date_printed="12/05/23", revision_date_iso="2023-05-12",
                             revision_name="FIRST ISSUE"), {"has_text": True}, loose)
    assert c.values["revision_number"] == "A"


def test_a_document_number_never_starts_with_a_dash():
    """GEN-07333 / 07370 (third run): the model read only the tail of the split number, ``-ELK-XX-XX-DR-G.01``."""
    c = clean_answer(_answer(document_number="-ELK-XX-XX-DR-G.01"), {"has_text": True},
                     "003750\n-ELK-XX-XX-DR-G.01\nG.01\nGeneral Arrangement")
    assert c.values["document_number"] == "G.01"


def test_a_revision_row_that_only_says_what_changed_is_no_status(tmp_path):
    """GEN-07332..07371: the revision row "CONTROL ROOM UPDATED" mapped to toh's status "Updated"; it says what
    changed, and the sheet's DRAWING STATUS box prints FINAL. A row of change sentences gives way to a printed
    status the org's list knows; an issue phrase ("ISSUED FOR TENDER") still comes first."""
    from extract.clean import is_change_description

    org = _toh_org()
    org.ctx.revision_statuses = [{"name": "Updated", "document_count": 40}, {"name": "Final", "document_count": 40},
                                 {"name": "Revised", "document_count": 2304}, {"name": "Tender", "document_count": 1988}]
    text, words = _elekta_sheet(tmp_path)
    c = clean_answer(_elekta_answer(revision_status="FINAL"), {"has_text": True}, text, org, pdf_words=words)
    assert c.values["revision_status"] == "Final"
    # no printed status: the row's wording still names one, as before
    c = clean_answer(_elekta_answer(revision_status=None), {"has_text": True}, text, org, pdf_words=words)
    assert c.values["revision_status"] == "Updated"
    # the model did not read the status box, but the text layer prints the one org status on a line of its own
    # (GEN-07349, third run)
    c = clean_answer(_elekta_answer(revision_status=None), {"has_text": True}, text + "\nDRAWING STATUS\nFINAL", org,
                     pdf_words=words)
    assert c.values["revision_status"] == "Final"
    # a notes heading "GENERAL" (toh has a status General) is no status line (GEN-07352, the 129-PDF run)
    org.ctx.revision_statuses.append({"name": "General", "document_count": 583})
    c = clean_answer(_elekta_answer(revision_status=None), {"has_text": True},
                     text + "\nGENERAL\nNOTES APPLY\nDRAWING STATUS\nFINAL", org, pdf_words=words)
    assert c.values["revision_status"] == "Final"
    assert is_change_description("ARCHITECTURE UPDATED. CRANE WALL SETTING OUT REVISED. TECHNICAL ROOM MODIFIED.")
    assert not is_change_description("ISSUED FOR TENDER")
    assert not is_change_description("REVISED")
    assert not is_change_description("REVISED PER BULLETIN 3")


def test_an_author_cell_has_no_comma_before_the_company_type():
    from extract.clean import author_display

    assert author_display("Elekta, Inc") == "Elekta Inc"
    assert author_display("Smith, Jones & Partners, Ltd.") == "Smith, Jones & Partners Ltd."
    assert author_display("Arbaum Architects") == "Arbaum Architects"


def test_a_summary_loses_only_the_list_item_with_an_unprinted_term():
    """GEN-07327: one sentence, one item says "MRI" (the sheet prints MR): the whole summary was blanked."""
    from extract.summary_check import check_summary

    text = ("ELECTRICAL DETAILS BUNKER 11 GENERAL CAMPUS EMERGENCY LIGHT CONTROL RELAY AUTOMATIC DOOR OPERATION "
            "NURSE CALL INTERCONNECTION GROUND BAR")
    ans = {"title": "DETAILS", "site": "General Campus"}
    s = ("Electrical details for Bunker 11 at the General Campus, including MRI control-room and machine-room "
         "interfaces, emergency lighting control, automatic door operation, nurse-call interconnection, and "
         "grounding details.")
    r = check_summary(s, text, ans, True)
    assert r["kept"] == ("Electrical details for Bunker 11 at the General Campus, including emergency lighting "
                         "control, automatic door operation, nurse-call interconnection, and grounding details.")
    # the main clause itself unprinted: the sentence goes, as before; with nothing left, the fields' summary
    assert check_summary("Siemens MRI suite.", text, ans, True)["status"] == "from_fields"
    # lists that are not plain "including a, b, and c" lose the sentence, as before (the live 99: comma splits
    # broke BENZ-007727's "thermostat, CO2 sensor, ... locations, with ..." and MEX-03780's nested list)
    first = "Electrical details for Bunker 11 at the General Campus."
    benz = first + (" The sheet documents nurse call, CO2 sensor, ground bar, and NO2 sensor locations, with access-door"
                    " requirements for emergency light control.")
    assert check_summary(benz, text, ans, True)["kept"] == first
    mex = first + (" It covers relays, including 3-phase and single-phase boards with nurse call, ground bar, and"
                   " emergency light control.")
    assert check_summary(mex, text, ans, True)["kept"] == first
    # GEN-07292 (re-read): the list hangs on "around", not on "showing"; "showing control rooms, and adjacent
    # corridors" said something else
    cyber = first + (" It shows relays, showing piping demolition around the Cyberknife, nurse call, and ground bar.")
    assert check_summary(cyber, text, ans, True)["kept"] == first


def test_a_summary_that_says_more_than_the_title_is_not_padded_with_headings():
    """GEN-07283 / 07291 / 07314: good summaries got the title block's headings pasted on in capitals."""
    from extract.summary_check import check_summary

    title = "BUNKER #11 BASEMENT - HEATING AND COOLING NEW WORK"
    s = ("Basement heating and cooling new work for Bunker #11 at the General Campus, showing general heating "
         "and cooling piping, equipment connections, and a pipe routing detail.")
    ans = {"title": title, "site": "General Campus",
           "key_details": ["BUNKER #11 - BASEMENT - HEATING AND COOLING - NEW WORK",
                           "BUNKER #11 - BASEMENT PIPE ROUTING DETAIL", "KEY PLAN: LEVEL 1"]}
    text = title + "\nGENERAL CAMPUS\n" + "\n".join(ans["key_details"])
    assert check_summary(s, text, ans, True)["kept"] == s


def test_companion_files_same_name_or_a_covering_range():
    from extract.workbooks import companion_files

    names = ["GEN-07306.dwg", "GEN-07306-07311.dwg", "GEN-07306.pdf", "GEN-0730-0731.dwg", "OTHER-07306.dwg",
             "gen-07280-07282.DWG", "file_tracking.xlsx"]
    assert companion_files("GEN-07306.pdf", names) == ["GEN-07306.dwg", "GEN-07306-07311.dwg"]
    assert companion_files("sub/GEN-07281.pdf", names) == ["gen-07280-07282.DWG"]
    assert companion_files("GEN-07312.pdf", names) == []
    assert companion_files("A-101.pdf", ["A-101.dwg", "A-100-102.dwg"]) == ["A-101.dwg", "A-100-102.dwg"]
    assert companion_files("A-101.pdf", ["A-100-1020.dwg"]) == []  # digit counts differ: no range


def test_a_profession_word_before_the_firm_name_still_finds_the_org_author():
    """hpha's logo sets "architects" above TILLMANN RUTH ROBINSON; the model reads "architects TILLMANN RUTH ROBINSON
    inc.", which matched none of hpha's authors: it was dropped beside WalterFedy (32 sheets) or kept as read (34);
    hpha has "Tillmann Ruth Robinson Architects" (SO-20260400, 2026-12-04)."""
    import field_corrections as fc
    from extract.clean import OrgContext, generic_words_moved

    assert generic_words_moved("architects TILLMANN RUTH ROBINSON inc.") == "TILLMANN RUTH ROBINSON architects inc."
    assert generic_words_moved("Consulting Engineers Smith Ltd") == "Smith Consulting Engineers Ltd"
    assert generic_words_moved("TILLMANN RUTH ROBINSON inc.") is None
    assert generic_words_moved("The Walter Group") is None
    assert generic_words_moved("Architects Inc") is None
    ctx = fc.FieldCorrectionContext(
        site_names=["Stratford General Hospital"], org_db="hpha",
        authors=fc.build_author_index([{"name": "Tillmann Ruth Robinson Architects", "document_count": 300,
                                        "sites": {"Stratford General Hospital": 300}},
                                       {"name": "Walterfedy", "document_count": 200,
                                        "sites": {"Stratford General Hospital": 200}}]))
    org = OrgContext(org="hpha", ctx=ctx)
    for authors in (["architects TILLMANN RUTH ROBINSON inc."], ["architects TILLMANN RUTH ROBINSON inc.", "WalterFedy"]):
        c = clean_answer(_answer(authors=authors), {"has_text": False}, "", org)
        assert "Tillmann Ruth Robinson Architects" in c.values["authors"], authors
    c = clean_answer(_answer(authors=["architects TILLMANN RUTH ROBINSON inc.", "WalterFedy"]), {"has_text": False}, "",
                     org)
    assert c.values["authors"] == ["Tillmann Ruth Robinson Architects", "Walterfedy"]


# ---------- 2026-12-22: a scan's summary is checked against the Buildings pass's OCR text ----------

def test_a_scans_summary_is_checked_against_its_ocr_text():
    # SO-20260397: 267 of 287 scan summaries were never checked (no text layer: only the agent's own fields), and
    # true details were cut ("HOSPITAL" missing from the fields left GEN-07421's summary empty). The Read OCR text
    # the Buildings pass already has is evidence like a text layer
    from extract.summary_check import check_summary
    ocr = "CHASSIS ADDITION AND RENOVATION\nOTTAWA GENERAL HOSPITAL\nPERSPECTIVE"
    ans = {"title": "CHASSIS ADDITION AND RENOVATION"}
    s = "Perspective drawing of the CHASSIS ADDITION AND RENOVATION at OTTAWA GENERAL HOSPITAL."
    assert check_summary(s, "", ans, False)["status"] == "from_fields"  # nothing to check against: the fields
    r = check_summary(s, "", ans, False, ocr_text=ocr)
    assert (r["status"], r["kept"], r["proof"]) == ("grounded", s, "ocr")
    r = check_summary(s + " It shows the Siemens MRI suite.", "", ans, False, ocr_text=ocr)
    assert (r["status"], r["kept"], r["proof"]) == ("partly_dropped", s, "ocr")
    assert check_summary(s, "TEXT LAYER", ans, True, ocr_text=ocr).get("proof") == "text layer"


def test_a_cleaned_scans_summary_is_rechecked_once_its_ocr_text_is_there():
    from extract.clean import Cleaned, summary_from_ocr
    from extract.summary_check import check_summary
    answer = {"title": "CHASSIS ADDITION AND RENOVATION",
              "summary": "Perspective drawing of the CHASSIS ADDITION AND RENOVATION at OTTAWA GENERAL HOSPITAL."}
    c = Cleaned({"summary": None, "key_details": []})
    c.summary_check = check_summary(answer["summary"], "", answer, False)
    c.blanked.append("summary: not supported ['HOSPITAL']")
    summary_from_ocr(c, answer, "CHASSIS ADDITION AND RENOVATION\nOTTAWA GENERAL HOSPITAL")
    assert c.values["summary"] == answer["summary"]
    assert c.summary_check["status"] == "grounded" and c.summary_check["proof"] == "ocr"
    assert not any(b.startswith("summary:") for b in c.blanked)
    # tidied as every cleaned summary is (EDDE's text tidy: 2" is written 2 inches)
    a2 = {"title": "LAB AIR", "summary": 'Plan drawing for the 2" lab air system at OTTAWA GENERAL HOSPITAL.'}
    c3 = Cleaned({"summary": "Plan drawing for the 2 inches lab air system at OTTAWA GENERAL HOSPITAL.", "key_details": []})
    c3.summary_check = check_summary(a2["summary"], "", a2, False)
    summary_from_ocr(c3, a2, 'LAB AIR 2" OTTAWA GENERAL HOSPITAL')
    assert c3.values["summary"] == "Plan drawing for the 2 inches lab air system at OTTAWA GENERAL HOSPITAL."
    # no OCR text: nothing changes
    c2 = Cleaned({"summary": "x", "key_details": []}); c2.summary_check = {"status": "image_only"}
    summary_from_ocr(c2, answer, "")
    assert c2.values["summary"] == "x" and c2.summary_check == {"status": "image_only"}


def test_the_raw_workbook_says_what_each_summary_was_checked_against():
    from extract.workbooks import RAW_COLUMNS
    assert RAW_COLUMNS.index("vision_summary_proof") == RAW_COLUMNS.index("vision_summary_status") + 1


def test_the_summary_prompt_keeps_to_what_the_sheet_prints():
    # 2026-12-21 review: "patient bays" where the sheet prints BAY, "structural ... brace loads" on a sheet that
    # says neither, and a Level 7 plan "records deficiency drawings and issuance" (its revision rows)
    from agent.prompts import EXTRACT_ALL
    assert "revision rows" in EXTRACT_ALL and "not what the sheet shows" in EXTRACT_ALL
    assert "a word the sheet does not print" in EXTRACT_ALL


# ---------- 2026-12-22: a summary claims only what the sheet prints, and always makes sense ----------

def test_a_claim_the_sheet_does_not_print_leaves_its_list():
    # HPHA-06848 said "patient bays" where the sheet prints BAY: a lower-case claim was never checked
    from extract.summary_check import check_summary
    text = "PARTIAL LEVEL 4 LIGHTING LAYOUT\nPHARMACY & CHEMOTHERAPY\nOFFICE\nBAY 4\nSTOR\nWR"
    ans = {"title": "PARTIAL LEVEL 4 LIGHTING LAYOUT", "project_name": "Pharmacy & Chemotherapy"}
    s = "Partial Level 4 lighting layout for the Pharmacy & Chemotherapy area, including offices, patient bays, storage and washrooms."
    r = check_summary(s, text, ans, True)
    assert r["kept"] == "Partial Level 4 lighting layout for the Pharmacy & Chemotherapy area, including offices, storage, and washrooms."
    assert r["status"] == "partly_dropped" and "patient" in r["unsupported"]


def test_abbreviations_word_forms_and_the_sheet_numbers_discipline_print_a_word():
    from extract.summary_check import check_summary
    text = "E-201\nLEVEL 3 POWER PLAN\nELEC ROOM\nWR 3-676\nREMOVE EXISTING FIXTURES"
    ans = {"document_number": "E-201", "title": "LEVEL 3 POWER PLAN"}
    s = "Electrical power plan for Level 3, showing the electrical room, washroom 3-676 and the removal of existing fixtures."
    r = check_summary(s, text, ans, True)
    assert (r["status"], r["kept"]) == ("grounded", s)


def test_a_scan_with_nothing_to_check_against_gets_a_summary_from_its_fields():
    # a scan with no OCR text: the model's own sentences can not be checked, so the summary says what the fields say
    from extract.summary_check import check_summary
    ans = {"title": "MECHANICAL ROOM PLAN LEVEL 0 BLOCK A", "site": "Ottawa General Hospital", "revision_status": "AS-BUILT"}
    s = "Mechanical room plan for Level 0, Block A at Ottawa General Hospital, showing air-handling equipment and louvers."
    r = check_summary(s, "", ans, False)
    assert r["status"] == "from_fields" and r["proof"] == "vision_fields"
    assert r["kept"] == "Mechanical room plan level 0 block A at Ottawa General Hospital, marked as-built."


def test_a_summary_that_keeps_nothing_is_written_from_its_fields_and_printed_details():
    from extract.summary_check import check_summary
    text = "ELECTRICAL DRAWING LIST AND LEGEND\nSTRATFORD GENERAL HOSPITAL\nELECTRICAL LEGEND\nGENERAL DRAWING NOTES\nE001"
    ans = {"title": "ELECTRICAL DRAWING LIST AND LEGEND", "site": "Stratford General Hospital", "document_number": "E001",
           "key_details": ["ELECTRICAL LEGEND", "GENERAL DRAWING NOTES", "SIEMENS PANEL SCHEDULE"]}
    r = check_summary("Covers patient monitoring and nurse call wiring for the oncology unit.", text, ans, True)
    assert r["status"] == "from_fields"
    assert r["kept"] == ("Electrical drawing list and legend at Stratford General Hospital. "
                         "It lists the electrical legend and general drawing notes.")


def test_a_summary_whose_first_sentence_goes_leads_with_the_fields():
    # HPHA-06927 kept only "The scope includes hospital sign, ...": a second sentence with nothing before it
    from extract.summary_check import check_summary
    text = "SITE PLAN LIGHTING\nST. MARY'S MEMORIAL HOSPITAL\nHOSPITAL SIGN\nLIGHT STANDARD\nFLOOD LIGHT\nWALL PACK RETROFIT"
    ans = {"title": "SITE PLAN LIGHTING", "site": "St. Mary's Memorial Hospital"}
    s = ("Site plan lighting for St. Mary's Memorial Hospital, showing the hospital grounds. "
         "The scope includes hospital sign, light standard, flood light and wall pack retrofits.")
    r = check_summary(s, text, ans, True)
    assert r["kept"] == ("Site plan lighting at St. Mary's Memorial Hospital. "
                         "The scope includes hospital sign, light standard, flood light and wall pack retrofits.")


def test_a_list_cut_to_two_items_reads_as_two():
    from extract.summary_check import check_summary
    text = "BASEMENT PLUMBING PLAN\nSTORM\nLABORATORY SERVICE"
    s = "Basement plumbing plan, including sanitary, storm and laboratory service layouts."
    r = check_summary(s, text, {"title": "BASEMENT PLUMBING PLAN"}, True)
    assert r["kept"] == "Basement plumbing plan, including storm and laboratory service layouts."


def test_a_summary_from_the_fields_reads_as_a_sentence():
    from extract.summary_claims import fields_summary, plain_case, name_case
    assert plain_case("AHU-1 & EF-2 AIR FLOW SCHEMATIC") == "AHU-1 & EF-2 air flow schematic"
    assert plain_case("SECOND FLOOR PLAN (EAST) H.V.A.C") == "second floor plan (east) H.V.A.C"
    assert name_case("OTTAWA HOSPITAL 7th FLOOR 40 BED UNITS") == "Ottawa Hospital 7th Floor 40 Bed Units"
    assert name_case("MRL PROJECT, BUNKER 11 TOH, GENERAL CAMPUS CP 552") == "MRL Project, Bunker 11 TOH, General Campus CP 552"
    assert name_case("HPHA PHARMACY & CHEMOTHERAPY CLINIC") == "HPHA Pharmacy & Chemotherapy Clinic"
    # no firm, stamp, note sentence or dimension listed; no "for the THE ..."
    assert fields_summary("VALVE SCHEDULE", "THE OTTAWA HOSPITAL", None, "AS-BUILT",
                          ["HONEYWELL LIMITED", "ISSUED FOR CONSTRUCTION", "We will be using LED light.",
                           "DETAIL A N.T.S", "VALVE TAG LEGEND"]) == (
        "Valve schedule for the Ottawa Hospital project, marked as-built. It lists the valve tag legend.")
    assert fields_summary("AUX. CAR STATION, ELE. NO: 1 & 2", "OTTAWA GENERAL HOSPITAL.") == (
        "Drawing of aux. car station, ele. no: 1 & 2 for the Ottawa General Hospital project.")


def test_a_list_whose_dropped_item_holds_the_rest_is_not_cut_apart():
    # GEN-07500 became "showing C, D and E": the dropped item was "routing among Blocks B" and C, D, E were its
    from extract.summary_check import check_summary
    text = "SCHEMATIC TUBING RISER\nOTTAWA GENERAL HOSPITAL\nBLOCK B C D E\nRECEPTION\nNURSES STATION\nRECOVERY\nCLINIC"
    s = ("Schematic tubing riser for Ottawa General Hospital, showing control-station connections and routing among "
         "Blocks B, C, D and E, including reception, nurses station, recovery and clinic locations.")
    r = check_summary(s, text, {"title": "SCHEMATIC TUBING RISER", "site": "Ottawa General Hospital"}, True)
    assert "showing C" not in (r["kept"] or "")


# ---------- 2026-12-22: a scan's summary gets OCR text to be checked against, when it has none ----------

SCAN_ANSWER = {"title": "LEVEL 1-EAST POWER", "project_name": "New Highland View Regional Hospital",
               "summary": "Level 1 east power plan for New Highland View Regional Hospital, showing receptacle layouts."}
SCAN_OCR = "LEVEL 1-EAST POWER\nNEW HIGHLAND VIEW REGIONAL HOSPITAL\nRECEPTACLE\nLAYOUT\nPLAN"


def _scan_read(tmp_path, has_text=False):
    p = tmp_path / "CRH-0012.pdf"
    p.write_bytes(b"%PDF scan bytes")
    return {"path": str(p), "answer": dict(SCAN_ANSWER), "evidence": {"has_text": has_text}}


def _unchecked(answer):
    from extract.clean import Cleaned
    from extract.summary_check import check_summary
    c = Cleaned({"title": answer["title"], "project_name": answer["project_name"], "key_details": []})
    c.summary_check = check_summary(answer["summary"], "", answer, False, fields=c.values)
    c.values["summary"] = c.summary_check["kept"]
    return c


def _ocr(monkeypatch, tmp_path, text):
    from extract import classification as cls_mod
    calls = []
    cls_mod.configure_docintel(str(tmp_path / "cache"), live=True)
    monkeypatch.setattr(cls_mod, "_docintel_call", lambda path: calls.append(path) or text)
    return calls


def test_a_scan_whose_summary_had_nothing_to_check_against_gets_its_ocr_text(tmp_path, monkeypatch):
    # test_1: 6 CRH scans whose Buildings were found from the fields never went to Read, so their summary was
    # written from the fields; one Read page (CA$0.0021) lets the model's own sentence be checked instead
    from extract import classification as cls_mod
    from extract.run_extract import ocr_for_unchecked_summary
    calls = _ocr(monkeypatch, tmp_path, SCAN_OCR)
    try:
        r = _scan_read(tmp_path)
        c = _unchecked(r["answer"])
        assert c.summary_check["status"] == "from_fields"
        ocr_for_unchecked_summary(c, r)
        assert len(calls) == 1
        assert (c.summary_check["status"], c.summary_check["proof"]) == ("grounded", "ocr")
        assert c.values["summary"] == SCAN_ANSWER["summary"]
    finally:
        cls_mod.configure_docintel(None, live=True)


def test_no_ocr_for_the_summary_when_switched_off_or_when_the_sheet_has_text_or_was_checked(tmp_path, monkeypatch):
    import config
    from extract import classification as cls_mod
    from extract.run_extract import ocr_for_unchecked_summary
    calls = _ocr(monkeypatch, tmp_path, SCAN_OCR)
    try:
        monkeypatch.setattr(config, "SUMMARY_OCR", False)  # EDDE_VISION_SUMMARY_OCR=0
        c = _unchecked(SCAN_ANSWER)
        ocr_for_unchecked_summary(c, _scan_read(tmp_path))
        assert calls == [] and c.summary_check["status"] == "from_fields"
        monkeypatch.setattr(config, "SUMMARY_OCR", True)
        ocr_for_unchecked_summary(_unchecked(SCAN_ANSWER), _scan_read(tmp_path, has_text=True))  # a text layer
        checked = _unchecked(SCAN_ANSWER)
        checked.summary_check = {"status": "grounded", "proof": "ocr", "kept": SCAN_ANSWER["summary"]}
        ocr_for_unchecked_summary(checked, _scan_read(tmp_path))  # already checked against something
        assert calls == []
    finally:
        cls_mod.configure_docintel(None, live=True)


def test_the_ocr_for_the_summary_changes_nothing_but_the_summary(tmp_path, monkeypatch):
    from extract import classification as cls_mod
    from extract.run_extract import ocr_for_unchecked_summary
    _ocr(monkeypatch, tmp_path, SCAN_OCR + "\nEP1O3")  # OCR reads the Document # with a letter O
    try:
        c = _unchecked(SCAN_ANSWER)
        c.values["document_number"] = "EP103"
        before = {k: v for k, v in c.values.items() if k != "summary"}
        ocr_for_unchecked_summary(c, _scan_read(tmp_path))
        assert {k: v for k, v in c.values.items() if k != "summary"} == before
    finally:
        cls_mod.configure_docintel(None, live=True)


# ---------- 2026-12-22 (learning/45): a word the sheet prints with a typo is still printed ----------

@pytest.mark.parametrize("word,printed", [
    ("commissioners", "COMMISIONERS"),      # VH-32649: a doubled letter dropped on the sheet
    ("separate", "SEPERATE"),               # VH-32653: one vowel for another
    ("interferences", "INTEREFERENCES"),    # GEN-07280: a vowel added
])
def test_a_word_the_sheet_prints_with_a_typo_is_printed(word, printed):
    # of 179 summary words cut on 4 jobs, 3 were one letter off a printed word, each time the sheet's typo:
    # the summary keeps the right spelling and the claim stands
    from extract.summary_claims import Evidence
    assert Evidence(f"NOTES: {printed} TO REVIEW").prints(word)


@pytest.mark.parametrize("word,printed", [
    ("existing", "EXITING"),   # a different word: a consonant dropped, not a doubled letter
    ("planting", "PLANNING"),  # a consonant for a consonant
    ("lever", "LIVER"),        # under 8 letters: no typo rule
])
def test_a_different_word_one_letter_off_is_not_printed(word, printed):
    from extract.summary_claims import Evidence
    assert not Evidence(f"NOTES: {printed} TO REVIEW").prints(word)


# ---------- 2026-12-22 (learning/45): the rooms a sheet's tags name, in its summary ----------

def test_the_summary_names_the_rooms_the_sheet_tags():
    from extract.summary_claims import room_sentence
    assert room_sentence(["OFFICE", "STORAGE"], "Level 2 floor plan for the clinic.") == \
        "It names the rooms Office and Storage."
    many = ["ORDER ENTRY", "PHARMACY", "NARCOTICS", "STAFF LOUNGE", "UNPACKING", "SERVICE LOBBY", "FASTPACK ROOM"]
    assert room_sentence(many, "Level 4 plan.") == \
        "It names rooms including Order Entry, Pharmacy, Narcotics, Staff Lounge, Unpacking and Service Lobby."


def test_no_room_sentence_when_the_summary_names_them_or_there_is_one():
    from extract.summary_claims import room_sentence
    assert room_sentence(["PHARMACY"], "Level 4 plan.") == ""
    assert room_sentence(["PHARMACY", "NARCOTICS", "UNPACKING"], "Level 4 plan showing the pharmacy and narcotics.") == ""


def test_a_vector_sheets_summary_gets_its_room_names(tmp_path):
    from extract.clean import Cleaned
    from extract.run_extract import add_printed_rooms
    from test_vision_model3d_detail import make_rooms_sheet
    pdf = make_rooms_sheet(str(tmp_path / "r.pdf"))
    c = Cleaned({"summary": "Level 2 floor plan for the clinic."})
    add_printed_rooms(c, {"path": pdf, "page_no": 0, "evidence": {"has_text": True}})
    assert c.values["summary"] == "Level 2 floor plan for the clinic. It names the rooms Office and Storage."
    scan = Cleaned({"summary": "Level 2 floor plan."})
    add_printed_rooms(scan, {"path": pdf, "page_no": 0, "evidence": {"has_text": False}})
    assert scan.values["summary"] == "Level 2 floor plan."  # a scan's tags are not read


@pytest.mark.parametrize("word", ["southeast", "perimeter", "proposed", "complex", "lower", "upper"])
def test_a_place_or_status_word_is_a_claim_the_sheet_must_print(word):
    # the summary audit (learning/45): GEN-07520's "southeast tower perimeter", GEN-07526's "lower N level",
    # GEN-07591's "hospital complex" stood unchecked as description words; over 564 kept summaries these words were
    # printed every other time they were used
    from extract.summary_claims import Evidence, unprinted_claims
    assert word in unprinted_claims(f"Plan of the {word} area.", Evidence("PLAN OF AREA B"))
    assert word not in unprinted_claims(f"Plan of the {word} area.", Evidence(f"PLAN OF {word.upper()} AREA"))


def test_compass_points_counts_and_ordinals_stay_description_words():
    # north / south / east / west: printed all 92 times used (an N, an arrow); "first floor" is printed 1ST FLOOR
    from extract.summary_claims import Evidence, unprinted_claims
    assert unprinted_claims("First floor plan of the north wing, two rooms.", Evidence("1ST FLOOR PLAN N. WING")) == []
