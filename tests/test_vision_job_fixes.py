"""The fixes after the SO-20260397 self-analysis (learning/35): kept project names, the site line through the org's
project list, generic building names, numbered buildings that are no level, per-folder date orders, the job-wide
project checks, the OCR hint of scans and the revision-mark escalation that skips scans."""

import os
import sys

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION)

import config  # noqa: E402,F401  (.env; this folder on sys.path)
from extract import jobwide  # noqa: E402
from extract.clean import clean_answer, folder_date_orders, folder_date_vote, site_of_printed_building  # noqa: E402


def _answer(**kw):
    base = {k: None for k in ("document_number", "title", "issue_date_printed", "issue_date_iso", "project_number",
                              "project_name", "client", "site", "building_address", "revision_number",
                              "revision_date_printed", "revision_date_iso", "revision_name", "revision_status",
                              "scale", "drawn_by", "checked_by", "discipline_printed", "date_format_printed")}
    base.update({"authors": [], "key_details": [], "document_type": "drawing", "image_quality": "Good",
                 "summary": None, "notes": None})
    base.update(kw)
    return base


def _toh(projects=()):
    import field_corrections as fc
    from extract.clean import OrgContext

    ctx = fc.FieldCorrectionContext(
        site_names=["Civic Campus", "General Campus", "Queensway Carleton Hospital", "User Admin Training Site"],
        projects=list(projects), org_db="toh")
    buildings = [("The Ottawa Hospital Cancer Center", "General Campus"), ("Main", "General Campus"),
                 ("Cancer Centre", "Queensway Carleton Hospital"), ("07 - Emergency", "Civic Campus")]
    return OrgContext(org="toh", ctx=ctx, buildings=buildings)


OGH = {"name": "Ottawa General Hospital", "document_count": 223, "sites": {"General Campus": 223}}


# --- project name and site -------------------------------------------------------------------------------------

def test_the_hospital_name_printed_as_the_project_is_kept_and_tidied():
    c = clean_answer(_answer(project_number="VTO-7887.", project_name="Ottawa General Hospital.",
                             client="Ottawa General Hospital", site="Ottawa General Hospital"),
                     {"has_text": False}, "", _toh([OGH]))
    assert c.values["project_name"] == "Ottawa General Hospital"
    assert c.values["project_number"] == "VTO-7887"
    assert c.values["site"] == "General Campus"


def test_the_site_line_names_an_org_project_on_a_scan():
    """The model put the hospital in the site / client line, not the project: the org's project list still gives
    the site (SO-20260397: 46 such rows were blank, the 110 with it in the project were General Campus)."""
    c = clean_answer(_answer(project_number="6825", client="OTTAWA GENERAL HOSPITAL"), {"has_text": False}, "",
                     _toh([OGH]))
    assert c.values["site"] == "General Campus"
    assert any("project_in_site_line" in n for n in c.notes)
    # a new client with nothing uploaded: no project list, the value is left as the site rules leave it
    c = clean_answer(_answer(client="OTTAWA GENERAL HOSPITAL"), {"has_text": False}, "", _toh())
    assert not any("project_in_site_line" in n for n in c.notes)


EPSU = {"name": "Emergency Power System Upgrading", "document_count": 40, "sites": {"Civic Campus": 40}}


def test_the_printed_site_line_beats_a_work_name_of_another_site():
    """GEN-07432 prints OTTAWA GENERAL HOSPITAL over EMERGENCY POWER SYSTEM UPGRADING, an org project at Civic."""
    c = clean_answer(_answer(project_number="1862", project_name="EMERGENCY POWER SYSTEM UPGRADING",
                             site="OTTAWA GENERAL HOSPITAL"), {"has_text": False}, "", _toh([OGH, EPSU]))
    assert c.values["site"] == "General Campus"
    # no site line: the work name still gives its site
    c = clean_answer(_answer(project_number="1862", project_name="EMERGENCY POWER SYSTEM UPGRADING"),
                     {"has_text": False}, "", _toh([OGH, EPSU]))
    assert c.values["site"] == "Civic Campus"


def test_a_placeholder_site_is_never_offered_or_kept():
    """toh's site list carries the taxonomy bucket ``__unassigned__``; the model chose it on GEN-07649."""
    from extract.clean import is_placeholder_site, real_site_names

    assert real_site_names(["Civic Campus", "__unassigned__", "TBD", " General Campus "]) == [
        "Civic Campus", "General Campus"]
    assert is_placeholder_site("__unassigned__") and is_placeholder_site("None Assigned")
    assert not is_placeholder_site("General Campus")
    c = clean_answer(_answer(project_number="6825", project_name="OTTAWA GENERAL HOSPITAL", site="__unassigned__"),
                     {"has_text": False}, "", _toh([OGH]))
    assert c.values["site"] == "General Campus"
    c = clean_answer(_answer(site="__unassigned__"), {"has_text": False}, "", _toh())
    assert c.values["site"] is None


def test_a_lone_i_or_o_revision_mark_is_the_digit():
    """GEN-07382 prints its mark in an italic face whose 1 looks like I; revision letters skip I and O."""
    for mark, want in (("I", "1"), ("l", "1"), ("O", "0"), ("A", "A"), ("L", "L"), ("IA", "IA"), ("1", "1")):
        c = clean_answer(_answer(revision_number=mark), {"has_text": False}, "", _toh())
        assert c.values["revision_number"] == want, mark


def test_a_slash_number_with_a_letter_part_is_one_project():
    from extract.echo_rules import project_cell, project_ids

    assert project_ids("A/21") == ["A/21"]
    assert project_ids("98065/B") == ["98065/B"]
    assert project_ids("21-15/21-16") == ["21-15", "21-16"]
    assert project_ids("21-15;CAL/23145") == ["21-15", "CAL/23145"]
    assert project_cell("A/21", "OTTAWA GENERAL HOSPITAL") == "A/21 - OTTAWA GENERAL HOSPITAL"


def test_a_revision_mark_that_repeats_the_revision_name_is_dropped():
    from extract.clean import phrase_copied_from_revision_name as same

    assert same("ISSUED FOR CONSTRUCTION", "Issued for construction.")
    assert not same("A", "A")                      # a mark letter
    assert not same("AS BUILT 2", "AS BUILT 2")    # has a digit
    assert not same("AS BUILT", "ISSUED FOR TENDER")
    c = clean_answer(_answer(revision_number="ISSUED FOR CONSTRUCTION", revision_name="ISSUED FOR CONSTRUCTION",
                             revision_date_printed="93-03-22"), {"has_text": False}, "", _toh())
    assert c.values["revision_number"] is None
    assert c.values["revision_name"] == "ISSUED FOR CONSTRUCTION"


def test_a_generic_building_name_inside_a_longer_name_names_no_site():
    tree = _toh().buildings
    assert site_of_printed_building(["OTTAWA REGIONAL CANCER CENTRE"], tree) is None
    assert site_of_printed_building(["CANCER CENTRE"], tree)[0] == "Queensway Carleton Hospital"
    assert site_of_printed_building(["QUEENSWAY CARLETON HOSPITAL - CANCER CENTRE"], tree)[0] == (
        "Queensway Carleton Hospital")
    assert site_of_printed_building(["THE OTTAWA HOSPITAL CANCER CENTRE"], tree) == (
        "General Campus", "The Ottawa Hospital Cancer Center")


def test_the_cancer_centre_sheets_no_longer_go_to_queensway():
    c = clean_answer(_answer(site="Ottawa Regional Cancer Centre", building_address="501 Smyth Rd., Ottawa"),
                     {"has_text": False}, "", _toh())
    assert c.values["site"] != "Queensway Carleton Hospital"


# --- buildings that are levels ----------------------------------------------------------------------------------

def test_a_numbered_building_is_not_a_level():
    from vision_engine.zone_variants import is_level_building_name, is_level_label

    assert is_level_label("07 - Emergency")  # the zone test still takes it
    for name in ("07 - Emergency", "13 - V - Grimes Lodge", "05 - K - Heart Institute Research Centre"):
        assert not is_level_building_name(name), name
    for name in ("Floor 02", "Level 4 Penthouses", "03", "2 Main Floor", "Floor M", "Level 1"):
        assert is_level_building_name(name), name


def test_level_seven_on_a_sheet_finds_no_numbered_building():
    from vision_engine.building_zeroshot import find_building_hits

    tree = {"Civic Campus": [{"value": "07 - Emergency", "depth": 0}, {"value": "Floor 02", "depth": 0}]}
    hits = find_building_hits(tree, text="MECHANICAL PLAN LEVEL 7 NORTH WING", site="")
    assert not [h for h in hits if h.building == "07 - Emergency"]
    hits = find_building_hits(tree, text="SECOND FLOOR PLAN", site="")
    assert [h.building for h in hits] == ["Floor 02"]


# --- dates ------------------------------------------------------------------------------------------------------

def test_a_folder_of_day_first_dates_settles_an_ambiguous_one():
    assert folder_date_vote("15/11/75") == "DMY"
    assert folder_date_vote("09/24/2021") == "MDY"
    assert folder_date_vote("07-02-89") is None  # both readings real
    assert folder_date_vote("99-10-18") is None  # year first
    assert folder_date_vote("23/11/15") is None  # day first or year first (UHN prints 23/02/07 = 2023-02-07)
    assert folder_date_orders({"a": ["15/11/75", "27-01-91", "07-02-89"], "b": ["15/11/75", "09/24/2021"],
                               "c": ["15/11/75"]}) == {"a": "DMY"}


def test_date_orders_fall_back_to_the_folder():
    from extract import run_extract as rx

    reads = [{"org": "toh", "rel": "Originals/A1.pdf", "answer": {"issue_date_printed": "15/11/75"}},
             {"org": "toh", "rel": "Originals/A2.pdf", "answer": {"issue_date_printed": "22/11/75"}},
             {"org": "toh", "rel": "Originals/A3.pdf", "answer": {"issue_date_printed": "04/11/85"}},
             {"org": "toh", "rel": "Other/B1.pdf", "answer": {"issue_date_printed": "04/11/85"}}]
    orders = rx.date_orders(reads)
    assert rx.order_of(orders, reads[2]) == "folder:DMY"
    assert rx.order_of(orders, reads[3]) is None
    c = clean_answer(_answer(issue_date_printed="04/11/85", issue_date_iso="1985-04-11"), {"has_text": False}, "",
                     None, rx.order_of(orders, reads[2]))
    assert c.values["issue_date_iso"] == "1985-11-04"
    # a date that may be year first is left to the other rules: the folder's order says nothing about it
    c = clean_answer(_answer(issue_date_printed="23/02/07", issue_date_iso="2023-02-07"), {"has_text": False}, "",
                     None, "folder:DMY")
    assert c.values["issue_date_iso"] != "2007-02-23"


# --- job-wide project checks --------------------------------------------------------------------------------------

def _rows(specs, scan=True):
    return [jobwide.JobRow(folder=f, number=n, name=m, scan=scan, raw={}, clean={"Project": "x"})
            for f, n, m in specs]


def test_a_look_alike_project_number_takes_its_folders_majority():
    rows = _rows([("H", "22-1741", None)] * 4 + [("H", "ZZ-1741", None), ("H", "27-1741", None),
                                                  ("H", "88028-3", None)])
    counts = jobwide.apply(rows)
    assert [r.number for r in rows[4:]] == ["22-1741", "27-1741", "88028-3"]  # 7 for 2 is no look-alike
    assert counts["job_folder_majority_number"] == 1
    assert rows[4].clean["Project"] == "22-1741 - None Assigned"
    assert "job_folder_majority_number" in rows[4].raw["vision_corrections"]


def test_spelling_variants_take_the_majority_spelling_and_text_pdfs_keep_theirs():
    rows = _rows([("E", "VTO-7887", None)] * 3 + [("E", "VTO 7887", None), ("E", "VT0-7887", None)])
    jobwide.apply(rows)
    assert {r.number for r in rows} == {"VTO-7887"}
    text = _rows([("E", "VTO-7887", None)] * 3 + [("E", "VT0-7887", None)], scan=False)
    jobwide.apply(text)
    assert text[3].number == "VT0-7887"


def test_no_majority_no_change():
    rows = _rows([("F", "6825", None), ("F", "6825", None), ("F", "5825", None)])  # two is not a majority of 3+
    assert jobwide.apply(rows)["job_folder_majority_number"] == 0
    tie = _rows([("G", "6825", None)] * 3 + [("G", "5825", None)] * 3)
    assert jobwide.apply(tie)["job_folder_majority_number"] == 0


def test_a_name_without_the_hospital_line_takes_the_full_name():
    full, work = "OTTAWA GENERAL HOSPITAL CHASSIS ADDITION AND RENOVATION", "CHASSIS ADDITION AND RENOVATION"
    rows = _rows([("C", "88028", full)] * 2 + [("C", "88028", work)] * 3 + [("C", "22-1741", "OTTAWA GENERAL HOSPITAL")])
    assert jobwide.apply(rows)["job_full_name"] == 3
    assert {r.name for r in rows[:5]} == {full} and rows[2].clean["Project"] == f"88028 - {full}"
    # the missing words must be a whole project name of the job: a phase is another project
    rows = _rows([("C", "88028-08", "NORTH EXPANSION PHASE 2")] * 2 + [("C", "88028-08", "NORTH EXPANSION")])
    assert jobwide.apply(rows)["job_full_name"] == 0
    # one sheet with the long name is not enough
    rows = _rows([("C", "88028", full), ("C", "88028", work), ("C", "1", "OTTAWA GENERAL HOSPITAL")])
    assert jobwide.apply(rows)["job_full_name"] == 0


def test_one_project_name_in_two_letter_cases_takes_one_spelling():
    rows = _rows([("V", None, "Ottawa General Hospital")] * 2 + [("V", None, "OTTAWA GENERAL HOSPITAL")] * 2)
    assert jobwide.apply(rows)["job_name_spelling"] == 0  # a tie, no org spelling
    assert jobwide.apply(rows, ["Ottawa General Hospital"])["job_name_spelling"] == 2
    assert {r.name for r in rows} == {"Ottawa General Hospital"}
    rows = _rows([("V", "6825", "OTTAWA GENERAL HOSPITAL")] * 3 + [("V", "6825", "Ottawa General Hospital.")])
    assert jobwide.apply(rows)["job_name_spelling"] == 1 and rows[3].name == "OTTAWA GENERAL HOSPITAL"


def test_an_author_in_another_letter_case_takes_the_folders_spelling_but_letters_never_change():
    rows = [jobwide.JobRow(folder="S", number=None, name=None, scan=True, raw={}, clean={"Authors": a}) for a in (
        ["CANADIAN INTERNATIONAL COMSTOCK COMPANY LIMITED"] * 3 + ["Canadian International Comstock Company Limited",
                                                                  "Chorley-Bissett Ltd.", "Chorley-Bissett Ltd.",
                                                                  "Chorley & Bisset Ltd."])]
    assert jobwide.apply(rows)["job_author_spelling"] == 1
    assert rows[3].clean["Authors"] == "CANADIAN INTERNATIONAL COMSTOCK COMPANY LIMITED"
    assert rows[6].clean["Authors"] == "Chorley & Bisset Ltd."


def test_an_org_author_one_typo_off_takes_the_orgs_spelling():
    import field_corrections as fc
    from extract.clean import org_author_one_typo_off

    index = fc.build_author_index([{"name": "Bregman and Hamann Architects", "document_count": 50},
                                   {"name": "HONEYWELL", "document_count": 9}, {"name": "HONEYWELL DESIGN",
                                                                                 "document_count": 3}])
    for read in ("Bregmann & Hamann", "Bergman & Hamann", "Bregman & Hamann arch.", "Breaman & Hamann Architects."):
        assert org_author_one_typo_off(read, index) == "Bregman and Hamann Architects", read
    assert org_author_one_typo_off("Honeywel Limited", index) is None  # one word of its own: left to EDDE
    chisvin = fc.build_author_index([{"name": "J Chisvin and Associates", "document_count": 30},
                                     {"name": "J. Chisvin and Association Electrical Engineers", "document_count": 2}])
    assert org_author_one_typo_off("J. CHISVIN & ASSOC", chisvin) == "J Chisvin and Associates"  # one firm, two spellings
    two = fc.build_author_index([{"name": "Smithson Partners", "document_count": 3},
                                 {"name": "Smithsen Partners", "document_count": 2}])
    assert org_author_one_typo_off("Smithsan Partners", two) is None  # two firms a typo away
    assert org_author_one_typo_off("BHH Architects", index) is None    # too short to judge
    c = clean_answer(_answer(authors=["APV Canada Inc.", "Bergman & Hamann", "Tristan Construction"]),
                     {"has_text": False}, "", _toh_with_authors(index))
    # the printed firms stay beside the org's (user rule, 2026-12-08)
    assert c.values["authors"] == ["APV Canada Inc.", "Bregman and Hamann Architects", "Tristan Construction"]


def _toh_with_authors(index):
    org = _toh()
    org.ctx.authors = index
    return org


def test_a_sheet_without_a_name_takes_the_one_its_siblings_print():
    rows = _rows([("N", "84042", "NORTH TOWER EXPANSION"), ("N", "84042", "North Tower Expansion."),
                  ("N", "84042", None), ("M", "84042", None)])
    jobwide.apply(rows)
    assert rows[2].name == "NORTH TOWER EXPANSION"
    assert rows[2].clean["Project"] == "84042 - NORTH TOWER EXPANSION"
    assert rows[3].name is None  # another folder
    # siblings that disagree, or a single named sibling, give nothing
    rows = _rows([("P", "90024", "OTTAWA REGIONAL CANCER CENTRE"), ("P", "90024", "GENERAL DIVISION EXPANSION"),
                  ("P", "90024", None), ("Q", "84042", "PENTHOUSE ROOF PLAN"), ("Q", "84042", None)])
    jobwide.apply(rows)
    assert rows[2].name is None and rows[4].name is None


# --- OCR hint and escalation ------------------------------------------------------------------------------------

def test_the_ocr_digest_puts_title_block_lines_first():
    from extract.text_digest import ocr_digest

    text = "RING\nROAD\nLEVEL 4\n---\nPROJECT\nOTTAWA GENERAL HOSPITAL\nDRAWING\nSITE PLAN\nROAD"
    d = ocr_digest(text)
    assert d.startswith("LEVEL 4 | PROJECT | OTTAWA GENERAL HOSPITAL | DRAWING | SITE PLAN")
    assert "---" not in d and d.count("ROAD") == 1
    assert len(ocr_digest("WORD\n" * 2000 + "".join(f"L{i}\n" for i in range(2000)), max_chars=300)) <= 300


def test_the_revision_mark_trigger_still_runs_on_scans():
    """Kept on scans (learning/35): 4 labelled UHN scans lost the right mark without terra's second read."""
    from extract.cascade import FULL, should_escalate

    answer = {"document_number": "A-1", "title": "PLAN", "revision_number": None, "revision_name": "AS BUILT",
              "revision_date_printed": "APR. 29, 80"}
    assert should_escalate(FULL, answer, "submitted", other_model=True, text="")
    assert not should_escalate(FULL, dict(answer, revision_number="A"), "submitted", other_model=True, text="")


def test_the_ocr_text_reaches_the_first_message_as_ocr(sheet, tmp_path):
    from agent import loop
    from page_source import open_page

    seen = {}

    class Stop(Exception):
        pass

    class Client:
        detail = "high"
        ledger = type("Ledger", (), {"page_cad": {}})()

        def complete(self, messages, **kw):
            seen["messages"] = messages
            raise Stop

    with open_page(sheet, 0) as page:
        try:
            loop.run_task(Client(), page, "extract_all", str(tmp_path), ocr_text="PROJECT | OTTAWA GENERAL HOSPITAL")
        except Stop:
            pass
    texts = [p.get("text", "") for m in seen["messages"] if isinstance(m.get("content"), list)
             for p in m["content"] if isinstance(p, dict)]
    assert any(t.startswith("OCR text of this scan") and "OTTAWA GENERAL HOSPITAL" in t for t in texts)
    assert not any(t.startswith("Text printed on the sheet") for t in texts)


def test_a_printed_inch_mark_supports_an_n_inch_summary():
    from extract.summary_check import haystack, unsupported

    hay = haystack("", {"key_details": ['4" MEDICAL VACUUM', '2" MEDICAL AIR', "CONCRETE BASE: 17'-0\""]})
    assert unsupported("Shows the 4-inch medical vacuum and 2-inch medical air.", hay) == []
    assert unsupported("A 17-foot concrete base.", hay) == []
    assert unsupported("A 6-inch main.", hay) == ["6-inch"]  # not printed: still dropped


def test_a_one_word_firm_name_is_not_matched_by_the_typo_rule():
    import field_corrections as fc
    from extract.clean import org_author_one_typo_off

    index = fc.build_author_index([{"name": "Bradford Construction Ltd", "document_count": 9},
                                   {"name": "MJMA + STANTEC ARCHITECTS", "document_count": 5}])
    assert org_author_one_typo_off("Bradford", index) is None
    assert org_author_one_typo_off("MJMA + Stantec", index) == "MJMA + STANTEC ARCHITECTS"


def test_a_look_alike_drawing_number_head_takes_its_folders_majority():
    docs = ["OE-1741 SHT. 1", "OE-1741 SH 2", "OE-1741-SHT.3", "OE-1741 SHT.4", "DE-1741 SHT 5", "2E-1741 SHT. 6",
            "None Assigned"]
    rows = [jobwide.JobRow(folder="H", number=None, name=None, scan=True, raw={}, clean={"Document #": d})
            for d in docs]
    assert jobwide.apply(rows)["job_folder_majority_drawing_number"] == 1
    assert rows[4].clean["Document #"] == "OE-1741 SHT 5"
    assert rows[5].clean["Document #"] == "2E-1741 SHT. 6"  # 2 is no look-alike of O: kept
    text = [jobwide.JobRow(folder="H", number=None, name=None, scan=False, raw={}, clean={"Document #": d})
            for d in docs]
    assert jobwide.apply(text)["job_folder_majority_drawing_number"] == 0


def test_a_revision_name_that_is_an_author_of_the_sheet_is_dropped():
    c = clean_answer(_answer(revision_number="4b", revision_name="Tristant Construction.",
                             authors=["APV Canada Inc.", "Tristant Construction."]), {"has_text": False}, "", _toh())
    assert c.values["revision_name"] is None
    c = clean_answer(_answer(revision_number="2", revision_name="Issued for construction",
                             authors=["APV Canada Inc."]), {"has_text": False}, "", _toh())
    assert c.values["revision_name"] == "Issued for construction"


def test_printed_authors_stay_beside_the_orgs_and_junk_does_not():
    import field_corrections as fc

    index = fc.build_author_index([{"name": "Bregman and Hamann Architects", "document_count": 50},
                                   {"name": "Stantec", "document_count": 20}])
    org = _toh_with_authors(index)
    read = ["Bregman + Hamann Architects", "Chorley & Bisset Ltd.", "Brisbin + H... Architects", "HHA Argu[s] Limited",
            "C.McF", "Ottawa General Hospital", "Stantec Architecture Ltd."]
    c = clean_answer(_answer(authors=read, client="OTTAWA GENERAL HOSPITAL"), {"has_text": False}, "", org)
    assert c.values["authors"] == ["Bregman and Hamann Architects", "Chorley & Bisset Ltd.", "Stantec"]
    # nothing of the org's list on the sheet: the printed firms as read, still without the unsure ones
    c = clean_answer(_answer(authors=["APV Canada Inc.", "Brisbin + H... Architects"]), {"has_text": False}, "", org)
    assert c.values["authors"] == ["APV Canada Inc."]


def test_printed_authors_keep_acronyms_and_skip_places_and_misread_duplicates():
    import field_corrections as fc
    from extract.clean import genuine_printed_author, likely_same_firm, org_author_one_typo_off

    v = {"building_address": "1050 Howell Mill Road, Atlanta, GA"}
    assert genuine_printed_author("DCM Inc.", v) and genuine_printed_author("MTE", v)
    assert not genuine_printed_author("C.McF", v) and not genuine_printed_author("B.H.", v)
    assert not genuine_printed_author("Howell Mill Road", v) and not genuine_printed_author("Atlanta, GA", v)
    assert genuine_printed_author("Smith & Jones, PC", {})
    assert likely_same_firm("Hammond, Obata + Kassabaum Inc.", "Hellmuth, Obata + Kassabaum Inc")
    assert likely_same_firm("EXDworks Studio LLC", "Ecoworks Studio LLC")
    assert not likely_same_firm("APV Canada Inc.", "Bregman and Hamann Architects")
    index = fc.build_author_index([{"name": "MJMA + STANTEC ARCHITECTS", "document_count": 5}])
    assert org_author_one_typo_off("MJMA + STANTEC, ARCHITECTS IN ASSOCIATION", index) == "MJMA + STANTEC ARCHITECTS"


def test_a_firm_read_only_from_the_image_needs_a_second_sheet_of_the_job():
    import field_corrections as fc
    from extract.clean import genuine_printed_author

    index = fc.build_author_index([{"name": "Bregman and Hamann Architects", "document_count": 50}])
    c = clean_answer(_answer(authors=["APV Canada Inc.", "Bregman + Hamann Architects"]), {"has_text": False}, "",
                     _toh_with_authors(index))
    assert c.values["authors"] == ["APV Canada Inc.", "Bregman and Hamann Architects"]
    assert c.unverified_authors == ["APV Canada Inc."]
    assert not genuine_printed_author("G. GRAN\u0435\u043a & ASSOC", {})  # Cyrillic letters

    def row(authors, unverified):
        return jobwide.JobRow(folder="E", number=None, name=None, scan=True,
                              raw={"vision_authors_unverified": unverified}, clean={"Authors": authors})
    rows = [row("APV Canada Inc.;Bregman and Hamann Architects", "APV Canada Inc."),
            row("APV Canada Inc;Bregman and Hamann Architects", "APV Canada Inc"),
            row("B&H (Breuer + Hansen Architect);H.H. Angus and Associates Limited", "B&H (Breuer + Hansen Architect)")]
    assert jobwide.apply(rows)["job_author_support"] == 1
    assert rows[0].clean["Authors"] == "APV Canada Inc.;Bregman and Hamann Architects"
    assert rows[2].clean["Authors"] == "H.H. Angus and Associates Limited"


def test_a_misread_word_of_an_image_only_firm_takes_the_folders_word():
    def row(authors, unverified):
        return jobwide.JobRow(folder="E", number=None, name=None, scan=True,
                              raw={"vision_authors_unverified": unverified}, clean={"Authors": authors})
    rows = [row("Bregman and Hamann Architects;Tristan Construction Ltd.", "Tristan Construction Ltd.")] * 0 + [
        row("Bregman and Hamann Architects;Tristan Construction Ltd.", "Tristan Construction Ltd.") for _ in range(3)]
    rows += [row("Bregman and Hamann Architects;Tristan Construction.", "Tristan Construction."),
             row("Bregman and Hamann Architects;Tristant Construction.", "Tristant Construction."),
             row("Bregman and Hamann Architects;TRISTON CONSTRUCTION LTD.", "TRISTON CONSTRUCTION LTD."),
             row("Chorley & Bisset Ltd.", "")]
    assert jobwide.apply(rows)["job_author_words"] == 2
    assert rows[4].clean["Authors"].endswith("Tristan Construction.")
    assert rows[5].clean["Authors"].endswith("Tristan Construction Ltd.")  # then the folder's letter case
    assert rows[3].clean["Authors"].endswith("Tristan Construction.") and rows[6].clean["Authors"] == "Chorley & Bisset Ltd."


def test_a_short_firm_name_with_the_orgs_letters_takes_its_spelling():
    import field_corrections as fc
    from extract.clean import org_author_one_typo_off

    index = fc.build_author_index([{"name": "G. Granek and Associates", "document_count": 4},
                                   {"name": "H.H. Angus and Associates Limited", "document_count": 60}])
    assert org_author_one_typo_off("G. GRANEK & ASSOC", index) == "G. Granek and Associates"
    assert org_author_one_typo_off("HH Angus & Associates Limited Consulting Engineers", index) ==         "H.H. Angus and Associates Limited"
    assert org_author_one_typo_off("G. CRANEK & ASSOC", index) is None  # a typo in a short name: not matched


# --- a scan's printed words, for its summary (2026-12-22, learning/45) ---------------------------------------------

def test_a_scans_summary_words_are_its_letters_only_words_once_each():
    # the OCR hint (learning/35) pulled hand-lettered numbers toward Read's misreads: the words leave every number,
    # code and mark out, so the Document #, dates and revision marks are read from the image only
    from extract.text_digest import summary_words
    text = "LEVEL 1-EAST POWER\nA-101 E1.215 REV 3\nRECEPTACLE LAYOUT 2'-6\"\nreceptacle Kitchen\nNEW HIGHLAND VIEW"
    assert summary_words(text) == "LEVEL POWER REV RECEPTACLE LAYOUT Kitchen NEW HIGHLAND VIEW"
    assert len(summary_words(" ".join(f"WORD{chr(65 + i % 26)}x{'y' * (i % 7)}" for i in range(2000)),
                             max_words=50).split()) <= 50


def test_the_summary_words_reach_the_first_message_as_words_for_the_summary(sheet, tmp_path):
    from agent import loop
    from page_source import open_page

    seen = {}

    class Stop(Exception):
        pass

    class Client:
        detail = "high"
        ledger = type("Ledger", (), {"page_cad": {}})()

        def complete(self, messages, **kw):
            seen["messages"] = messages
            raise Stop

    with open_page(sheet, 0) as page:
        try:
            loop.run_task(Client(), page, "extract_all", str(tmp_path), summary_words="RECEPTACLE LAYOUT KITCHEN")
        except Stop:
            pass
    texts = [p.get("text", "") for m in seen["messages"] if isinstance(m.get("content"), list)
             for p in m["content"] if isinstance(p, dict)]
    words = [t for t in texts if t.startswith("Words printed on this scan")]
    assert words and "RECEPTACLE LAYOUT KITCHEN" in words[0] and "summary" in words[0]
    assert not any(t.startswith("OCR text of this scan") for t in texts)
