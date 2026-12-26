"""Disciplines / Buildings from EDDE's engines (extract/classification.py). Offline: no Azure, no
baseline-cad-api (an org's taxonomy and locations are never fetched; the Building context is built
disabled or from a hand-made one). Tests that need the trained model or keywords.csv skip without them."""

import os

import pytest

import config
from extract import classification as cl
from extract import workbooks as wb
from extract.clean import Cleaned
from extract.schema import CLEANED_COLUMNS, NONE_ASSIGNED

HAVE_KEYWORDS = os.path.exists(cl.KEYWORDS_CSV)
HAVE_MODEL = os.path.exists(os.path.join(config.VISION_ROOT, "lib", "discipline_model.joblib"))
needs_engine = pytest.mark.skipif(not HAVE_KEYWORDS, reason="lib/keywords.csv missing")


def test_disciplines_cell_joins_discipline_and_subs():
    assert cl.disciplines_cell("Architectural", "Key Plans; Details") == "Architectural;Key Plans;Details"
    assert cl.disciplines_cell("Mechanical", "") == "Mechanical"
    assert cl.disciplines_cell("TBD", "") == "TBD"
    assert cl.disciplines_cell("", "") == NONE_ASSIGNED


def test_buildings_cell_drops_flagged_and_blank():
    assert cl.buildings_cell("Norman Urquhart;Floor 02", False) == "Norman Urquhart;Floor 02"
    assert cl.buildings_cell("Norman Urquhart;Floor 02", True) == NONE_ASSIGNED   # EDDE: flagged = wrong 23 of 23
    assert cl.buildings_cell("", False) == NONE_ASSIGNED
    assert cl.buildings_cell(None, False) == NONE_ASSIGNED


def test_prefer_printed_discipline_and_av_prefix():
    tax = type("T", (), {"valid_disciplines": frozenset({
        "Architectural", "Electrical", "Audio/Video", "Mechanical", "Structural",
    })})()
    # Sheet prints Audio/Video; engine said Electrical;Communications
    cell, rule = cl.prefer_printed_discipline(
        "Electrical;Communications;Details", "Audio/Video", tax, drawing_number="AV-301K")
    assert cell.startswith("Audio/Video") and rule
    # Glass specs with S### → Architectural when printed empty
    cell, rule = cl.prefer_printed_discipline(
        "Electrical;Power Distribution Equipment", None, tax,
        drawing_number="S002", description="GLASS SPECS")
    assert cell.startswith("Architectural") and "glass" in rule
    # No override when printed matches nothing in taxonomy
    cell, rule = cl.prefer_printed_discipline("Mechanical;Demolition", "Weird Trade", tax, drawing_number="M-1")
    assert cell == "Mechanical;Demolition" and not rule


def test_a_buildings_initials_printed_as_a_word_name_it():
    # UHN-000036 / 137 and 4 more PMCRT 4th-floor as-builts (learning/26): the title block prints "PMCRT" and
    # "PROJECT: PMCRT 4FL"; the org's building is "Princess Margaret Cancer Research Tower" and the engine,
    # matching names, found nothing. On 427 sheets read, PMCRT is the only 4+ letter building initials printed.
    from types import SimpleNamespace

    locs = {"Princess Margaret Cancer Centre": [
        {"value": "Princess Margaret Cancer Research Tower", "depth": 0, "site_name": "Princess Margaret Cancer Centre"},
        {"value": "Floor 04", "depth": 1, "site_name": "Princess Margaret Cancer Centre"},
        {"value": "Main", "depth": 0, "site_name": "Princess Margaret Cancer Centre"}],
        "Toronto General Hospital": [
        {"value": "Peter Munk Building", "depth": 0, "site_name": "Toronto General Hospital"}]}
    ctx = SimpleNamespace(locations_by_site=locs)
    text = "CLIENT: UHN\nPMCRT\n101 College Street\nPROJECT: PMCRT 4FL, 200kV MICROSCOPE"
    assert cl.expand_building_initials(text, ctx) == text + "\nPrincess Margaret Cancer Research Tower"
    assert cl.expand_building_initials("pmcrt 4fl", ctx) == "pmcrt 4fl"            # a word in capitals only
    assert cl.expand_building_initials("PMB 2ND FLOOR", ctx) == "PMB 2ND FLOOR"    # 3-letter initials: not used
    two = SimpleNamespace(locations_by_site={"A": [{"value": "Princess Margaret Cancer Research Tower", "depth": 0},
                                                   {"value": "Peter Mann Cardiac Rehab Tower", "depth": 0}]})
    assert cl.expand_building_initials(text, two) == text                          # two buildings: no one name
    assert cl.expand_building_initials(text, None) == text


def test_buildings_cell_never_writes_a_guess_the_sheet_does_not_print():
    # 2026-11-28 (learning/24): the ranker's no-text suggestion matched Echo 117 of 117 on the labelled sets,
    # because the per-org heads learned those labels; on 35 new sncdsb drawings it wrote "Main" / "Ground" /
    # "Second" on 14 sheets that name no building. The drawing decides: a suggestion stays in the raw file.
    assert cl.buildings_cell(
        "", True,
        suggestion="Norman Urquhart (97.8%)",
        fallback_reason="no_text_evidence",
    ) == NONE_ASSIGNED
    assert cl.buildings_cell(
        "", True, suggestion="Main (98.4%)", fallback_reason="no_text_evidence",
    ) == NONE_ASSIGNED
    # Below threshold / wrong reason stay blank
    assert cl.buildings_cell(
        "", True, suggestion="610 (49.4%)", fallback_reason="no_text_evidence",
    ) == NONE_ASSIGNED
    assert cl.buildings_cell(
        "", True, suggestion="Eaton (97.1%)", fallback_reason="ambiguous_match",
    ) == NONE_ASSIGNED
    name, pct = cl.parse_building_suggestion("Roof;Quadrant D (91.0%)")
    assert name == "Roof;Quadrant D" and pct == 91.0


def test_classification_text_prefers_the_pdf_layer_and_stands_in_for_scans():
    values = {"title": "FLOOR PLAN LEVEL 2", "summary": "Plan of level 2.", "discipline_printed": "ARCHITECTURAL",
              "key_details": ["Corridor 214", "Stair S2"], "site": "Toronto General Hospital"}
    # Complete layer still merges vision (building names often only there).
    text, src = cl.classification_text("layer text", True, False, values)
    assert src == "pdf_text+vision" and "layer text" in text and "Corridor 214" in text
    assert "Toronto General Hospital" in text
    text, src = cl.classification_text("layer", True, True, values)      # partial layer: both
    assert src == "pdf_text+vision" and "layer" in text and "Corridor 214" in text
    text, src = cl.classification_text("", False, False, values)          # scan
    assert src == "vision" and "FLOOR PLAN LEVEL 2" in text and "Stair S2" in text
    assert cl.classification_text("", False, False, {}) == ("", "none")
    assert cl.classification_text("only layer", True, False, {}) == ("only layer", "pdf_text")


def test_strip_values_are_address_and_architects():
    values = {"building_address": "200 Elizabeth St", "authors": ["A", "B", "C", "D", "E"]}
    assert cl.strip_values_of(values) == ["200 Elizabeth St", "A", "B", "C", "D;E"]
    assert cl.strip_values_of({}) == []


def test_disciplines_right_scores_against_echo_labels():
    r = cl.disciplines_right("Architectural;Demolition", "Architectural;Demolition")
    assert r == {"first": True, "any": True, "covers": True, "exact": True}
    r = cl.disciplines_right("Electrical;Life Safety", "Life Safety;Electrical")   # two disciplines in the label
    assert r == {"first": False, "any": True, "covers": True, "exact": True}
    r = cl.disciplines_right("Architectural;General", "Architectural")
    assert r["first"] and r["any"] and r["covers"] and not r["exact"]
    assert cl.disciplines_right(NONE_ASSIGNED, "Mechanical") == {"first": False, "any": False, "covers": False, "exact": False}
    assert cl.disciplines_right("Mechanical", None) is None
    assert cl.disciplines_right("Mechanical", "nan") is None


def test_read_settings_defaults_and_clamps(tmp_path):
    ini = tmp_path / "config.ini"
    ini.write_text("[TRANSFORMER_EXTRACTION_SETTINGS]\ndiscipline_threshold_pct = 40\n"
                   "discipline_site_description_late_weight = 7\ndiscipline_prefix_e_ambiguous_policy = nonsense\n"
                   "discipline_priority_min_margin_pct =\n[DRAWING_PREFIX_MAPPINGS]\nE = Electrical\n"
                   "PL = Plumbing | plumbing plan\n", encoding="utf-8")
    s = cl.read_settings(str(ini))
    cfg = s["cfg"]
    assert cfg["discipline_threshold_pct"] == 40.0
    assert cfg["discipline_site_description_late_weight"] == 1.0          # clamped
    assert cfg["discipline_prefix_e_ambiguous_policy"] == "allow_locked"
    assert cfg["discipline_priority_min_top_confidence_pct"] == 40.0      # blank = the main threshold
    assert cfg["discipline_priority_min_margin_pct"] == cfg["discipline_margin_threshold_pct"] == 10.0
    assert cfg["org_taxonomy_boost_factor"] == 1.15
    assert s["prefix_to_primary"] == {"PL": "Plumbing"}                    # E is reserved
    assert s["prefix_hints"] == {"PL": "plumbing plan"}
    assert cl.read_settings(str(tmp_path / "missing.ini"))["cfg"]["discipline_threshold_pct"] == 35.0


def test_engine_off_gives_blank_row():
    engine = cl.Engine(error="boom")
    row = cl.classify_sheet(engine, cl.OrgClassify(), site="", description="X", drawing_number="A-1",
                            project="", ocr_text="")
    assert row["disciplines_cell"] == NONE_ASSIGNED and row["buildings_cell"] == NONE_ASSIGNED
    assert "engine_off" in row["discipline_fallback_reason"]


@needs_engine
def test_rules_engine_classifies_and_memoises(monkeypatch):
    engine = cl.load_engine()
    assert engine.ready
    engine.model = None                                   # rules engine only: no model file needed
    org = cl.OrgClassify(org="")
    kw = dict(site="", description="MECHANICAL DEMOLITION PLAN", drawing_number="M-101", project="",
              ocr_text="DUCTWORK DEMOLITION PLAN SUPPLY AIR EXHAUST AIR")
    a = cl.classify_sheet(engine, org, **kw)
    assert a["Discipline"] == "Mechanical"
    assert a["disciplines_cell"].startswith("Mechanical")
    assert a["discipline_source"]
    assert float(a["discipline_conf_top_pct"]) > 0
    assert a["buildings_cell"] == NONE_ASSIGNED             # no org: no Building context
    again = cl.classify_sheet(engine, org, **kw)
    assert again == a and len(engine.memo) == 1


@needs_engine
def test_building_is_evidence_first(monkeypatch):
    """A building named in the text is written; one the text never names is not."""
    from vision_engine import edde_building

    engine = cl.load_engine()
    engine.model = None
    locations = {"Toronto General Hospital": [
        {"value": "Norman Urquhart", "recursive_value": "Norman Urquhart", "depth": 0, "parent_value": None},
        {"value": "Eaton", "recursive_value": "Eaton", "depth": 0, "parent_value": None}]}
    ctx = edde_building.BuildingContext(enabled=True, org_db="uhn", bundle=None, ranker=None,
                                        locations_by_site=locations, threshold=None, ranker_threshold=0.5,
                                        key_plan_enabled=False, reason="", stats={"api_sites": 1})
    org = cl.OrgClassify(org="uhn", building=ctx)
    named = cl.classify_sheet(engine, org, site="Toronto General Hospital", description="FLOOR PLAN",
                              drawing_number="A-101", project="",
                              ocr_text="NORMAN URQUHART BUILDING FLOOR PLAN")
    assert "Norman Urquhart" in (named["Buildings"] or "")
    assert named["buildings_cell"].startswith("Norman Urquhart")
    silent = cl.classify_sheet(engine, org, site="Toronto General Hospital", description="FLOOR PLAN",
                               drawing_number="A-102", project="", ocr_text="FLOOR PLAN NOTES")
    assert silent["buildings_cell"] == NONE_ASSIGNED


class _Page:
    width, height, kind = 612.0, 792.0, "pdf"


def test_workbook_rows_carry_the_classification():
    cleaned = Cleaned(values={"title": "FLOOR PLAN", "document_number": "A-101", "authors": []})
    cls = {c: None for c in cl.CLASSIFICATION_COLUMNS}
    cls.update({"Discipline": "Architectural", "Sub Discipline": "Floor Plan", "Buildings": "Main;Floor 02",
                "discipline_source": "model", "disciplines_cell": "Architectural;Floor Plan",
                "buildings_cell": "Main;Floor 02", "building_needs_review": False})
    raw = wb.raw_row(path="x/UHN-000001.pdf", page=_Page, answer={"title": "FLOOR PLAN"}, status="ok", error="",
                     steps=1, seconds=1.0, usage={}, evidence={}, cleaned=cleaned, model="m", run_id="r",
                     org="uhn", cls=cls)
    assert raw["Discipline"] == "Architectural" and raw["discipline_source"] == "model"
    assert raw["Buildings"] == "Main;Floor 02"
    clean = wb.cleaned_row(path="x/UHN-000001.pdf", page=_Page, cleaned=cleaned, cls=cls)
    assert clean["Disciplines"] == "Architectural;Floor Plan" and clean["Buildings"] == "Main;Floor 02"
    assert list(clean) == list(CLEANED_COLUMNS)
    blank = wb.cleaned_row(path="x/UHN-000001.pdf", page=_Page, cleaned=cleaned)
    assert blank["Disciplines"] == NONE_ASSIGNED and blank["Buildings"] == NONE_ASSIGNED


def test_compare_scores_disciplines_against_the_label():
    import pandas as pd

    vision = pd.DataFrame([{**{c: None for c in CLEANED_COLUMNS}, "Unique ID": "UHN-1",
                            "Disciplines": "Electrical;Life Safety"}])
    edde = pd.DataFrame([{"Available Files": "UHN-1.pdf", "Disciplines": "Site;Site Plan"}])
    cmp = wb.compare_frame(vision, edde, {"UHN-1": {"fields": {"disciplines": "Life Safety;Electrical"}}})
    rows = cmp[cmp["field"].str.startswith("Disciplines (")].set_index("field")
    assert bool(rows.loc["Disciplines (primary in label)", "vision_right"]) is True
    assert bool(rows.loc["Disciplines (primary = label's first)", "vision_right"]) is False
    assert bool(rows.loc["Disciplines (cell = label)", "vision_right"]) is True
    assert bool(rows.loc["Disciplines (primary in label)", "edde_right"]) is False
    plain = cmp[cmp["field"] == "Disciplines"].iloc[0]
    assert plain["agreement"] == "different"


@pytest.mark.skipif(not (HAVE_KEYWORDS and HAVE_MODEL), reason="lib model files missing")
def test_matches_utils_process_drawing_text_with_the_model():
    """Same inputs, same answer as EDDE's own adapter (utils pulls torch in: slow, so one sheet)."""
    utils = pytest.importorskip("utils")
    engine = cl.load_engine()
    s = cl.read_settings()
    kw = dict(site="Toronto General Hospital", description="DUCTWORK DEMOLITION", drawing_number="M-101")
    ours = cl.classify_sheet(engine, cl.OrgClassify(org=""), project="", ocr_text="", **kw)
    theirs = utils.process_drawing_text(
        "", engine.classifier, summary_kwargs={"backend": "none"}, org_taxonomy=None,
        prefix_signal_enabled=s["prefix_signal_enabled"], prefix_to_primary=s["prefix_to_primary"],
        prefix_hints=s["prefix_hints"], config_overrides=None, model_bundle=engine.model.bundle,
        model_threshold=engine.model.threshold,
        **{k: v for k, v in s["cfg"].items() if k in utils.process_drawing_text.__code__.co_varnames}, **kw)
    assert (ours["Discipline"], ours["Sub Discipline"]) == (theirs["discipline"], theirs["sub_discipline"])


def test_the_buildings_pass_sends_only_the_page_that_was_read(tmp_path):
    """SO-20260396 GEN-07372, a 1,034-page spec read as one Manual from its first page: the pass sent the whole
    PDF, so Azure read (and billed) every page, and a spec section deep inside ("CRITICAL CARE UNIT ENTRANCES")
    gave the Building. EDDE sends a manual's first page only (learning/30)."""
    import fitz

    many = str(tmp_path / "manual.pdf")
    doc = fitz.open()
    for i in range(3):
        doc.new_page().insert_text((72, 72), f"PAGE {i + 1}")
    doc.save(many)
    doc.close()
    one = cl._page_for_azure(many, str(tmp_path / "work"), 0)
    with fitz.open(one) as d:
        assert d.page_count == 1 and "PAGE 1" in d[0].get_text()
    single = str(tmp_path / "sheet.pdf")
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "A-101")
    doc.save(single)
    doc.close()
    assert cl._page_for_azure(single, str(tmp_path / "work"), 0) == single
