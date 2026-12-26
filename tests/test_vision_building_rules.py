"""edde-vision's own building rules in vision_engine (learning/27), on top of the ported EDDE matcher.

The ported tests (test_engine_building_*.py) stay as EDDE wrote them; these cover what vision changed.
"""
from types import SimpleNamespace

from test_engine_building_classify import VOCAB, _bundle

from vision_engine.building_classify import classify_building_row


def _row(**kw):
    base = dict(org_db="uhn", site="Toronto General", locations_by_site=VOCAB, bundle=_bundle())
    base.update(kw)
    return classify_building_row(**base)


def test_a_building_the_title_block_names_beats_the_models_preference():
    # UHN-000137 ("PROJECT: PMCRT 4FL"), 1406_A003 ("65 CARL HALL ROAD" in the address box), Torre del Lago
    # (the project box): the sheet prints its building where it says what the sheet is for, and the per-org
    # model, which prefers the building it saw most, used to blank it.
    result = _row(description="MAIN BUILDING PLAN", title_block_text="MAIN BUILDING RENOVATION")
    assert result["building"] == "Main Building"
    assert result["building_needs_review"] is False
    assert "model preferred Eaton Building" in result["building_evidence"]
    assert "named in the title block" in result["building_evidence"]


def test_a_building_named_only_on_the_drawing_still_defers_to_the_model():
    # UHN-000014 prints "Mount Sinai" on the drawing, not in its project / site / address boxes; the sheet is
    # 610 / 620 (Echo too), and the model's veto is right. So are the floor words matched as buildings
    # ("Sub-Basement", "level 4"): none is in those boxes.
    for title_block in ("", "HAND WASH SINK REPLACEMENT"):
        result = _row(description="MAIN BUILDING PLAN", title_block_text=title_block)
        assert result["building"] == "Main Building"
        assert result["building_needs_review"] is True, title_block


def test_the_title_block_rule_needs_the_sheet_on_one_of_the_orgs_sites():
    # OLF-0117 "PLAYGROUND REPLACEMENT": the school is not one of the org's site names, so the matcher searched
    # the whole org and found "Playground", a building of the site "Multi-Site Projects", not of the school.
    result = _row(site="Somewhere Else", description="MAIN BUILDING PLAN", title_block_text="MAIN BUILDING RENOVATION")
    assert result["building_needs_review"] is True


def test_a_title_block_listing_several_of_the_orgs_buildings_does_not_settle_one():
    # AE-17283 (Metrolinx rail crossing) prints "57, 65, AND 75 CARL HALL ROAD": the matcher finds only the
    # whole phrase "75 carl hall road", but the address box names 65 and 75 Carl Hall Road, both org buildings.
    from vision_engine.building_artifact import BuildingBundle

    site = "Downsview Park"
    vocab = {site: [{"value": v, "recursive_value": v, "depth": 0, "parent_value": None, "site_name": site}
                    for v in ("65 Carl Hall Road", "75 Carl Hall Road", "70 Canuck Ave")]}
    heads = _bundle(classes=("70 Canuck Ave", "75 Carl Hall Road"), proba=(0.6, 0.4)).for_org("uhn")
    bundle = BuildingBundle(schema_version=1, model_version="v-test", trained_at="", features=("description",),
                            recommended_threshold=0.8, orgs={"uhn": heads})
    listed = _row(site=site, locations_by_site=vocab, bundle=bundle, description="KEY PLAN",
                  ocr_text="57, 65, AND 75 CARL HALL ROAD", title_block_text="57, 65, AND 75 CARL HALL ROAD, TORONTO")
    assert listed["building"] == "75 Carl Hall Road"
    assert listed["building_needs_review"] is True
    one = _row(site=site, locations_by_site=vocab, bundle=bundle, description="ASK-FENCE",
               ocr_text="65 CARL HALL ROAD, DOWNSVIEW PARK", title_block_text="65 CARL HALL ROAD, DOWNSVIEW PARK")
    assert (one["building"], one["building_needs_review"]) == ("65 Carl Hall Road", False)


def test_every_address_of_a_numbered_list_is_named():
    from vision_engine.building_classify import expand_address_lists

    added = lambda t: expand_address_lists(t)[len(t):].split("\n")[1:]  # noqa: E731
    assert added("57, 65, AND 75 CARL HALL ROAD, TORONTO") == [
        "57 CARL HALL ROAD", "65 CARL HALL ROAD", "75 CARL HALL ROAD"]
    assert added("12 & 14 KING ST W\nTORONTO") == ["12 KING ST W", "14 KING ST W"]
    for single in ("65 CARL HALL ROAD, DOWNSVIEW PARK", "610/620 University Avenue", "INSURGENTES SUR 1228, 1er PISO"):
        assert added(single) == [], single


def test_classify_read_hands_the_engine_the_title_blocks_project_site_and_address(monkeypatch):
    from extract import classification as cl
    from vision_engine import edde_building

    seen = {}

    def capture(ctx, **kw):
        seen.update(kw)
        return {"buildings": "", "building_needs_review": False}

    monkeypatch.setattr(edde_building, "building_columns_for_row", capture)
    engine = cl.load_engine()
    engine.model = None
    locs = {"Princess Margaret Cancer Centre": [
        {"value": "Princess Margaret Cancer Research Tower", "depth": 0}]}
    org = cl.OrgClassify(org="uhn", building=SimpleNamespace(locations_by_site=locs))
    cl.classify_read(engine, org, cleaned_values={
        "title": "SPECIFICATIONS", "document_number": "E-001", "site": "Princess Margaret Cancer Centre",
        "project_name": "PMCRT 4FL, 200kV MICROSCOPE", "building_address": "101 College Street"},
        project_text="PMCRT 4FL", pdf_text="", has_text=False, text_incomplete=False, path="", enrich_ocr=False)
    block = seen.get("title_block_text") or ""
    for printed in ("PMCRT 4FL, 200kV MICROSCOPE", "101 College Street", "Princess Margaret Cancer Centre",
                    "Princess Margaret Cancer Research Tower"):
        assert printed in block, (printed, block)
    assert "SPECIFICATIONS" not in block  # the sheet title names the view, not the building


# -- a printed discipline naming two of the org's disciplines settles neither (learning/27) ----------------------

def test_a_printed_discipline_naming_two_org_disciplines_does_not_choose_one():
    # UHN-000096 prints "MECHANICAL ELECTRICAL", PKWD-00006 "MECHANICAL & ELECTRICAL". Both loosely contain
    # Mechanical and Electrical; the first of the org's disciplines (a frozenset, whose order changes from one
    # process to the next) won, so the same sheet came out Mechanical in one re-clean and Electrical in the next.
    from extract import classification as cl

    for order in (["Electrical", "Mechanical", "Architectural"], ["Mechanical", "Electrical", "Architectural"]):
        tax = type("T", (), {"valid_disciplines": order})()
        for printed in ("MECHANICAL ELECTRICAL", "MECHANICAL & ELECTRICAL"):
            cell, rule = cl.prefer_printed_discipline("Architectural;Cover Page", printed, tax, drawing_number="CP-000")
            assert (cell, rule) == ("Architectural;Cover Page", ""), (order, printed)
        cell, rule = cl.prefer_printed_discipline("Architectural;Cover Page", "MECHANICAL", tax, drawing_number="M-1")
        assert cell.startswith("Mechanical") and rule == "discipline_printed"


# -- the S-sheet keyword step: EDDE's main script runs it after the engine; vision did not (learning/27) ---------

def test_an_s_sheet_is_decided_by_its_whole_sheets_keywords_as_edde_does(monkeypatch):
    # CNT-00066 "S.3": the engine reads it as Site from "PARKING LEVEL"; the sheet is slab and wall details.
    import vision_engine
    from extract import classification as cl
    from test_engine_discipline_prefix_gate import CNT66_OCR

    def engine_says_site(**_kw):
        return {"discipline": "Site", "sub_discipline": "Landscaping", "confidence": {"Site": 40.0},
                "discipline_source": "site_description", "discipline_fallback_reason": ""}

    monkeypatch.setattr(vision_engine, "classify_row", engine_says_site)
    engine = cl.load_engine()
    engine.model = None
    org = cl.OrgClassify(org="")
    row = cl.classify_sheet(engine, org, site="", description="PLAN, PARKING LEVEL - P3", drawing_number="S.3",
                            project="", ocr_text=CNT66_OCR)
    assert (row["Discipline"], row["Sub Discipline"]) == ("Structural", "")
    assert row["discipline_source"] == "s_sheet_keywords"
    assert row["disciplines_cell"] == "Structural"
    other = cl.classify_sheet(engine, org, site="", description="PLAN, PARKING LEVEL - P3", drawing_number="A-3",
                              project="", ocr_text=CNT66_OCR)
    assert other["Discipline"] == "Site"  # only S sheets


def test_the_s_sheet_step_follows_edde_s_config_switch(tmp_path):
    from extract import classification as cl

    ini = tmp_path / "config.ini"
    ini.write_text("[TRANSFORMER_EXTRACTION_SETTINGS]\ndiscipline_s_sheet_keywords = 0\n", encoding="utf-8")
    assert cl.read_settings(str(ini))["s_sheet_keywords"] is False
    assert cl.read_settings(str(tmp_path / "missing.ini"))["s_sheet_keywords"] is True  # EDDE's default
    assert cl.load_engine(str(ini)).sheet_keywords == []


# -- a list of sibling zones names none of them (learning/28) -----------------------------------------------------

def _floors_vocab():
    from test_engine_building_classify import _node

    site, b = "Toronto General", "Main Building"
    nodes = [_node(b, b, 0, None, site)]
    for leaf in ("Basement", "Ground", "Floor 01", "Floor 02", "Floor 03", "Roof", "Facets"):
        nodes.append(_node(leaf, f"{b}>{leaf}", 1, b, site))
    for leaf in ("Facet 1", "Facet 2", "Facet 3"):
        nodes.append(_node(leaf, f"{b}>Facets>{leaf}", 2, "Facets", site))
    nodes.append(_node("North", f"{b}>Floor 03>North", 2, "Floor 03", site))
    return {site: nodes}


def test_zones_the_text_names_as_a_list_name_none_of_them():
    # UHN-000025 (cover page / project directory: "BASEMENT ... GROUND ... LEVEL 01 ... 2ND FLOOR"), 70 Canuck's drawing
    # list, MBS specification sheets whose key plan prints "FACET 1 ... FACET 8": every zone the text names was
    # written, 2 of 59 such zones in Echo's labels. A list of sibling zones says nothing about which one the sheet is.
    body = "MAIN BUILDING  DRAWING LIST  BASEMENT PLAN  GROUND FLOOR PLAN  2ND FLOOR PLAN  ROOF PLAN"
    listed = _row(locations_by_site=_floors_vocab(), description="COVER PAGE", ocr_text=body)
    assert listed["building"] == "Main Building"
    assert listed["zones"] == [], listed["zones"]
    legend = _row(locations_by_site=_floors_vocab(), description="SPECIFICATIONS",
                  ocr_text="MAIN BUILDING KEY PLAN FACET 1 FACET 2 FACET 3")
    assert legend["zones"] == [], legend["zones"]                      # nor their parent "Facets"


def test_the_title_picks_its_zone_out_of_a_list():
    # Bldg 103 "FOUNDATION PLAN", a "2ND FLOOR PLAN" whose notes list every level: the title says which one.
    body = "MAIN BUILDING  BASEMENT  GROUND FLOOR  2ND FLOOR  ROOF"
    result = _row(locations_by_site=_floors_vocab(), description="SECOND FLOOR PLAN", ocr_text=body)
    assert result["zones"] == ["Floor 02"], result["zones"]
    assert "Floor 02" in result["building_combined"]


def test_two_zones_named_are_not_a_list():
    # UHN-000014: "14th floor" and "17th floor" (Echo: Floor 14, Floor 17); fewer than three siblings stay as EDDE wrote them
    result = _row(locations_by_site=_floors_vocab(), description="FIRE SAFETY PLAN",
                  ocr_text="MAIN BUILDING 2ND FLOOR ... ROOF ACCESS")
    assert sorted(result["zones"]) == ["Floor 02", "Roof"], result["zones"]


def test_a_list_cannot_come_back_through_other_zones_or_their_parents():
    # The engine keeps 6 zones: dropping only a sibling group let the next zones of the same list in (BENZ spec sheets:
    # "Roof;Quadrant D;Overall"), and a kept child brought its floor back (UHN-000025's "north" -> Floor 03). Three or
    # more zones named in the text are one list, whatever their parents.
    body = "MAIN BUILDING  2ND FLOOR  BASEMENT  ROOF  NORTH"
    result = _row(locations_by_site=_floors_vocab(), description="PROJECT DIRECTORY", ocr_text=body)
    assert result["zones"] == [], result["zones"]


# -- the printed discipline: one word only for a loose match; sub-disciplines of the new primary only (learning/28) --

def _tax_with_subs():
    return type("T", (), {
        "valid_disciplines": frozenset({"Architectural", "Electrical", "Mechanical", "Structural", "Site"}),
        "valid_sub_disciplines": {"architectural": frozenset({"floor plan", "elevations", "life safety"}),
                                  "electrical": frozenset({"lighting", "power distribution equipment", "life safety"}),
                                  "mechanical": frozenset({"hvac", "life safety"}),
                                  "structural": frozenset({"framing"}),
                                  "site": frozenset({"landscaping"})},
    })()


def test_a_title_starting_with_a_discipline_word_is_not_a_printed_discipline():
    # E-401 (Downsview, MMM Group): title "STRUCTURAL EXTERIOR LIGHTING PLAN & LUMINAIRE SCHEDULE", no discipline label
    # on the sheet; vision gave "Structural Exterior" as printed and the loose match made the lighting sheet Structural.
    from extract import classification as cl

    tax = _tax_with_subs()
    cell, rule = cl.prefer_printed_discipline("Electrical;Lighting", "Structural Exterior", tax, drawing_number="E-401")
    assert (cell, rule) == ("Electrical;Lighting", "")
    # one printed word still matches loosely: a truncated read (jan6067 "ELECTRICA") and Spanish (MEX-04021 "ESTRUCTURAL")
    assert cl.prefer_printed_discipline("Site;Landscaping", "ELECTRICA", tax, drawing_number="IE-1")[0] == "Electrical"
    assert cl.prefer_printed_discipline("Architectural;Elevations", "ESTRUCTURAL", tax,
                                        drawing_number="E-6")[0] == "Structural"


def test_the_printed_discipline_keeps_only_its_own_sub_disciplines():
    # 70 Canuck base drawings: printed ARCHITECTURAL over the engine's Mechanical;HVAC gave "Architectural;HVAC";
    # jan6067 "Electrical;Landscaping", MEX-04021 "Structural;Elevations": the old primary's subs, not the sheet's.
    from extract import classification as cl

    tax = _tax_with_subs()
    assert cl.prefer_printed_discipline("Mechanical;HVAC", "ARCHITECTURAL", tax)[0] == "Architectural"
    assert cl.prefer_printed_discipline("Electrical;Life Safety;Lighting", "Mechanical", tax)[0] == "Mechanical;Life Safety"
    # a taxonomy without sub-discipline lists (tests, an org fetch that failed) keeps them as before
    bare = type("T", (), {"valid_disciplines": frozenset({"Architectural", "Mechanical"})})()
    assert cl.prefer_printed_discipline("Mechanical;HVAC", "ARCHITECTURAL", bare)[0] == "Architectural;HVAC"


def test_the_client_line_is_one_of_the_title_block_boxes():
    # SO-20260396 (toh), 2026-12-03: Elekta's sheets name toh's building only in the client line ("THE OTTAWA HOSPITAL
    # CANCER CENTRE"). Once Site became that building's site (General Campus), the per-org head preferred "Main" and
    # the printed building was blanked for review on 3 of 40 sheets: the client line now counts as a title-block box.
    from extract.classification import title_block_text_of

    values = {"project_name": "ELEKTA UNITY MR LINAC", "client": "THE OTTAWA HOSPITAL CANCER CENTRE",
              "site": "General Campus", "building_address": None}
    text = title_block_text_of(values, None)
    assert "THE OTTAWA HOSPITAL CANCER CENTRE" in text and "ELEKTA UNITY MR LINAC" in text
    assert title_block_text_of({"client": None, "site": None}, None) == ""
