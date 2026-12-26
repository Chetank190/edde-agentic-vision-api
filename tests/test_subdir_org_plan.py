# Ported from edde-api tests/test_subdir_org_plan.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""Organization per sub-directory: each folder detected from its own Unique IDs."""

import re
from collections import Counter
from pathlib import Path

import pytest

from vision_engine.edde_org import OrgContextCache, plan_subdir_orgs


def fake_server(prefix_owners, min_confidence=0.8, min_match_ratio=0.5):
    """baseline-cad-api's majority vote (org_metadata/org_detect.py), over a fixed index.

    ``prefix_owners``: prefix -> org, or a list of orgs (most documents first) for a
    prefix several orgs use; the first owner takes the votes, as on the server.
    """
    calls = []
    owners_of = {p: ([o] if isinstance(o, str) else list(o)) for p, o in prefix_owners.items()}

    def detect(ids):
        calls.append(list(ids))
        votes, total, org_prefixes, collisions = Counter(), len(ids), {}, set()
        for uid in ids:
            m = re.match(r"^([A-Za-z]{2,})", uid)
            owners = owners_of.get(m.group(1).upper()) if m else None
            if owners:
                votes[owners[0]] += 1
                org_prefixes.setdefault(owners[0], set()).add(m.group(1).upper())
                if len(owners) > 1:
                    collisions.add(m.group(1).upper())
        matched = sum(votes.values())
        candidates = [{"org_db": o, "votes": n, "share": round(n / matched, 4),
                       "prefixes": sorted(org_prefixes[o])}
                      for o, n in votes.most_common(5)]
        confidence = candidates[0]["share"] if candidates else 0.0
        ok = bool(candidates) and confidence >= min_confidence and matched / total >= min_match_ratio
        return {"organization": candidates[0]["org_db"] if ok else None,
                "confidence": confidence, "match_ratio": matched / total if total else 0.0,
                "ambiguous": not ok, "candidates": candidates,
                "diagnostics": {"cache_hit": True, "prefix_collisions": sorted(collisions)}}

    detect.calls = calls
    return detect


SERVER = {"SNCDSB": "sncdsb", "UHN": "uhn", "PMH": "uhn", "BENZ": "mbs"}

# The real case (Drawing updates up till April 2026): three sncdsb schools; HS and OLF
# are prefixes other boards use more, so the server alone names ldsb and ncdsb.
SCHOOLS = {"HA": "sncdsb", "HS": ["ldsb", "sncdsb"], "OLF": ["ncdsb", "sncdsb"]}
LOCATIONS = {
    "sncdsb": ["Holy Angels' Catholic School", "Our Lady of Fatima Catholic School",
               "Holy Saviour Catholic School"],
    "ldsb": ["Lakeview Public School"],
    "ncdsb": ["Our Lady of Fatima (St. Catharines)(174)", "St. Mary"],
}


def locations(org):
    return LOCATIONS.get(org, [])


def ids(prefix, n):
    return [f"{prefix}-{i:05d}" for i in range(n)]


def _no_sleep(_s):
    pass


def test_each_sub_directory_gets_the_org_of_its_own_ids():
    detect = fake_server(SERVER)
    plan = plan_subdir_orgs(
        {"run/a": ids("SNCDSB", 300), "run/b": ids("UHN", 12)},
        manual_org="", auto_detect=True, detect=detect, sleep=_no_sleep,
    )
    assert plan["run/a"].org_db == "sncdsb" and plan["run/a"].source == "detected"
    assert plan["run/b"].org_db == "uhn" and plan["run/b"].source == "detected"
    # The old run-wide sample (first 200 IDs) never reached run/b's IDs.
    assert all(c[0].startswith("UHN") for c in detect.calls if any("UHN" in i for i in c))
    assert max(len(c) for c in detect.calls) == 200  # still capped per call


def test_a_small_folder_of_another_org_is_no_longer_outvoted():
    plan = plan_subdir_orgs(
        {"run/a": ids("SNCDSB", 90), "run/b": ids("BENZ", 10)},
        manual_org="", auto_detect=True, detect=fake_server(SERVER), sleep=_no_sleep,
    )
    assert (plan["run/a"].org_db, plan["run/b"].org_db) == ("sncdsb", "mbs")


def test_folder_with_no_recognised_ids_takes_the_one_org_of_the_run():
    plan = plan_subdir_orgs(
        {"run/a": ids("SNCDSB", 5), "run/b": ["AC147 - IFC - Bulletin 098", "1234"]},
        manual_org="", auto_detect=True, detect=fake_server(SERVER), sleep=_no_sleep,
    )
    assert plan["run/b"].org_db == "sncdsb"
    assert plan["run/b"].source == "run_fallback"


def test_folder_with_no_recognised_ids_gets_none_when_the_run_has_two_orgs():
    plan = plan_subdir_orgs(
        {"run/a": ids("SNCDSB", 5), "run/b": ids("UHN", 5), "run/c": ["notes", "1234"]},
        manual_org="", auto_detect=True, detect=fake_server(SERVER), sleep=_no_sleep,
    )
    assert plan["run/c"].org_db == "" and plan["run/c"].source == "none"


def test_a_mixed_folder_gets_none_and_says_how_it_split():
    plan = plan_subdir_orgs(
        {"run/mixed": ids("SNCDSB", 6) + ids("UHN", 4)},
        manual_org="", auto_detect=True, detect=fake_server(SERVER), sleep=_no_sleep,
    )
    choice = plan["run/mixed"]
    assert choice.org_db == "" and choice.source == "none"
    assert "sncdsb 60%" in choice.detail and "uhn 40%" in choice.detail


def test_a_mixed_folder_does_not_feed_the_fallback():
    plan = plan_subdir_orgs(
        {"run/mixed": ids("SNCDSB", 6) + ids("UHN", 4), "run/x": ["notes"]},
        manual_org="", auto_detect=True, detect=fake_server(SERVER), sleep=_no_sleep,
    )
    assert plan["run/x"].org_db == ""


def test_shared_prefixes_are_settled_by_the_folder_names():
    plan = plan_subdir_orgs(
        {"in/Holy Angels": ids("HA", 18), "in/Holy Saviour": ids("HS", 20),
         "in/Our Lady of Fatima": ids("OLF", 7)},
        auto_detect=True, detect=fake_server(SCHOOLS), sleep=_no_sleep,
        location_names=locations,
    )
    assert {k: (c.org_db, c.source) for k, c in plan.items()} == {
        "in/Holy Angels": ("sncdsb", "detected"),
        # only sncdsb has a location of that name
        "in/Holy Saviour": ("sncdsb", "folder_name"),
        # sncdsb and ncdsb both have one: the org this run already has wins
        "in/Our Lady of Fatima": ("sncdsb", "folder_name"),
    }
    assert "Holy Saviour Catholic School" in plan["in/Holy Saviour"].detail
    assert "HS" in plan["in/Holy Saviour"].detail


def test_shared_prefix_without_name_evidence_keeps_the_server_pick_and_says_so():
    plan = plan_subdir_orgs(
        {"in/Holy Angels": ids("HA", 18), "in/Batch 2": ids("HS", 20)},
        auto_detect=True, detect=fake_server(SCHOOLS), sleep=_no_sleep,
        location_names=locations,
    )
    assert (plan["in/Batch 2"].org_db, plan["in/Batch 2"].source) == ("ldsb", "shared_prefix")
    assert "HS" in plan["in/Batch 2"].detail


def test_shared_prefix_folder_matching_two_outside_orgs_keeps_the_server_pick():
    plan = plan_subdir_orgs(
        {"in/Our Lady of Fatima": ids("OLF", 7)},  # no other org in the run
        auto_detect=True, detect=fake_server(SCHOOLS), sleep=_no_sleep,
        location_names=locations,
    )
    assert (plan["in/Our Lady of Fatima"].org_db,
            plan["in/Our Lady of Fatima"].source) == ("ncdsb", "shared_prefix")


def test_locations_unavailable_counts_as_no_name_evidence():
    def down(org):
        raise ConnectionError("taxonomy endpoint down")

    plan = plan_subdir_orgs(
        {"in/Holy Angels": ids("HA", 3), "in/Holy Saviour": ids("HS", 3)},
        auto_detect=True, detect=fake_server(SCHOOLS), sleep=_no_sleep, location_names=down,
    )
    assert plan["in/Holy Saviour"].source == "shared_prefix"


def test_shared_prefix_sub_directory_does_not_feed_the_fallback():
    plan = plan_subdir_orgs(
        {"in/Batch 2": ids("HS", 5), "in/notes": ["readme", "1234"]},
        auto_detect=True, detect=fake_server(SCHOOLS), sleep=_no_sleep,
        location_names=locations,
    )
    assert plan["in/notes"].org_db == ""


@pytest.mark.parametrize("folder, names, expected", [
    ("Holy Angels", ["Holy Angels' Catholic School"], "Holy Angels' Catholic School"),
    ("holy  saviour", ["Holy Saviour Catholic School"], "Holy Saviour Catholic School"),
    ("St. Mary’s", ["St Marys Secondary"], "St Marys Secondary"),
    ("Holy Angels", ["Holy Cross"], None),
    ("Batch 2", ["Batch Plant 2"], "Batch Plant 2"),
    ("2024", ["2024 Addition"], None),  # no word to match on
    ("A", ["A Block"], None),
])
def test_folder_name_matches_a_location_when_every_word_is_in_it(folder, names, expected):
    from vision_engine.edde_org import folder_location_match

    assert folder_location_match(folder, names) == expected


def test_manual_org_applies_everywhere_without_asking_the_api():
    detect = fake_server(SERVER)
    plan = plan_subdir_orgs({"run/a": ids("UHN", 3), "run/b": ids("BENZ", 3)},
                            manual_org="sncdsb", auto_detect=True, detect=detect)
    assert {c.org_db for c in plan.values()} == {"sncdsb"}
    assert {c.source for c in plan.values()} == {"config"}
    assert detect.calls == []


def test_auto_detect_off_leaves_every_folder_without_an_org():
    detect = fake_server(SERVER)
    plan = plan_subdir_orgs({"run/a": ids("UHN", 3)}, manual_org="", auto_detect=False,
                            detect=detect)
    assert plan["run/a"].org_db == "" and plan["run/a"].source == "off"
    assert detect.calls == []


def test_api_failure_stops_asking_and_leaves_folders_without_an_org():
    calls = []

    def down(ids_):
        calls.append(ids_)
        raise ConnectionError("baseline-cad-api unreachable")

    plan = plan_subdir_orgs({"run/a": ids("UHN", 3), "run/b": ids("BENZ", 3)},
                            manual_org="", auto_detect=True, detect=down, sleep=_no_sleep)
    assert len(calls) == 1
    assert {c.org_db for c in plan.values()} == {""}
    assert all("unavailable" in c.detail for c in plan.values())


def test_cold_index_is_retried_per_call():
    answers = iter([
        {"organization": None, "ambiguous": True, "match_ratio": 0.0, "candidates": [],
         "diagnostics": {"cache_hit": False}},
        {"organization": "uhn", "ambiguous": False, "confidence": 1.0, "match_ratio": 1.0,
         "candidates": [{"org_db": "uhn", "votes": 3, "share": 1.0}],
         "diagnostics": {"cache_hit": True}},
    ])
    slept = []
    plan = plan_subdir_orgs({"run/a": ids("UHN", 3)}, manual_org="", auto_detect=True,
                            detect=lambda _ids: next(answers), sleep=slept.append)
    assert plan["run/a"].org_db == "uhn" and slept == [2.0]


def test_summary_is_one_line_when_the_run_has_one_org():
    from vision_engine.edde_org import SubdirOrg, describe_subdir_orgs

    one = {"in/a": SubdirOrg("sncdsb", "detected", 55, 1.0)}
    assert describe_subdir_orgs(one, "in") == (
        ["Organization auto-detected from Unique IDs: 'sncdsb' (100% of IDs)"], False
    )
    two = {"in/a": SubdirOrg("sncdsb", "detected", 55, 1.0),
           "in/b": SubdirOrg("sncdsb", "run_fallback", 3)}
    assert describe_subdir_orgs(two, "in") == (
        ["Organization auto-detected from Unique IDs: 'sncdsb' (all 2 sub-directories)"], False
    )
    manual = {"in/a": SubdirOrg("uhn", "config", 5)}
    assert describe_subdir_orgs(manual, "in")[0] == [
        "Organization from config.ini org_db: 'uhn' (all sub-directories)"
    ]
    assert describe_subdir_orgs({"in/a": SubdirOrg("", "off", 5)}, "in") == ([], False)


def test_summary_lists_each_folder_when_orgs_differ():
    import os

    from vision_engine.edde_org import SubdirOrg, describe_subdir_orgs

    root = os.path.join("D:", os.sep, "in")
    plan = {
        root: SubdirOrg("sncdsb", "detected", 55, 1.0),
        os.path.join(root, "new"): SubdirOrg("uhn", "detected", 12, 0.96),
        os.path.join(root, "mix"): SubdirOrg("", "none", 10, 0.6, "mixed: sncdsb 60%, uhn 40%"),
    }
    lines, any_none = describe_subdir_orgs(plan, root)
    assert lines == [
        "Organization per sub-directory (from Unique IDs):",
        "  .    -> 'sncdsb' (100% of 55 IDs)",
        "  new  -> 'uhn' (96% of 12 IDs)",
        "  mix  -> none (mixed: sncdsb 60%, uhn 40%)",
    ]
    assert any_none


def test_summary_marks_folder_name_and_unconfirmed_shared_prefix_choices():
    from vision_engine.edde_org import SubdirOrg, describe_subdir_orgs

    plan = {
        "in/Holy Saviour": SubdirOrg("sncdsb", "folder_name", 20, 1.0,
                                     "prefix HS is used by several orgs; folder name matches "
                                     "'Holy Saviour Catholic School'"),
        "in/Batch 2": SubdirOrg("ldsb", "shared_prefix", 20, 1.0,
                                "prefix HS is used by several orgs; not confirmed"),
    }
    lines, _ = describe_subdir_orgs(plan, "in")
    assert lines[1] == ("  Holy Saviour  -> 'sncdsb' (prefix HS is used by several orgs; "
                        "folder name matches 'Holy Saviour Catholic School')")
    assert lines[2] == ("  Batch 2       -> 'ldsb' CHECK (prefix HS is used by several orgs; "
                        "not confirmed)")


def test_context_cache_loads_each_org_once():
    loaded = []

    def loader(kind):
        return lambda org: loaded.append((kind, org)) or f"{kind}:{org}"

    cache = OrgContextCache(loader("taxonomy"), loader("building"), loader("fields"))
    first = cache.get("uhn")
    assert cache.get("uhn") is first
    assert (first.org_db, first.taxonomy, first.building, first.field_corrections) == (
        "uhn", "taxonomy:uhn", "building:uhn", "fields:uhn",
    )
    cache.get("sncdsb")
    assert sorted(o for _, o in loaded) == ["sncdsb"] * 3 + ["uhn"] * 3


def test_context_cache_has_no_taxonomy_without_an_org():
    cache = OrgContextCache(lambda o: pytest.fail("taxonomy fetched for no org"),
                            lambda o: f"building:{o}", lambda o: f"fields:{o}")
    ctx = cache.get("")
    assert ctx.taxonomy is None and ctx.building == "building:"
