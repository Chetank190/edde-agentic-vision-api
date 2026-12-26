# Ported from edde-api tests/test_edde_server_org_check.py (commit 808f3d7) by scripts/port_edde.py;
# see vision_engine/PORTED.md.
"""edde_server.org_check: server detection confirmed against the wizard's org (learning/17 Task 7)."""
from __future__ import annotations

from edde_server.org_check import check_org, resolve_org
from tests.test_subdir_org_plan import SCHOOLS, SERVER, fake_server, locations


def _files(prefix, n, sub=""):
    return [f"{sub}{prefix}-{i:05d}.pdf" for i in range(n)]


def _check(files, claim, server=SERVER, folder="Batch", **kw):
    return check_org(folder, files, claim, detect=fake_server(server), location_names=locations, auto_detect=True, **kw)


def test_confirmed_when_detection_matches_claim():
    result = _check(_files("SNCDSB", 20), "sncdsb")
    assert result["status"] == "confirmed" and result["org_db"] == "sncdsb"
    assert result["claim"] == "sncdsb"
    assert result["detected"]["Batch"]["org_db"] == "sncdsb"
    assert result["detected"]["Batch"]["source"] == "detected"


def test_mismatch_when_detection_differs():
    result = _check(_files("UHN", 20), "sncdsb")
    assert result["status"] == "mismatch" and result["org_db"] is None


def test_one_disagreeing_sub_folder_is_a_mismatch():
    files = _files("SNCDSB", 10, "a/") + _files("UHN", 10, "b/")
    result = _check(files, "sncdsb")
    assert result["status"] == "mismatch"
    assert set(result["detected"]) == {"Batch/a", "Batch/b"}


def test_shared_prefix_not_contradicting_claim_is_confirmed():
    # HS: ldsb has most documents, sncdsb uses it too; nothing else to settle it.
    result = _check(_files("HS", 10), "sncdsb", server=SCHOOLS, folder="Lakeview")
    assert result["status"] == "confirmed_shared_prefix" and result["org_db"] == "sncdsb"


def test_claim_only_when_ids_match_no_org():
    result = _check(["scan 001.pdf", "scan 002.pdf"], "ckha")
    assert result["status"] == "claim_only" and result["org_db"] == "ckha"


def test_unverified_when_api_is_down():
    def down(_ids):
        raise ConnectionError("baseline-cad-api unreachable")

    result = check_org("Batch", _files("SNCDSB", 5), "sncdsb", detect=down, location_names=locations,
                       auto_detect=True, sleep=lambda _s: None)
    assert result["status"] == "unverified" and result["org_db"] == "sncdsb"


def test_no_claim_pins_the_one_detected_org():
    result = _check(_files("UHN", 10), "")
    assert result["status"] == "detected_only" and result["org_db"] == "uhn"


def test_no_claim_and_nothing_detected():
    result = _check(["scan.pdf"], "")
    assert result["status"] == "no_claim" and result["org_db"] is None


def test_auto_detect_off_is_claim_only():
    result = check_org("Batch", _files("UHN", 5), "sncdsb", detect=fake_server(SERVER), auto_detect=False)
    assert result["status"] == "claim_only" and result["org_db"] == "sncdsb"


def test_resolve_org():
    batch = {"org_db": None, "needs_org_confirmation": True,
             "org_check": {"status": "mismatch", "org_db": None}}
    resolve_org(batch, "uhn")
    assert batch["org_db"] == "uhn" and batch["needs_org_confirmation"] is False
    assert batch["org_check"]["resolved_by"] == "user"
    assert batch["org_check"]["status"] == "mismatch"
