"""
Organization check at batch creation (learning/16 §5.5).

The server detects the org from the batch's file names with the same function
and rules the CLI uses (plan_subdir_orgs), then compares it with the org the
wizard project claims (project.organization.dbName). A different org holds the
batch until the user picks one (POST /batches/{id}/org).
"""
from __future__ import annotations

import os
import time
from typing import Callable, Dict, Iterable, Optional

from vision_engine.edde_org import org_location_names, plan_subdir_orgs

_STRONG = ("detected", "folder_name", "run_fallback")


def _subdir_ids(folder_name: str, files: Iterable[str]) -> Dict[str, list]:
    groups: Dict[str, list] = {}
    for rel in files:
        parent = os.path.dirname(str(rel).replace("\\", "/"))
        key = f"{folder_name}/{parent}" if parent else folder_name
        groups.setdefault(key, []).append(os.path.splitext(os.path.basename(str(rel)))[0])
    return groups


def check_org(
    folder_name: str,
    files: Iterable[str],
    claim: str,
    *,
    detect: Optional[Callable] = None,
    location_names: Optional[Callable] = None,
    auto_detect: Optional[bool] = None,
    sleep: Callable[[float], None] = time.sleep,
) -> dict:
    claim = str(claim or "").strip()
    if auto_detect is None:
        from vision_engine.org_metadata_api import org_metadata_api_configured

        auto_detect = org_metadata_api_configured()
    plan = plan_subdir_orgs(
        _subdir_ids(folder_name, files),
        manual_org="",
        auto_detect=bool(auto_detect),
        detect=detect,
        sleep=sleep,
        location_names=location_names or org_location_names,
    )
    detected = {
        subdir: {"org_db": c.org_db or None, "source": c.source, "detail": c.detail}
        for subdir, c in plan.items()
    }

    def result(status: str, org_db: Optional[str]) -> dict:
        return {"status": status, "org_db": org_db, "claim": claim or None, "detected": detected}

    found = {c.org_db for c in plan.values() if c.org_db}
    strong = {c.org_db for c in plan.values() if c.org_db and c.source in _STRONG}
    shared = [c for c in plan.values() if c.org_db and c.source == "shared_prefix"]
    if not claim:
        return result("detected_only", next(iter(found))) if len(found) == 1 else result("no_claim", None)
    if strong - {claim}:
        return result("mismatch", None)
    if strong:
        return result("confirmed", claim)
    if shared:
        return result("confirmed_shared_prefix", claim)
    if any("unavailable" in (c.detail or "") for c in plan.values()):
        return result("unverified", claim)
    return result("claim_only", claim)


def resolve_org(batch: dict, org_db: str) -> None:
    """The user's pick after a mismatch: pin it and let the waves start."""
    batch["org_db"] = str(org_db or "").strip() or None
    batch["needs_org_confirmation"] = False
    check = dict(batch.get("org_check") or {})
    check["resolved_by"] = "user"
    check["resolved_org_db"] = batch["org_db"]
    batch["org_check"] = check
