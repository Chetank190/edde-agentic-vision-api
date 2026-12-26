"""
EDDE glue: organization auto-detection with a cold-index retry.

The deployed API answers detection from an in-memory prefix index and rebuilds
it in the background when cold. A cold answer is inconclusive, so EDDE retries
a few seconds later, as the desktop classifier does. Building / Zone
classification needs an organization, which makes this retry load-bearing.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

from .org_autodetect import (
    DETECT_COLD_RETRY_DELAYS,
    detection_worth_retrying,
    org_to_apply,
    sample_unique_ids,
)

_logger = logging.getLogger(__name__)

# The org-based steps (Site, Authors and Revision Status corrections, Buildings)
# need an org; a run on file names that are not Echo Unique IDs (MBS sheets named
# "AC147 - IFC - Bulletin 098") finds none, so say so on screen, not only in the log.
ORG_DB_SECTION = "TRANSFORMER_EXTRACTION_SETTINGS"


def org_not_detected_message() -> str:
    return (
        "Organization not recognised from the file names: client-based corrections "
        "(Site, Authors, Revision Status, Buildings) are OFF for this run. To turn them "
        f"on, set org_db in config.ini [{ORG_DB_SECTION}] (e.g. org_db = mbs)."
    )


def detect_organization_with_retry(
    ids: Sequence[str],
    *,
    detect: Optional[Callable[[Sequence[str]], Any]] = None,
    sleep: Callable[[float], None] = time.sleep,
    delays: Sequence[float] = DETECT_COLD_RETRY_DELAYS,
) -> Any:
    """
    Return the detection response, retrying after each delay while the
    server's index is cold. Exceptions from ``detect`` propagate.
    """
    if detect is None:
        from .org_metadata_api import detect_organization as detect

    detection = detect(ids)
    for delay in delays:
        if not detection_worth_retrying(detection):
            return detection
        _logger.info(
            "Organization auto-detect | cold server index, retrying in %.0fs", delay
        )
        sleep(delay)
        detection = detect(ids)
    return detection


# --- organization per sub-directory --------------------------------------------------
#
# One input folder can hold sub-directories of different clients (Unique ID prefixes).
# Each sub-directory is detected from its own IDs, so a small folder of another client
# is neither outvoted nor left out of a run-wide sample, and a mixed run no longer
# turns the org off for every folder.
#
# A prefix several orgs use (HS: ldsb and sncdsb) is credited by the server to the org
# with the most documents. Such a pick is only kept as "shared_prefix" (flagged) unless
# the folder name names a location of one candidate org ("Holy Saviour" -> sncdsb's
# "Holy Saviour Catholic School"); candidates are the server's pick and the orgs this
# run detected without doubt.


@dataclass(frozen=True)
class SubdirOrg:
    """The org a sub-directory runs with ("" = none) and why."""

    org_db: str
    # config: org_db set in config.ini | detected: the folder's own IDs |
    # folder_name: shared prefix settled by the folder name | shared_prefix: the
    # server's pick for a shared prefix, unconfirmed | run_fallback: no recognised
    # IDs, the run's one org | none | off: auto-detect off
    source: str
    id_count: int
    confidence: Optional[float] = None
    detail: str = ""


_WORD = re.compile(r"[a-z0-9]+")


def _words(text: Any) -> list:
    return _WORD.findall(str(text or "").casefold().replace("'", "").replace("’", ""))


def folder_location_match(folder: str, location_names: Iterable[str]) -> Optional[str]:
    """The first location whose name holds every word of ``folder``, else None.

    The folder needs a word of 3+ letters ("2024" or "A" names nothing).
    """
    wanted = _words(folder)
    if not any(len(w) >= 3 and w.isalpha() for w in wanted):
        return None
    for name in location_names:
        have = set(_words(name))
        if all(w in have for w in wanted):
            return str(name)
    return None


def _shared_prefixes(detection: Any) -> list:
    """The winner's prefixes, when every one of them is used by other orgs too."""
    if not isinstance(detection, dict):
        return []
    candidates = detection.get("candidates") or []
    diagnostics = detection.get("diagnostics") or {}
    winner = set(candidates[0].get("prefixes") or []) if candidates else set()
    shared = set(diagnostics.get("prefix_collisions") or []) if isinstance(diagnostics, dict) else set()
    return sorted(winner) if winner and winner <= shared else []


def _split_text(detection: Any) -> str:
    candidates = detection.get("candidates") if isinstance(detection, dict) else None
    parts = [
        f"{c.get('org_db')} {float(c.get('share') or 0):.0%}"
        for c in (candidates or [])
        if isinstance(c, dict) and c.get("org_db")
    ]
    return ", ".join(parts)


def plan_subdir_orgs(
    subdir_ids: Mapping[str, Sequence[str]],
    *,
    manual_org: str = "",
    auto_detect: bool = True,
    detect: Optional[Callable[[Sequence[str]], Any]] = None,
    sleep: Callable[[float], None] = time.sleep,
    location_names: Optional[Callable[[str], Iterable[str]]] = None,
) -> Dict[str, SubdirOrg]:
    """
    The org for each sub-directory, from the Unique IDs (file names) in it.

    - ``manual_org`` (config.ini org_db) applies to every sub-directory; no API call.
    - Otherwise each sub-directory is detected on its own IDs (up to 200, the
      server's majority vote: 80% share, half the IDs recognised).
    - A pick resting only on prefixes other orgs use too is checked against the
      folder name (``location_names(org)``: the org's site and building names).
    - A sub-directory whose IDs match no org takes the run's org when every
      recognised sub-directory agrees on one; a mixed one (two orgs, none at 80%)
      gets none. The first API failure stops further calls: the rest get none.
    """
    manual = str(manual_org or "").strip()
    plan: Dict[str, SubdirOrg] = {}
    if manual or not auto_detect:
        for subdir, ids in subdir_ids.items():
            plan[subdir] = SubdirOrg(
                manual, "config" if manual else "off", len(sample_unique_ids(ids))
            )
        return plan

    unrecognised = []
    shared: Dict[str, tuple] = {}  # subdir -> (server's org, shared prefixes)
    api_error: Optional[str] = None
    for subdir, ids in subdir_ids.items():
        sample = sample_unique_ids(ids)
        if not sample:
            unrecognised.append((subdir, 0))
            continue
        if api_error is not None:
            plan[subdir] = SubdirOrg("", "none", len(sample), detail=api_error)
            continue
        try:
            detection = detect_organization_with_retry(sample, detect=detect, sleep=sleep)
        except Exception as exc:  # API down: the rest of the run goes without an org
            api_error = f"org detection unavailable ({type(exc).__name__})"
            _logger.warning("Organization auto-detect failed | subdir=%s error=%s", subdir, exc)
            plan[subdir] = SubdirOrg("", "none", len(sample), detail=api_error)
            continue
        org = org_to_apply(detection, "")
        confidence = detection.get("confidence") if isinstance(detection, dict) else None
        if org and _shared_prefixes(detection):
            shared[subdir] = (org, _shared_prefixes(detection))
            plan[subdir] = SubdirOrg(org, "shared_prefix", len(sample), confidence)
        elif org:
            plan[subdir] = SubdirOrg(org, "detected", len(sample), confidence)
        elif _split_text(detection):
            plan[subdir] = SubdirOrg(
                "", "none", len(sample), confidence, detail=f"mixed: {_split_text(detection)}"
            )
        else:
            unrecognised.append((subdir, len(sample)))
        _logger.info(
            "Organization auto-detect | subdir=%s org=%r confidence=%s match_ratio=%s "
            "candidates=%r",
            subdir,
            org,
            confidence,
            detection.get("match_ratio") if isinstance(detection, dict) else None,
            (detection.get("candidates") or [])[:3] if isinstance(detection, dict) else None,
        )

    sure = {c.org_db for c in plan.values() if c.source == "detected"}
    names_cache: Dict[str, list] = {}

    def names_of(org: str) -> list:
        if org not in names_cache:
            try:
                names_cache[org] = list(location_names(org)) if location_names else []
            except Exception as exc:  # no names = no evidence; never fatal
                _logger.warning("Org location names unavailable | org=%r error=%s", org, exc)
                names_cache[org] = []
        return names_cache[org]

    for subdir, (server_org, prefixes) in shared.items():
        choice = plan[subdir]
        folder = os.path.basename(os.path.normpath(subdir))
        # A name only tells orgs apart: with the server's pick alone it proves nothing
        # (many boards have an "Our Lady of Fatima"), so the pick stays flagged.
        candidates = list(dict.fromkeys([server_org, *sorted(sure)]))
        matches = {}
        for org in candidates if len(candidates) >= 2 else []:
            hit = folder_location_match(folder, names_of(org))
            if hit:
                matches[org] = hit
        sure_matches = [o for o in matches if o in sure]
        pick = (next(iter(matches)) if len(matches) == 1
                else sure_matches[0] if len(sure_matches) == 1 else None)
        used_by = f"prefix {', '.join(prefixes)} is used by several orgs"
        if pick:
            plan[subdir] = SubdirOrg(pick, "folder_name", choice.id_count, choice.confidence,
                                     detail=f"{used_by}; folder name matches '{matches[pick]}'")
        else:
            plan[subdir] = SubdirOrg(server_org, "shared_prefix", choice.id_count,
                                     choice.confidence,
                                     detail=f"{used_by}; not confirmed by the folder name")
        _logger.info("Organization shared prefix | subdir=%s server=%r matches=%r -> %r",
                     subdir, server_org, matches, plan[subdir].org_db)

    run_orgs = {c.org_db for c in plan.values() if c.source in ("detected", "folder_name")}
    for subdir, count in unrecognised:
        if len(run_orgs) == 1 and api_error is None:
            plan[subdir] = SubdirOrg(
                next(iter(run_orgs)), "run_fallback", count,
                detail="file names match no org; the run's only org",
            )
        else:
            plan[subdir] = SubdirOrg(
                "", "none", count,
                detail=api_error
                or ("file names match no org; the run has "
                    + (f"{len(run_orgs)} orgs" if run_orgs else "no recognised org")),
            )
    return {subdir: plan[subdir] for subdir in subdir_ids}


def describe_subdir_orgs(plan: Mapping[str, SubdirOrg], root: str = "") -> tuple:
    """(console lines, any sub-directory left without an org) for the run's start."""
    choices = list(plan.values())
    if not choices or all(c.source == "off" for c in choices):
        return [], False
    orgs = {c.org_db for c in choices}
    plain = all(c.source in ("config", "detected", "run_fallback") for c in choices)
    if len(orgs) == 1 and "" not in orgs and plain:
        org = next(iter(orgs))
        if choices[0].source == "config":
            return [f"Organization from config.ini org_db: '{org}' (all sub-directories)"], False
        if len(choices) == 1:
            conf = float(choices[0].confidence or 0)
            return [f"Organization auto-detected from Unique IDs: '{org}' ({conf:.0%} of IDs)"], False
        return [
            f"Organization auto-detected from Unique IDs: '{org}' "
            f"(all {len(choices)} sub-directories)"
        ], False

    def label(subdir: str) -> str:
        try:
            return os.path.relpath(subdir, root) if root else subdir
        except ValueError:  # another drive
            return subdir

    names = {subdir: label(subdir) for subdir in plan}
    width = max(len(n) for n in names.values())
    lines = ["Organization per sub-directory (from Unique IDs):"]
    for subdir, c in plan.items():
        if c.org_db and c.source == "detected":
            what = f"'{c.org_db}' ({float(c.confidence or 0):.0%} of {c.id_count} IDs)"
        elif c.org_db and c.source == "run_fallback":
            what = f"'{c.org_db}' (the run's org: file names match no org)"
        elif c.org_db and c.source == "folder_name":
            what = f"'{c.org_db}' ({c.detail})"
        elif c.org_db and c.source == "shared_prefix":
            what = f"'{c.org_db}' CHECK ({c.detail})"
        elif c.org_db:
            what = f"'{c.org_db}' ({c.source})"
        else:
            what = f"none ({c.detail})" if c.detail else "none"
        lines.append(f"  {names[subdir].ljust(width)}  -> {what}")
    return lines, any(not c.org_db and c.source != "off" for c in choices)


def org_location_names(org_db: str) -> list:
    """The org's site and building names (baseline-cad-api /taxonomy, cached per run)."""
    from .org_locations_fetch import get_org_locations

    names = []
    for site, nodes in (get_org_locations(org_db) or {}).items():
        names.append(str(site))
        for node in nodes or []:
            if isinstance(node, dict) and str(node.get("depth", "0")) == "0" and node.get("value"):
                names.append(str(node["value"]))
    return names


def subdirs_without_org_message(count: int) -> str:
    return (
        f"No organization for {count} sub-director{'y' if count == 1 else 'ies'} "
        "(listed above): client-based corrections (Site, Authors, Revision Status, "
        "Buildings) are OFF there. To force one org for the whole run, set org_db in "
        f"config.ini [{ORG_DB_SECTION}]."
    )


@dataclass(frozen=True)
class OrgContext:
    """Everything org-specific a sub-directory batch reads."""

    org_db: str
    taxonomy: Any  # None without an org or when the API could not answer
    building: Any
    field_corrections: Any


class OrgContextCache:
    """Loads each org's taxonomy, Building/Zone and field-correction context once."""

    def __init__(
        self,
        load_taxonomy: Callable[[str], Any],
        load_building: Callable[[str], Any],
        load_field_corrections: Callable[[str], Any],
    ) -> None:
        self._loaders = (load_taxonomy, load_building, load_field_corrections)
        self._cache: Dict[str, OrgContext] = {}

    def get(self, org_db: str) -> OrgContext:
        org = str(org_db or "").strip()
        if org not in self._cache:
            load_taxonomy, load_building, load_field_corrections = self._loaders
            self._cache[org] = OrgContext(
                org_db=org,
                taxonomy=load_taxonomy(org) if org else None,
                building=load_building(org),
                field_corrections=load_field_corrections(org),
            )
        return self._cache[org]
