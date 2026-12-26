"""
Score (row, candidate building) pairs, so cold-start transfers across orgs.

The problem this solves. A generic cross-org building *classifier* scores 0.9%
leave-one-org-out, because the label space is org-specific: "Mercedes-Benz
Stadium" exists only in mbs and a model trained on it knows nothing about
Kingston. That measurement is why the shipped design is one head per
organization, and why an organization with no labelled rows gets the hand-tuned
matcher in ``building_zeroshot`` instead.

The reframing. Do not predict the label -- **score the pair**. For a row, take
the organization's own taxonomy as the candidate set and ask, for each
candidate, "how well does this row's text support *this* name?" Every feature
below describes the *relationship* between the row and one candidate, never the
candidate's identity, so the learned weights carry over to an organization whose
buildings were never seen. "A long candidate name appearing verbatim in the
description is strong evidence" is true in Kingston and in Toronto.

This is deliberately a re-ranker over the same candidates
``building_zeroshot.building_candidates`` produces, not a replacement for the
taxonomy. It cannot invent a building the organization does not have.

Feature extraction lives here with no sklearn import, so inference costs nothing
when the ranker is switched off and the module stays testable on its own.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .building_zeroshot import is_placeholder, normalize

logger = logging.getLogger(__name__)

RANKER_SOURCE = "ranker"

# Feature order is the contract between training and inference. Append only --
# inserting in the middle silently misaligns every stored coefficient.
FEATURE_NAMES: Tuple[str, ...] = (
    "contains_exact",
    "token_recall",
    "token_recall_idf",
    "longest_run",
    "candidate_chars",
    "candidate_tokens",
    "acronym_hit",
    "initials_match_drawing",
    "site_matches",
    "sole_candidate_at_site",
    "candidate_depth",
    "zone_count",
    "hit_in_description",
    "hit_in_project",
    "hit_in_drawing_number",
    "is_placeholder",
)

_TOKEN = re.compile(r"[a-z0-9]+")
# Words too common in building names to carry evidence on their own.
_STOP = frozenset(
    {"building", "bldg", "the", "of", "and", "centre", "center", "site", "campus"}
)


def tokens(value) -> List[str]:
    return _TOKEN.findall(normalize(value))


def acronym(name: str) -> str:
    """
    "Toronto General Hospital" -> "tgh".

    Built from the significant words only, so "Eaton Building" gives "e" (which
    the two-character floor then rejects) rather than a misleading "eb".
    """
    parts = [t for t in tokens(name) if t not in _STOP]
    return "".join(p[0] for p in parts) if len(parts) >= 2 else ""


def _longest_run(candidate: Sequence[str], haystack: Sequence[str]) -> int:
    """Longest run of candidate tokens appearing consecutively in the row text."""
    if not candidate or not haystack:
        return 0
    best = 0
    positions = {}
    for index, token in enumerate(haystack):
        positions.setdefault(token, []).append(index)
    for start in range(len(candidate)):
        for begin in positions.get(candidate[start], []):
            length = 0
            while (
                start + length < len(candidate)
                and begin + length < len(haystack)
                and candidate[start + length] == haystack[begin + length]
            ):
                length += 1
            best = max(best, length)
    return best


def _whole_token(needle: str, haystack_padded: str) -> bool:
    return bool(needle) and f" {needle} " in haystack_padded


def pair_features(
    candidate: dict,
    *,
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
    candidates_at_site: int = 0,
    idf: Optional[Dict[str, float]] = None,
) -> List[float]:
    """
    Return the feature vector for one (row, candidate) pair, in FEATURE_NAMES order.

    ``candidate`` is a taxonomy node: ``value``, ``depth``, ``site_name`` and
    optionally ``zone_count``.
    """
    name = str(candidate.get("value") or "")
    name_norm = normalize(name)
    cand_tokens = tokens(name)
    significant = [t for t in cand_tokens if t not in _STOP] or cand_tokens

    # The site is deliberately NOT part of the text haystack.
    #
    # Building names routinely echo their site ("Toronto General Hospital" at
    # the "Toronto General" campus), so including the site would hand that
    # building most of its token recall on EVERY row at that site, whether or
    # not the drawing mentions it. That is a constant, not evidence. Site
    # information reaches the model through ``site_matches`` and
    # ``sole_candidate_at_site``, where it belongs -- as scoping, not naming.
    fields = {
        "description": normalize(description),
        "project": normalize(project),
        "drawing_number": normalize(drawing_number),
    }
    haystack = " ".join(fields.values()).strip()
    haystack_tokens = haystack.split()
    padded = f" {haystack} "

    present = set(haystack_tokens)
    matched = [t for t in significant if t in present]
    recall = len(matched) / len(significant) if significant else 0.0

    if idf:
        total = sum(idf.get(t, 1.0) for t in significant) or 1.0
        recall_idf = sum(idf.get(t, 1.0) for t in matched) / total
    else:
        recall_idf = recall

    acro = acronym(name)
    initials = "".join(p[0] for p in significant) if significant else ""
    drawing_norm = normalize(drawing_number)
    first_chunk = drawing_norm.split(" ")[0] if drawing_norm else ""

    return [
        1.0 if name_norm and name_norm in haystack else 0.0,
        recall,
        recall_idf,
        float(_longest_run(cand_tokens, haystack_tokens)),
        float(len(name_norm)),
        float(len(cand_tokens)),
        1.0 if len(acro) >= 2 and _whole_token(acro, padded) else 0.0,
        1.0 if len(initials) >= 2 and first_chunk.startswith(initials) else 0.0,
        1.0 if site and normalize(site) == normalize(candidate.get("site_name")) else 0.0,
        1.0 if candidates_at_site == 1 else 0.0,
        float(candidate.get("depth") or 0),
        float(candidate.get("zone_count") or 0),
        1.0 if name_norm and name_norm in fields["description"] else 0.0,
        1.0 if name_norm and name_norm in fields["project"] else 0.0,
        1.0 if name_norm and name_norm in fields["drawing_number"] else 0.0,
        1.0 if is_placeholder(name_norm) else 0.0,
    ]


def build_idf(documents: Sequence[Sequence[str]]) -> Dict[str, float]:
    """
    Inverse document frequency over building-name tokens.

    "Hospital" appearing in a row says almost nothing when nine of an
    organization's ten buildings contain it; "Crockford" says a great deal. The
    weights are computed per organization at match time, so they transfer as a
    *method* rather than as vocabulary.
    """
    n = len(documents) or 1
    counts: Dict[str, int] = {}
    for doc in documents:
        for token in set(doc):
            counts[token] = counts.get(token, 0) + 1
    return {t: math.log(n / (1 + c)) + 1.0 for t, c in counts.items()}


def org_candidates(
    locations_by_site: Dict[str, Sequence[dict]], site: str = ""
) -> List[dict]:
    """
    Buildings worth scoring for a row, each annotated with its zone count.

    Scoped to the row's site when that site is a taxonomy key, org-wide
    otherwise -- the same rule ``building_zeroshot`` uses, so the two paths
    consider the same candidates and only the ranking differs.
    """
    site_key = normalize(site)
    known = bool(site_key) and any(
        normalize(name) == site_key for name in (locations_by_site or {})
    )
    zone_counts: Dict[str, int] = {}
    for nodes in (locations_by_site or {}).values():
        for node in nodes or []:
            if (node.get("depth") or 0) >= 1:
                head = str(node.get("recursive_value") or "").partition(">")[0]
                key = normalize(head)
                zone_counts[key] = zone_counts.get(key, 0) + 1

    out: List[dict] = []
    for site_name, nodes in (locations_by_site or {}).items():
        if known and normalize(site_name) != site_key:
            continue
        for node in nodes or []:
            if node.get("depth") != 0:
                continue
            value = str(node.get("value") or "")
            if not value:
                continue
            entry = dict(node)
            entry.setdefault("site_name", site_name)
            entry["zone_count"] = zone_counts.get(normalize(value), 0)
            out.append(entry)
    return out


def score_candidates(
    model,
    locations_by_site: Dict[str, Sequence[dict]],
    *,
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
) -> List[Tuple[str, float]]:
    """Return [(building, probability)] best first; empty when nothing to score."""
    candidates = org_candidates(locations_by_site, site)
    if not candidates or model is None:
        return []
    idf = build_idf([tokens(c.get("value")) for c in candidates])
    rows = [
        pair_features(
            candidate,
            description=description,
            drawing_number=drawing_number,
            site=site,
            project=project,
            candidates_at_site=len(candidates),
            idf=idf,
        )
        for candidate in candidates
    ]
    try:
        # Indexed per row rather than sliced, so this works on a plain list of
        # lists as well as a numpy array and the module needs no numpy import.
        scores = [float(p[1]) for p in model.predict_proba(rows)]
    except Exception as exc:  # pragma: no cover - guarded like every model call
        logger.debug("Ranker scoring failed (%s)", type(exc).__name__)
        return []
    ranked = sorted(
        ((str(c.get("value")), float(s)) for c, s in zip(candidates, scores)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return ranked


def match_building(
    model,
    locations_by_site: Dict[str, Sequence[dict]],
    *,
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
    threshold: float = 0.5,
) -> Optional[Tuple[str, float]]:
    """Best candidate above ``threshold``, or None. Never raises."""
    ranked = score_candidates(
        model,
        locations_by_site,
        description=description,
        drawing_number=drawing_number,
        site=site,
        project=project,
    )
    if not ranked:
        return None
    building, score = ranked[0]
    if score < threshold or is_placeholder(normalize(building)):
        return None
    return building, score
