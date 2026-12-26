"""
Evidence-first building / zone classification.

A building or zone is written only when a name for it appears in the row's
text: OCR text, description, drawing number and project, searched for the
organization's own location vocabulary (the client's bifurcation overlaid on
the API taxonomy, scoped to the row's site). The per-org trained head no
longer gates anything. It ranks when the text names several buildings, and
its guess goes to a suggestion column when the text names none.

Why. On SO-24250115 (toh) the head wrote "The Ottawa Hospital Cancer Center"
on 19 of 22 rows while that name appears in the text of one row, and wrote
"Main" on two rows whose text is empty: it was recalling training labels from
the project string, not reading the drawing. The training corpus carries no
OCR at all, so no retrain on it can fix that; reading the text does.

Nothing in this module may raise into a classification run.
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

from .building_artifact import (
    DEFAULT_BUILDING_THRESHOLD,
    MAX_ZONES,
    ZONE_PATH_SEPARATOR,
    BuildingBundle,
    build_building_feature_text,
    combine_building_and_zones,
    zone_leaf_names,
)
from .building_ranker import RANKER_SOURCE
from .building_ranker import match_building as rank_building
from .building_zeroshot import (
    ALIAS_MIN_CHARS,
    DEFAULT_MIN_CHARS,
    DEFAULT_ZONE_MIN_CHARS,
    BuildingHit,
    ZoneHit,
    building_candidates,
    find_building_hits,
    find_zone_hits,
    is_placeholder,
    normalize,
)
from .score_cache import MISSING, ScoreCache, pending_texts
from .zone_variants import zone_variants

logger = logging.getLogger(__name__)

# ``building_source`` when the trained head chose among several text hits.
# A single hit carries the hit's own source (client_bifurcation or
# taxonomy_match) so a reviewer can always see which vocabulary named it.
BUILDING_SOURCE = "model"
# ``building_zone_source`` for zones named in the row's text.
TEXT_EVIDENCE_SOURCE = "text_evidence"

ORG_NOT_SELECTED_REASON = "org_not_selected"
# The row's text names no building from the vocabulary.
NO_TEXT_EVIDENCE_REASON = "no_text_evidence"
# The text names several buildings and nothing can separate them.
AMBIGUOUS_EVIDENCE_REASON = "ambiguous_evidence"
# No taxonomy and no bifurcation for this organization, so there is nothing
# to look for.
NO_VOCABULARY_REASON = "no_location_vocabulary"

ZONE_SUGGESTION_COUNT = 3

# edde-vision (learning/28): this many zones named in the text are a list -- a key-plan legend ("FACET 1 ... FACET 8"
# on every MBS sheet), a drawing list, the levels of a section -- not the sheet's zone.
ZONE_LIST_MIN = 3

# Marks a Zone that was read off the drawing's key plan rather than matched in
# its text. Different error profile, so a reviewer should be able to tell.
KEY_PLAN_SOURCE = "key_plan"

# Distinguishes "caller said nothing" from "caller said None", which for
# zone_min_margin are different instructions.
_UNSET = object()

# Matching sensitivity, overridable from config.ini. Held at module level and
# set once at startup rather than threaded through every call, because they are
# process-wide settings and the row loop must stay cheap.
_MATCH_PARAMS = {
    "min_chars": DEFAULT_MIN_CHARS,
    "zone_min_chars": DEFAULT_ZONE_MIN_CHARS,
    "alias_min_chars": ALIAS_MIN_CHARS,
    "max_zones": MAX_ZONES,
    # The zone head's one-vs-rest margin below which a written zone is flagged
    # for review. Zones are never dropped for it: the text named them.
    #
    # None means "not configured" -- use whatever the artifact measured for
    # this org. A literal 0.0 is a real override meaning "no floor".
    "zone_min_margin": None,
    # Read the drawing's key plan when a PDF is available. Off by default: it
    # needs PyMuPDF and a reachable file, and neither is guaranteed.
    "key_plan_enabled": False,
    # Floor for names matched inside OCR text. Still stricter than the base
    # floor -- OCR hands the matcher thousands of characters instead of sixty --
    # but 14 was set when names were matched by containment, and it was simply
    # too high: it excluded "Mount Sinai" (11) and "Foundation" (10), both real
    # buildings named in the sheet text. Dropping it to 10 alongside
    # token-bounded matching is +110 right / +3 wrong over five client
    # workbooks, 94.2% -> 94.5%. Dropping it by containment instead would have
    # been +110 right / +15 wrong (93.4%), which is the whole point.
    "ocr_match_min_chars": 10,
}


# Exactly the keyword arguments building_zeroshot.match_building accepts.
# Named rather than splatting _MATCH_PARAMS wholesale, so adding a key here can
# never raise TypeError inside the form that test-matches a client's names.
_MATCHER_KEYS = ("min_chars", "zone_min_chars", "alias_min_chars", "max_zones")


def _matcher_kwargs() -> dict:
    return {key: _MATCH_PARAMS[key] for key in _MATCHER_KEYS if key in _MATCH_PARAMS}


def configure_matching(
    *,
    min_chars=None,
    zone_min_chars=None,
    alias_min_chars=None,
    max_zones=None,
    zone_min_margin=_UNSET,
    ocr_match_min_chars=None,
    key_plan_enabled=None,
) -> dict:
    """Override the matcher's thresholds. Returns what is in force."""
    for key, value in (
        ("min_chars", min_chars),
        ("zone_min_chars", zone_min_chars),
        ("alias_min_chars", alias_min_chars),
        ("max_zones", max_zones),
        ("ocr_match_min_chars", ocr_match_min_chars),
    ):
        if value is not None:
            _MATCH_PARAMS[key] = int(value)
    if zone_min_margin is not _UNSET:
        _MATCH_PARAMS["zone_min_margin"] = (
            None if zone_min_margin is None else float(zone_min_margin)
        )
    if key_plan_enabled is not None:
        _MATCH_PARAMS["key_plan_enabled"] = bool(key_plan_enabled)
    return dict(_MATCH_PARAMS)


def _blank_result(reason: str, *, has_input: bool, model_version: str = "") -> Dict:
    return {
        "building": "",
        "zones": [],
        "building_combined": "",
        "building_source": "",
        "building_conf_top_pct": 0.0,
        "building_conf_margin_pct": 0.0,
        "building_fallback_reason": reason,
        # A blank column on a row that had nothing to read is not a review item.
        "building_needs_review": bool(has_input and reason),
        "building_zone_needs_review": False,
        "building_zone_conf": 0.0,
        "building_zone_corroboration": "",
        "building_zone_source": "",
        "building_zone_suggestions": "",
        "building_model_version": model_version,
        "building_evidence": "",
        "building_evidence_kind": "",
        "building_alternatives": "",
        "building_suggestion": "",
    }


def predict_building_scores(heads, text: str) -> Dict[str, float]:
    """{class: probability} from the building head, or {} when it cannot answer."""
    pipeline = getattr(heads, "building_pipeline", None)
    if pipeline is None:
        return {}
    try:
        proba = pipeline.predict_proba([text])[0]
        classes = list(pipeline.classes_)
    except Exception as exc:
        logger.debug("Building prediction failed (%s)", type(exc).__name__)
        return {}
    return {str(label): float(score) for label, score in zip(classes, proba)}


def _top_guess(scores: Dict[str, float]) -> Tuple[Optional[str], float, float]:
    """
    (label, confidence, margin_pct) of the head's best real class.

    Placeholders ("TBD", "In Progress") are skipped: an artifact trained before
    they were filtered can still rank one first, and it is not a suggestion
    anyone can act on. The margin is still top-vs-second over every class.
    """
    if not scores:
        return None, 0.0, 0.0
    ranked = sorted(scores.items(), key=lambda item: -item[1])
    margin = (
        (ranked[0][1] - ranked[1][1]) * 100.0 if len(ranked) > 1 else ranked[0][1] * 100.0
    )
    for label, confidence in ranked:
        if not is_placeholder(normalize(label)):
            return label, float(confidence), margin
    return None, 0.0, 0.0


def predict_building(heads, text: str) -> Tuple[Optional[str], float, float]:
    """
    Return (label, confidence, margin_pct).

    Returns (None, 0.0, 0.0) when prediction is impossible.
    """
    return _top_guess(predict_building_scores(heads, text))


# Same cache, and for the same reasons, as model_classify -- see the note
# there and in score_cache.
_ZONE_CACHE_SIZE = 1024
_ZONE_CACHE = ScoreCache(_ZONE_CACHE_SIZE)


def _zone_head(heads):
    """(pipeline, labels) for the zone head, or (None, ())."""
    pipeline = getattr(heads, "zone_pipeline", None)
    labels = tuple(getattr(heads, "zone_labels", []) or [])
    if pipeline is None or not labels:
        return None, ()
    return pipeline, labels


def _rank_zones(labels, scores):
    return tuple(
        sorted(zip(labels, map(float, scores)), key=lambda pair: pair[1], reverse=True)
    )


def _zone_scores(heads, text: str) -> List[Tuple[str, float]]:
    """Return every (zone_path, margin) from the zone head, best first."""
    pipeline, labels = _zone_head(heads)
    if pipeline is None:
        return []
    key = (pipeline, labels, text)
    cached = _ZONE_CACHE.get(key)
    if cached is not MISSING:
        return list(cached)
    try:
        scores = pipeline.decision_function([text])[0]
    except Exception as exc:
        logger.debug("Zone prediction failed (%s)", type(exc).__name__)
        return []
    ranked = _rank_zones(labels, scores)
    _ZONE_CACHE.put(key, ranked)
    return list(ranked)


def zone_feature_text(bundle, **fields) -> str:
    """
    The head's input string for one row.

    Exported so a batch warm pass builds byte-identical text to the one
    classify_building_row builds; if the two ever drifted the warm pass would
    silently stop landing and every row would score itself again.
    """
    return build_building_feature_text(
        {
            "description": fields.get("description", ""),
            "drawing_number": fields.get("drawing_number", ""),
            "site": fields.get("site", ""),
            "project": fields.get("project", ""),
            "ocr_text": fields.get("ocr_text", ""),
        },
        getattr(bundle, "features", None) or (),
    )


def warm_zone_scores(bundle, org_db: str, texts: Sequence[str]) -> int:
    """
    Score a batch of zone texts in one call, filling the cache.

    Never raises: a failed batch leaves the cache empty and each row scores
    itself exactly as it did before.
    """
    heads = bundle.for_org(org_db) if bundle is not None else None
    pipeline, labels = _zone_head(heads) if heads is not None else (None, ())
    if pipeline is None:
        return 0

    def key_for(text):
        return (pipeline, labels, text)

    pending = pending_texts(_ZONE_CACHE, key_for, texts)
    if not pending:
        return 0
    try:
        matrix = pipeline.decision_function(pending)
    except Exception as exc:  # noqa: BLE001 - reported, never propagated
        logger.debug(
            "Batch zone scoring failed (%s); rows will score themselves",
            type(exc).__name__,
        )
        return 0
    for text, row in zip(pending, matrix):
        _ZONE_CACHE.put(key_for(text), _rank_zones(labels, row))
    _ZONE_CACHE.warmed += len(pending)
    return len(pending)


def zone_cache_info() -> dict:
    """Hit/miss counters for the zone head, for the run log."""
    return _ZONE_CACHE.info()


def clear_zone_cache() -> None:
    """Drop cached zone scores, e.g. after a model is reloaded in-process."""
    _ZONE_CACHE.clear()


def expand_zone_ancestors(paths: Sequence[str]) -> List[str]:
    """
    Add every missing ancestor of a selected zone path.

    "Floor 07>Central" alone would render as "Eaton;Central" and lose the
    floor, so the intermediate levels are filled back in -- which is also how
    the API stores them (every ancestor is its own label).
    """
    expanded: List[str] = []
    seen = set()
    for path in paths:
        parts = [p for p in str(path or "").split(ZONE_PATH_SEPARATOR) if p.strip()]
        for depth in range(1, len(parts) + 1):
            ancestor = ZONE_PATH_SEPARATOR.join(parts[:depth])
            if ancestor not in seen:
                seen.add(ancestor)
                expanded.append(ancestor)
    return expanded


def resolve_zone_margin(heads, margin: Optional[float] = None) -> float:
    """
    The zone-head margin below which a written zone is flagged for review.

    Precedence: an explicit argument, then config.ini, then the org's own
    measured floor, then 0.0 -- the bare decision boundary.
    """
    if margin is not None:
        return float(margin)
    configured = _MATCH_PARAMS.get("zone_min_margin")
    if configured is not None:
        return float(configured)
    measured = getattr(heads, "zone_threshold", None)
    if measured is not None:
        return float(measured)
    return 0.0


def select_zones(
    heads,
    text: str,
    max_zones: int = MAX_ZONES,
    *,
    min_margin: Optional[float] = None,
    scores: Optional[List[Tuple[str, float]]] = None,
) -> List[str]:
    """
    The zone paths the head alone would predict, best first.

    No longer on the classification path -- zones are written from text
    evidence -- but kept for the training scripts, which measure the head
    with exactly this selection.
    """
    floor = resolve_zone_margin(heads, min_margin)
    if scores is None:
        scores = _zone_scores(heads, text)
    positive = [label for label, score in scores if score > floor]
    return expand_zone_ancestors(positive)[:max_zones]


def _match_text(
    *,
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
    ocr_text: str = "",
) -> Tuple[str, bool]:
    """
    The text the matcher searches, and whether OCR is in it.

    Site is deliberately NOT in it. It scopes which buildings are candidates,
    but a Site cell that happens to equal a building's name is metadata the
    client already filed, not something read off the drawing -- on a
    single-building site it would fill every row whether or not the sheet
    names the building. ``site`` is accepted so callers keep one signature.
    """
    del site  # scoping only; see docstring
    parts = [description or "", drawing_number or "", project or ""]
    ocr = str(ocr_text or "").strip()
    if ocr:
        parts.append(ocr)
    return " ".join(parts), bool(ocr)


def _key_plan_zones(
    heads,
    pdf_path: str,
    *,
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
    ocr_text: str = "",
) -> Optional[Tuple[List[str], str]]:
    """
    Zones read off the drawing's key plan, or None to leave the text alone.

    Returns None far more often than it answers -- no PDF, a scanned one, no
    key plan on the sheet, or a cell whose level the text does not name.
    """
    if not pdf_path or not _MATCH_PARAMS.get("key_plan_enabled"):
        return None
    labels = list(getattr(heads, "zone_labels", []) or [])
    if not labels:
        return None

    try:
        from .keyplan import cell_vocabulary, read_pdf, resolve_zone_paths

        vocabulary = cell_vocabulary(labels)
        result = read_pdf(pdf_path, vocabulary)
        if result is None:
            return None
        text = " ".join(
            [description or "", drawing_number or "", site or "", project or "", ocr_text or ""]
        )
        zones = resolve_zone_paths(result.active, labels, text)
        if not zones:
            logger.debug(
                "Key plan found %s but the text names no level; leaving the zones alone",
                result.active,
            )
            return None
    except Exception as exc:
        # Reading a PDF must never end a classification run.
        logger.warning("Key plan extraction failed; ignoring | %s", exc)
        return None

    logger.info(
        "Key plan | cells=%s zones=%s margin=%.0f file=%s",
        result.active, zones, result.margin, pdf_path,
    )
    return expand_zone_ancestors(zones)[: _MATCH_PARAMS.get("max_zones", MAX_ZONES)], result.as_note()


def _lowest_margin(zones: Sequence[str], scored: Sequence[Tuple[str, float]]) -> float:
    """The weakest head margin among ``zones`` that the head scored at all."""
    lookup = dict(scored)
    present = [lookup[zone] for zone in zones if zone in lookup]
    return round(min(present), 4) if present else 0.0


def resolve_threshold(heads, threshold: Optional[float]) -> float:
    """
    The confidence above which an UNSUPPORTED head guess is worth a review.

    The gate no longer decides what is written -- text evidence does -- but a
    head that was 90% sure of a building the text never names is exactly the
    row a reviewer should look at, and a 30% guess is not. An explicit
    ``threshold`` from config wins; otherwise the per-org value measured at
    training time; otherwise the built-in default.
    """
    if threshold is not None:
        return float(threshold)
    measured = getattr(heads, "threshold", None)
    if measured is None:
        return DEFAULT_BUILDING_THRESHOLD
    return float(measured)


def _format_suggestion(label: Optional[str], confidence: float) -> str:
    return f"{label} ({confidence * 100:.1f}%)" if label else ""


def _alternatives_text(hits: Sequence[BuildingHit], written: str) -> str:
    """
    The buildings the row's text named that were NOT written.

    Why they are surfaced rather than written. Measured on SO-24250112 (1,429
    rows, ns_health) against the client's own ``Buildings`` column, over the
    416 rows carrying both a text hit and a client label:

        write one (today)      394 right,  22 wrong   94.7%
        write all when two     394 right,  63 wrong   86.2%
        write every hit        409 right,  73 wrong   84.9%

    Writing everything buys 15 right answers and costs 51 wrong ones. The text
    names several buildings on 90 rows while the client records several on 25,
    and the two sets meet on only 10 -- the rest are schedules and drawing
    indexes that mention every level because they *cover* every level, which is
    not a claim about the sheet. Nothing in a flattened OCR string separates a
    title-block mention from an index row, so the honest move is to hand the
    reviewer the 90 rows and let them merge the 10.

    Written in the organization's own export format (``;``-separated), so a
    reviewer who agrees can paste ``Building`` + this straight into their
    Buildings cell.
    """
    key = normalize(written)
    others = [hit.building for hit in hits if normalize(hit.building) != key]
    seen, unique = set(), []
    for name in others:
        if normalize(name) not in seen:
            seen.add(normalize(name))
            unique.append(name)
    return ";".join(unique)


def _score_note(heads, scores: Dict[str, float], building: str) -> str:
    """
    Why a written building has no confidence, or "" when it has one.

    Since the text decides what is written, ``building_conf_top_pct`` is the
    trained head's opinion of that answer rather than the basis for it -- and it
    is empty far more often than a reader expects. Three quite different things
    produce the same blank, and a reviewer cannot tell them apart from the blank
    alone:

    * the organization has no trained head at all;
    * it has one, but scoring this row failed;
    * it has one and it scored fine, but this building is not one of its
      classes. This is much the commonest: a head is trained on the client's
      historical labels while the matcher searches their whole taxonomy, so on
      uhn the head knows 46 of 71 buildings, on ns_health 84 of 96.

    The lookup is an exact string match, which is safe: across uhn, ns_health,
    toh, tldsb and lhsc, no taxonomy name differs from a head class by case or
    spacing alone, so a missing key really does mean "never trained on".
    """
    if heads is None:
        return "not scored: no trained model for this organization"
    if not scores:
        return "not scored: the model could not score this row"
    if building not in scores:
        return "not scored: the model has no class for this building"
    return ""


def _describe_hit(hit: BuildingHit) -> str:
    if hit.kind == "alias":
        return f"alias '{hit.phrase}' → {hit.building}"
    return f"name '{hit.phrase}'"


def _restrict_to(locations_by_site, buildings: Sequence[str]) -> Dict[str, List[dict]]:
    """The vocabulary cut down to ``buildings`` and their zones, for the ranker."""
    keep = {normalize(name) for name in buildings}
    out: Dict[str, List[dict]] = {}
    for site, nodes in (locations_by_site or {}).items():
        kept = [
            node
            for node in nodes or []
            if normalize(
                str(node.get("recursive_value") or node.get("value") or "").split(
                    ZONE_PATH_SEPARATOR
                )[0]
            )
            in keep
        ]
        if kept:
            out[site] = kept
    return out


def drop_listed_zones(zone_hits: Sequence[ZoneHit], title: str) -> List[ZoneHit]:
    """edde-vision (learning/28): zones the text names as a list name none of them, unless the sheet title names it.

    ``ZONE_LIST_MIN`` or more zones found in the text are a list: a key-plan legend (MBS specification sheets got
    "Facets;Facet 1;...;Facet 5"), a drawing list or project directory (every level), the levels of a section. On the
    labelled sheets 1 of 59 zones of such sibling groups was in Echo's label; zones in the sheet title 4 of 5. Counting
    siblings only was not enough: the engine keeps 6 zones, so the next zones of the same list came in, and a kept
    child brought its floor back as an ancestor. A zone the title names ("SECOND FLOOR PLAN", "FOUNDATION PLAN") is
    kept; one or two zones named are left as EDDE writes them.
    """
    if len({hit.path for hit in zone_hits}) < ZONE_LIST_MIN:
        return list(zone_hits)
    named = f" {normalize(title)} "

    def in_title(hit: ZoneHit) -> bool:
        leaf = hit.path.split(ZONE_PATH_SEPARATOR)[-1]
        return any(phrase and f" {phrase} " in named for phrase in [hit.phrase, *zone_variants(normalize(leaf))])

    return [hit for hit in zone_hits if in_title(hit)]


def _zone_hits_anywhere(locations_by_site, *, text: str, site: str) -> List[ZoneHit]:
    """Zone hits under every building at the site, for the suggestions column."""
    found: Dict[str, ZoneHit] = {}
    for _key, building in building_candidates(locations_by_site, site, 1):
        for hit in find_zone_hits(
            locations_by_site,
            building,
            text=text,
            site=site,
            zone_min_chars=_MATCH_PARAMS["zone_min_chars"],
            alias_min_chars=_MATCH_PARAMS["alias_min_chars"],
        ):
            if hit.path not in found:
                found[hit.path] = hit
    ranked = sorted(found.values(), key=lambda hit: (-len(hit.phrase), hit.path))
    return ranked[: _MATCH_PARAMS.get("max_zones", MAX_ZONES)]


def _zone_suggestion_text(hits: Sequence[ZoneHit]) -> str:
    return "; ".join(
        f"{hit.path.split(ZONE_PATH_SEPARATOR)[-1]} ({hit.phrase})" for hit in hits
    )


# "57, 65, AND 75 CARL HALL ROAD": house numbers listed before one street name
_ADDRESS_LIST = re.compile(
    r"(?<![\w.-])(\d{1,5}[A-Za-z]?(?:(?:\s*(?:,|&|\band\b)\s*)+\d{1,5}[A-Za-z]?)+)"
    r"\s+([A-Za-z][A-Za-z.'\- ]{1,60}?)\s*(?=,|\n|$)",
    re.I | re.M,
)


def expand_address_lists(text: str) -> str:
    """``text`` plus one line per address of each numbered list ("57, 65, AND 75 CARL HALL ROAD" adds
    "57 CARL HALL ROAD", "65 CARL HALL ROAD", "75 CARL HALL ROAD"), so each listed building is named."""
    extra = []
    for match in _ADDRESS_LIST.finditer(text or ""):
        street = match.group(2).strip()
        for number in re.findall(r"\d{1,5}[A-Za-z]?", match.group(1)):
            extra.append(f"{number} {street}")
    return "\n".join([text] + extra) if extra else text


def named_in_title_block(
    locations_by_site: Optional[Dict],
    building: str,
    title_block_text: str,
    site: str,
) -> bool:
    """
    edde-vision (learning/27): True when the sheet's site is one of the org's
    sites and its project / site / address boxes (``title_block_text``) name
    ``building``, by the same matcher as the row's text.

    The per-org head prefers the building it saw most. A single printed name
    it disagreed with was always blanked; on 427 sheets read that blanked the
    building the title block names (UHN-000137 PMCRT, 65 / 75 Carl Hall Road,
    Torre del Lago) while every other veto was right: names printed only on
    the drawing (a neighbour, UHN-000014 "Mount Sinai") or floor words filed as
    buildings ("Sub-Basement", "level 4"). A known site keeps the org-wide
    search out (OLF-0117: the school is no org site, and "Playground" belongs
    to "Multi-Site Projects"). The boxes must name that one building: AE-17283
    prints "57, 65, AND 75 CARL HALL ROAD" (``expand_address_lists``), which
    settles none of them.
    """
    if not str(title_block_text or "").strip() or not building:
        return False
    site_key = normalize(site)
    if not site_key or not any(
        normalize(name) == site_key for name in (locations_by_site or {})
    ):
        return False
    try:
        hits = find_building_hits(
            locations_by_site,
            text=expand_address_lists(title_block_text),
            site=site,
            min_chars=_MATCH_PARAMS["min_chars"],
            alias_min_chars=_MATCH_PARAMS["alias_min_chars"],
        )
    except Exception as exc:  # pragma: no cover - pure string work
        logger.debug("Title block search failed (%s)", type(exc).__name__)
        return False
    named = {normalize(hit.building) for hit in hits}
    return named == {normalize(building)}


def classify_building_row(
    *,
    org_db: str = "",
    description: str = "",
    drawing_number: str = "",
    site: str = "",
    project: str = "",
    ocr_text: str = "",
    bundle: Optional[BuildingBundle] = None,
    threshold: Optional[float] = None,
    locations_by_site: Optional[Dict] = None,
    ranker=None,
    ranker_threshold: float = 0.5,
    pdf_path: str = "",
    title_block_text: str = "",
) -> Dict:
    """
    Classify one row's building and zones from what its text names.

    ``locations_by_site`` is the organization's location vocabulary: the API
    taxonomy, the client's bifurcation, or the two merged. A building is
    written only when one of those names (or a client alias) appears in the
    row's text; a zone only when a variant of its name ("3rd floor", "level
    3") appears too. ``bundle`` supplies the per-org head, which ranks among
    several hits and fills ``building_suggestion`` when there are none.
    ``threshold`` is the confidence above which such an unsupported guess is
    flagged for review (None = the org's measured value).

    ``pdf_path`` points at the row's drawing. When it is a vector PDF carrying
    a key plan, the shaded cells replace the text-matched zones -- that is
    exact evidence. See ``keyplan``.

    ``title_block_text`` (edde-vision): the sheet's project / site / address
    boxes. A single hit they name is written even when the head prefers
    another building (``named_in_title_block``).
    """
    has_input = bool(
        str(description or "").strip()
        or str(site or "").strip()
        or str(drawing_number or "").strip()
    )
    model_version = getattr(bundle, "model_version", "")
    if not str(org_db or "").strip():
        return _blank_result(
            ORG_NOT_SELECTED_REASON, has_input=has_input, model_version=model_version
        )

    # The head runs first so its guess is available to every branch, but it
    # never gates: text evidence decides what is written.
    heads = bundle.for_org(org_db) if bundle is not None else None
    feature_text = ""
    scores: Dict[str, float] = {}
    if heads is not None:
        feature_text = zone_feature_text(
            bundle,
            description=description,
            drawing_number=drawing_number,
            site=site,
            project=project,
            ocr_text=ocr_text,
        )
        scores = predict_building_scores(heads, feature_text)
    guess, guess_confidence, guess_margin = _top_guess(scores)
    suggestion = _format_suggestion(guess, guess_confidence)
    confident_guess = bool(guess) and guess_confidence >= resolve_threshold(heads, threshold)

    def _blank(
        reason: str, *, review: bool, evidence: str = "", suggestion_text: str = suggestion
    ) -> Dict:
        result = _blank_result(reason, has_input=has_input, model_version=model_version)
        result["building_needs_review"] = bool(has_input and review)
        result["building_suggestion"] = suggestion_text
        result["building_evidence"] = evidence
        result["building_conf_top_pct"] = guess_confidence * 100.0
        result["building_conf_margin_pct"] = guess_margin
        return result

    text, has_ocr = _match_text(
        description=description,
        drawing_number=drawing_number,
        site=site,
        project=project,
        ocr_text=ocr_text,
    )
    if not locations_by_site:
        return _blank(NO_VOCABULARY_REASON, review=confident_guess)

    min_chars = _MATCH_PARAMS["min_chars"]
    if has_ocr:
        # A long haystack needs a longer needle. Never lower the floor.
        min_chars = max(min_chars, _MATCH_PARAMS.get("ocr_match_min_chars", DEFAULT_MIN_CHARS))
    try:
        hits = find_building_hits(
            locations_by_site,
            text=text,
            site=site,
            min_chars=min_chars,
            alias_min_chars=_MATCH_PARAMS["alias_min_chars"],
        )
    except Exception as exc:  # pragma: no cover - pure string work
        logger.debug("Building evidence search failed (%s)", type(exc).__name__)
        hits = []

    if not hits:
        result = _blank(NO_TEXT_EVIDENCE_REASON, review=confident_guess)
        try:
            result["building_zone_suggestions"] = _zone_suggestion_text(
                _zone_hits_anywhere(locations_by_site, text=text, site=site)
            )
        except Exception as exc:  # pragma: no cover
            logger.debug("Zone suggestion search failed (%s)", type(exc).__name__)
        return result

    chosen: Optional[BuildingHit] = None
    source = ""
    evidence = ""
    needs_review = False
    if len(hits) == 1:
        chosen = hits[0]
        source = chosen.source
        evidence = _describe_hit(chosen)
        if guess and normalize(guess) != normalize(chosen.building):
            evidence += f"; model preferred {guess} ({guess_confidence * 100:.1f}%)"
            if named_in_title_block(
                locations_by_site, chosen.building, title_block_text, site
            ):
                evidence += "; kept: named in the title block (project / site / address)"
            else:
                needs_review = True
    else:
        listing = "; ".join(f"{hit.building} ({_describe_hit(hit)})" for hit in hits)
        by_name = {normalize(hit.building): hit for hit in hits}
        scored = {key: scores.get(hit.building, 0.0) for key, hit in by_name.items()}
        if scores and max(scored.values()) > 0.0:
            chosen = by_name[max(scored, key=scored.get)]
            source = BUILDING_SOURCE
            evidence = f"model chose among: {listing}"
        else:
            if ranker is not None:
                try:
                    ranked = rank_building(
                        ranker,
                        _restrict_to(locations_by_site, [hit.building for hit in hits]),
                        description=description,
                        drawing_number=drawing_number,
                        site=site,
                        project=project,
                        threshold=0.0,
                    )
                except Exception as exc:  # pragma: no cover - guarded like every model call
                    logger.debug("Ranker failed (%s)", type(exc).__name__)
                    ranked = None
                if ranked is not None:
                    chosen = by_name.get(normalize(ranked[0]))
                    source = RANKER_SOURCE
                    evidence = f"ranker chose among: {listing}"
            if chosen is None:
                if hits[0].length > hits[1].length:
                    chosen = hits[0]
                    source = chosen.source
                    evidence = f"longest of: {listing}"
                else:
                    result = _blank(
                        AMBIGUOUS_EVIDENCE_REASON,
                        review=True,
                        evidence=listing,
                        suggestion_text="; ".join(hit.building for hit in hits),
                    )
                    result["building_alternatives"] = _alternatives_text(hits, "")
                    return result

    building = chosen.building
    confidence_pct = scores.get(building, 0.0) * 100.0 if scores else 0.0
    note = _score_note(heads, scores, building)
    if note:
        evidence = f"{evidence}; {note}" if evidence else note

    # The key plan is exact evidence, so it is consulted BEFORE the text
    # match and overrides it outright. It abstains far more often than it
    # answers, and an abstention costs nothing.
    key_plan = _key_plan_zones(
        heads,
        pdf_path,
        description=description,
        drawing_number=drawing_number,
        site=site,
        project=project,
        ocr_text=ocr_text,
    )
    if key_plan is not None:
        zones, note = key_plan
        return {
            "building": building,
            "zones": zones,
            "building_combined": combine_building_and_zones(building, zones),
            "building_source": source,
            "building_conf_top_pct": confidence_pct,
            "building_conf_margin_pct": guess_margin,
            "building_fallback_reason": "",
            "building_needs_review": needs_review,
            "building_zone_needs_review": False,
            "building_zone_conf": "",
            "building_zone_corroboration": note,
            "building_zone_suggestions": "",
            "building_zone_source": KEY_PLAN_SOURCE,
            "building_model_version": model_version,
            "building_evidence": evidence,
            "building_evidence_kind": chosen.kind,
            "building_alternatives": _alternatives_text(hits, building),
            "building_suggestion": "",
        }

    try:
        zone_hits = find_zone_hits(
            locations_by_site,
            building,
            text=text,
            site=site,
            zone_min_chars=_MATCH_PARAMS["zone_min_chars"],
            alias_min_chars=_MATCH_PARAMS["alias_min_chars"],
        )
    except Exception as exc:  # pragma: no cover
        logger.debug("Zone evidence search failed (%s)", type(exc).__name__)
        zone_hits = []
    zone_hits = drop_listed_zones(zone_hits, description)  # edde-vision, learning/28
    zone_scores = _zone_scores(heads, feature_text) if heads is not None else []
    lookup = dict(zone_scores)
    hit_paths = [hit.path for hit in zone_hits]
    if lookup:
        # The head orders what the text named; it does not add or remove.
        hit_paths.sort(key=lambda path: -lookup.get(path, float("-inf")))
    zones = expand_zone_ancestors(hit_paths)[: _MATCH_PARAMS.get("max_zones", MAX_ZONES)]
    written_hits = [hit for hit in zone_hits if hit.path in zones]
    floor = resolve_zone_margin(heads, None) if heads is not None else 0.0
    scored_margins = [lookup[hit.path] for hit in written_hits if hit.path in lookup]
    zone_conf = round(min(scored_margins), 4) if scored_margins else ""
    zone_review = bool(scored_margins) and min(scored_margins) < floor
    corroboration = "; ".join(f"{hit.phrase} → {hit.path}" for hit in written_hits)
    suggestions = zone_scores[:ZONE_SUGGESTION_COUNT]

    return {
        "building": building,
        "zones": zones,
        "building_combined": combine_building_and_zones(building, zones),
        "building_source": source,
        "building_conf_top_pct": confidence_pct,
        "building_conf_margin_pct": guess_margin,
        "building_fallback_reason": "",
        "building_needs_review": needs_review,
        "building_zone_needs_review": zone_review,
        "building_zone_conf": zone_conf,
        "building_zone_corroboration": corroboration,
        "building_zone_source": TEXT_EVIDENCE_SOURCE if zones else "",
        "building_zone_suggestions": "; ".join(
            f"{label} ({score:.2f})" for label, score in suggestions
        ),
        "building_model_version": model_version,
        "building_evidence": evidence,
        "building_evidence_kind": chosen.kind,
        "building_alternatives": _alternatives_text(hits, building),
        "building_suggestion": "",
    }


def zone_export_value(zones: Sequence[str]) -> str:
    """Render the Zone column on its own: "Floor 07; Central"."""
    return "; ".join(zone_leaf_names(zones))
