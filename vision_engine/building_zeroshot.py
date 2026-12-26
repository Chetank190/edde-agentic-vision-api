"""
Zero-shot building matching from the organization's own location taxonomy.

This is the cold-start path. A per-org building head only exists for
organizations that had enough labelled rows to train one; for every other
organization the trained model can say nothing at all, and a *generic* model is
not an option -- measured leave-one-org-out it scores 0.9%, because building
vocabularies barely overlap between organizations (only 17.4% of a held-out
org's rows carry a name any other org has ever used, and most of that is
placeholders like "Site" or "TBD").

What every organization does have, trained or not, is its list of real building
names, served by the API's ``/taxonomy`` endpoint. So instead of predicting, we
look: if one of the org's own building names appears verbatim in the row's text,
that is strong evidence, and no training data is needed to use it.

Measured over all ten labelled orgs: **21.9% of rows matched, 82.8% of those
correct**. That is fewer rows than a trained head fills (86.3%) but at higher
precision than the 70% the trained path gates to -- a defensible day-one answer
where the alternative is an empty column.

The decision rules, and why each exists:

1. **Scope to the row's site first.** The taxonomy is keyed by site, and a
   drawing's site is usually known. Restricting candidates to that site's
   buildings is the single biggest lever here: it lifts precision from 62.7% to
   82.8% at the same match length, because it removes every same-named building
   from the org's other campuses. When the row has no site, or the site is not
   in the taxonomy, it falls back to searching the whole org.

2. **Match on token boundaries, and ignore names shorter than ``min_chars``.**
   Every name is tested as a whole word, so "Roof" cannot fire inside "ROOFING".
   The floor then only has to keep out names that are ordinary words in drawing
   text ("Main", "Link", "Ground"); 8 characters is where that sits. See
   ``DEFAULT_MIN_CHARS``.

3. **Drop placeholders.** "Site", "TBD", "Not Required" and friends are real
   values in the taxonomy but say nothing about location, and they are exactly
   the names that recur across organizations.

4. **Longest match wins.** "Toronto General Hospital" beats "Hospital". The
   longer name is the more specific claim and is almost never an accident.

5. **Refuse ties.** If two *different* buildings match at the same longest
   length, the evidence does not distinguish them, so nothing is returned. This
   changes little in practice (ties are rare) but it costs nothing and it stops
   the one failure mode that would otherwise be a coin flip.

Zones use the same rules under the matched building only, with a shorter minimum
because the candidate set is already narrowed to one building and names like
"Floor 1" are legitimately short.

**Aliases.** A node may carry an ``aliases`` list, which only client-authored
nodes do (see ``building_bifurcation``). Aliases exist because the taxonomy has
none and a drawing reading ``EN-4-L-26`` never reaches ``Eaton Building``. They
are also short by nature, which is exactly what ``min_chars`` keeps out -- so
they are matched on **token boundaries** rather than by containment, which is
what makes a two-character alias safe: ``EN`` matches ``EN-4-L-26`` and not
``GENERAL ARRANGEMENT``. An alias always resolves to its node's canonical name,
so a match writes the real building name and never the abbreviation.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .building_artifact import ZONE_PATH_SEPARATOR
from .value_normalize import is_missing
from .zone_variants import is_level_building_name, zone_variants

logger = logging.getLogger(__name__)

ZEROSHOT_SOURCE = "taxonomy_match"
# Mirrors building_bifurcation.CLIENT_SOURCE. Duplicated rather than imported
# because that module imports this one; the test suite pins them equal.
CLIENT_SOURCE = "client_bifurcation"

# Shortest building name allowed to match.
#
# Was 10, when names were matched by CONTAINMENT and the floor was the only
# thing standing between "Roof" and every sheet with ROOFING on it. Names are
# now matched on token boundaries like aliases, which removes that failure mode
# outright, so the floor only has to keep out names that are common *words* in
# drawing text -- "Main", "Link", "Ground", "Roof".
#
# 8 admits the distinctive short names an organization really does use as
# buildings ("Basement", "Penthouse": ns_health alone files those as buildings
# at 18 sites, where before they could never be matched at all). Measured over
# five client workbooks it costs nothing: 900 right / 52 wrong at either 8 or
# 10. Going below 8 does cost -- at 4 the same corpus drops to 925/81 (91.9%),
# because that is where "Roof" and "Main" get in. A name that short needs a
# human behind it, which is what a bifurcation alias is.
DEFAULT_MIN_CHARS = 8
# Aliases bypass that floor because they are matched on token boundaries, not
# by containment. Two characters is still the floor: a one-character alias is a
# token in half of all drawing numbers.
ALIAS_MIN_CHARS = 2
# Zones are searched only under an already-matched building, so the candidate
# set is small and a shorter name is safe. Zone phrases are matched on token
# boundaries (see find_zone_hits), which is what makes a four-letter word like
# "roof" safe: it can only match the whole word, never a fragment.
DEFAULT_ZONE_MIN_CHARS = 4
MAX_ZONE_MATCHES = 6

# Real taxonomy values that carry no location meaning. These are also the names
# that recur across organizations, which is precisely why they must not match.
PLACEHOLDER_VALUES = frozenset(
    {
        "site",
        "tbd",
        "n/a",
        "na",
        "none",
        "none assigned",
        "not required",
        "not assigned",
        "to be determined",
        "unknown",
        "other",
        "various",
    }
)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Spellings folded before comparison, whole words only. "Cancer Centre" on a
# sheet must meet "Cancer Center" in the taxonomy; the two are the same place.
_SPELLING_FOLDS = ((re.compile(r"\bcentre\b"), "center"),)


def normalize(value) -> str:
    """
    Lowercase and collapse punctuation, so "26 - Phase 1" meets "26 phase 1".

    A missing spreadsheet cell normalizes to nothing rather than to the word
    "nan": ``float('nan')`` is truthy and stringifies to three real letters,
    which then go to the building matcher as if they were a name. See
    ``value_normalize.fold`` for the same guard and the reasoning behind
    putting it at the primitive.

    British and American spellings are folded to one form (see
    ``_SPELLING_FOLDS``) so the same building written both ways still meets.
    """
    if is_missing(value):
        return ""
    text = _NON_ALNUM.sub(" ", str(value).lower()).strip()
    for pattern, replacement in _SPELLING_FOLDS:
        text = pattern.sub(replacement, text)
    return text


# Compared against already-normalized text, so the blocklist has to be
# normalized too: "n/a" becomes "n a" once the slash is collapsed, and an
# un-normalized entry can never match anything.
_NORMALIZED_PLACEHOLDERS = frozenset(normalize(v) for v in PLACEHOLDER_VALUES)

# Extra values registered at runtime from config, on top of the built-in set.
#
# The built-in list cannot be complete, because these are ORG-SPECIFIC workflow
# statuses filed in the building field. Real examples from the corpus that the
# built-in list misses entirely: toh files 2,347 rows as "In Progress" or
# "Archived", and mgh files 1,805 as "Shop Drawings/Manuals". Every one was
# being trained as though it were a building name.
_EXTRA_PLACEHOLDERS: set = set()


def register_placeholders(values) -> int:
    """
    Add organization-specific non-values to the blocklist. Returns the count.

    Called once at startup from whatever read config.ini, so this module needs
    no config import and the matcher and the trainer share one definition.
    """
    added = {normalize(v) for v in (values or []) if normalize(v)}
    _EXTRA_PLACEHOLDERS.update(added)
    return len(added)


def placeholder_values() -> frozenset:
    """Everything currently treated as a non-value, built-in plus registered."""
    return frozenset(_NORMALIZED_PLACEHOLDERS | _EXTRA_PLACEHOLDERS)


def is_placeholder(normalized: str) -> bool:
    """True for a real taxonomy value that carries no location meaning."""
    return normalized in _NORMALIZED_PLACEHOLDERS or normalized in _EXTRA_PLACEHOLDERS


# Retained for callers predating the rename.
_is_placeholder = is_placeholder


def building_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    site: str = "",
    min_chars: int = DEFAULT_MIN_CHARS,
) -> List[Tuple[str, str]]:
    """
    Return [(normalized_name, original_name)] for the buildings worth searching.

    Site-scoped when the row's site is present in the taxonomy, org-wide
    otherwise. Sorted longest-first so the caller can stop at the first hit.
    """
    site_key = normalize(site)
    scoped: Dict[str, str] = {}
    org_wide: Dict[str, str] = {}
    for site_name, nodes in (locations_by_site or {}).items():
        in_site = bool(site_key) and normalize(site_name) == site_key
        for node in nodes or []:
            if node.get("depth") != 0:
                continue
            value = str(node.get("value") or "")
            key = normalize(value)
            if len(key) < min_chars or is_placeholder(key):
                continue
            org_wide[key] = value
            if in_site:
                scoped[key] = value
    chosen = scoped or org_wide
    return sorted(chosen.items(), key=lambda item: -len(item[0]))


def building_alias_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    site: str = "",
    min_chars: int = ALIAS_MIN_CHARS,
) -> List[Tuple[str, str]]:
    """
    Return [(normalized_alias, canonical building name)] worth searching.

    Only client-authored nodes carry aliases, so on a pure API taxonomy this is
    empty and nothing about the existing behaviour changes. The alias maps to
    the node's own ``value``, which is what a match writes -- the abbreviation
    never reaches the export.
    """
    site_key = normalize(site)
    scoped: Dict[str, str] = {}
    org_wide: Dict[str, str] = {}
    for site_name, nodes in (locations_by_site or {}).items():
        in_site = bool(site_key) and normalize(site_name) == site_key
        for node in nodes or []:
            if node.get("depth") != 0:
                continue
            value = str(node.get("value") or "")
            if not value:
                continue
            for alias in node.get("aliases") or []:
                key = normalize(alias)
                if len(key) < min_chars or is_placeholder(key):
                    continue
                org_wide[key] = value
                if in_site:
                    scoped[key] = value
    chosen = scoped or org_wide
    return sorted(chosen.items(), key=lambda item: -len(item[0]))


def level_building_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    site: str = "",
    min_chars: int = DEFAULT_ZONE_MIN_CHARS,
) -> List[Tuple[str, str]]:
    """
    [(normalized_phrase, building)] for buildings whose name IS a level.

    "Level 2" is seven characters, under every containment floor, and a sheet
    says "SECOND FLOOR" anyway. Such names get the zone treatment: every
    spelling from ``zone_variants``, matched on token boundaries. Other names
    are untouched -- "Eaton Building" has no spellings to expand.
    """
    site_key = normalize(site)
    # Fall back to the whole org only when the site is UNKNOWN, never merely
    # because the known site has no level-like names: a campus whose buildings
    # are real buildings must not inherit another campus's "Floor 03".
    known_site = bool(site_key) and any(
        normalize(name) == site_key for name in (locations_by_site or {})
    )
    out: Dict[str, str] = {}
    for site_name, nodes in (locations_by_site or {}).items():
        if known_site and normalize(site_name) != site_key:
            continue
        for node in nodes or []:
            if node.get("depth") != 0:
                continue
            value = str(node.get("value") or "")
            key = normalize(value)
            # edde-vision: a numbered building ("07 - Emergency") is not a level (PORTED.md, learning/35)
            if not key or is_placeholder(key) or not is_level_building_name(key):
                continue
            for phrase in zone_variants(key):
                if len(phrase) < min_chars:
                    continue
                out[phrase] = value
    return sorted(out.items(), key=lambda item: -len(item[0]))


def client_building_names(
    locations_by_site: Dict[str, Sequence[dict]],
) -> frozenset:
    """Normalized names of every client-authored building in the taxonomy."""
    return frozenset(
        normalize(node.get("value"))
        for nodes in (locations_by_site or {}).values()
        for node in nodes or []
        if node.get("depth") == 0 and node.get("source") == CLIENT_SOURCE
    )


def zone_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    building: str,
    site: str = "",
    min_chars: int = DEFAULT_ZONE_MIN_CHARS,
) -> List[Tuple[str, str]]:
    """
    Return [(normalized_leaf, relative_path)] for zones under ``building``.

    ``relative_path`` is the taxonomy's ``recursive_value`` with the building
    prefix removed, which is exactly the shape the trained zone head emits and
    the shape ``combine_building_and_zones`` expects.

    Scoping falls back to the whole org when the row's site is **not a taxonomy
    key**, matching what ``building_candidates`` does for the same row. Without
    that, a building matched org-wide -- which is exactly what happens on an
    unknown site -- could never carry a zone, because the strict filter here
    would reject every node.

    The fallback is keyed on the site being unknown, not on the candidate set
    coming back empty. That is deliberately stricter than the proxy
    ``building_candidates`` uses: "Crockford Wing" exists at two campuses, and a
    known site whose copy has no floors must not inherit the other campus's.
    """
    return _zone_candidates(
        locations_by_site, building, site, min_chars, aliases=False
    )


def zone_alias_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    building: str,
    site: str = "",
    min_chars: int = ALIAS_MIN_CHARS,
) -> List[Tuple[str, str]]:
    """Return [(normalized_alias, relative_path)] for zones under ``building``."""
    return _zone_candidates(
        locations_by_site, building, site, min_chars, aliases=True
    )


def _zone_candidates(
    locations_by_site: Dict[str, Sequence[dict]],
    building: str,
    site: str,
    min_chars: int,
    *,
    aliases: bool,
) -> List[Tuple[str, str]]:
    site_key = normalize(site)
    building_key = normalize(building)
    known_site = bool(site_key) and any(
        normalize(name) == site_key for name in (locations_by_site or {})
    )
    out: Dict[str, str] = {}
    for site_name, nodes in (locations_by_site or {}).items():
        if known_site and normalize(site_name) != site_key:
            continue
        for node in nodes or []:
            if (node.get("depth") or 0) < 1:
                continue
            recursive = str(node.get("recursive_value") or "")
            head, sep, tail = recursive.partition(ZONE_PATH_SEPARATOR)
            if not sep or normalize(head) != building_key:
                continue
            terms = (
                list(node.get("aliases") or [])
                if aliases
                else [str(node.get("value") or "")]
            )
            for term in terms:
                key = normalize(term)
                if len(key) < min_chars or is_placeholder(key):
                    continue
                out[key] = tail
    return sorted(out.items(), key=lambda item: -len(item[0]))


def _hits(candidates, haystack: str, *, token_bounded: bool) -> List[Tuple[int, str]]:
    """
    Every candidate present in ``haystack``, as (match length, value).

    ``token_bounded`` is what makes short aliases safe. ``normalize`` already
    collapses everything to space-separated tokens, so padding both sides and
    testing for " key " is a whole-token test at no cost -- "EN" then matches
    "EN 4 L 26" and not "general arrangement".
    """
    if token_bounded:
        padded = f" {haystack} "
        return [
            (len(key), value)
            for key, value in candidates
            if key and f" {key} " in padded
        ]
    return [(len(key), value) for key, value in candidates if key and key in haystack]


def _best(hits: Sequence[Tuple[int, str]]) -> Optional[str]:
    """Longest hit; None on no match or a tie between different values."""
    if not hits:
        return None
    best_len = max(length for length, _value in hits)
    winners = {value for length, value in hits if length == best_len}
    if len(winners) > 1:
        # Ambiguous evidence is not evidence.
        logger.debug("Zero-shot match refused, tie between %r", sorted(winners))
        return None
    return next(iter(winners))


def _longest_match(candidates, haystack: str) -> Optional[str]:
    """Longest candidate contained in ``haystack``; None on no match or a tie."""
    return _best(_hits(candidates, haystack, token_bounded=False))


@dataclass(frozen=True)
class BuildingHit:
    """One building named in a row's text."""

    building: str
    phrase: str  # normalized phrase that matched
    kind: str  # "name" | "alias"
    length: int
    source: str  # CLIENT_SOURCE | ZEROSHOT_SOURCE


@dataclass(frozen=True)
class ZoneHit:
    """One zone named in a row's text, under an already-chosen building."""

    path: str  # building-relative, e.g. "Floor 03>Old Wing"
    phrase: str
    kind: str  # "name" | "variant" | "alias"


def find_building_hits(
    locations_by_site: Dict[str, Sequence[dict]],
    *,
    text: str,
    site: str = "",
    min_chars: int = DEFAULT_MIN_CHARS,
    alias_min_chars: int = ALIAS_MIN_CHARS,
) -> List[BuildingHit]:
    """
    Every building named in ``text``, one hit per building, longest first.

    Ties are NOT refused here; the caller decides what a tie means. Names are
    matched by containment under the ``min_chars`` floor, aliases on token
    boundaries, exactly as ``match_building`` always has.
    """
    haystack = normalize(text)
    if not haystack:
        return []
    padded = f" {haystack} "
    client = client_building_names(locations_by_site)
    found: Dict[str, BuildingHit] = {}

    def consider(phrase: str, building: str, kind: str) -> None:
        source = CLIENT_SOURCE if normalize(building) in client else ZEROSHOT_SOURCE
        hit = BuildingHit(building, phrase, kind, len(phrase), source)
        current = found.get(building)
        if current is None or hit.length > current.length:
            found[building] = hit

    for key, building in building_candidates(locations_by_site, site, min_chars):
        # Token-bounded, like aliases. Containment was what forced a 10-character
        # floor: it matched "Roof" inside "ROOFING" and "Main" inside
        # "REMAINDER". Measured at the same floor the two are identical (790
        # right / 49 wrong over five client workbooks), so this loses nothing
        # and is what makes the lower floors above safe.
        if f" {key} " in padded:
            consider(key, building, "name")
    for key, building in building_alias_candidates(
        locations_by_site, site, alias_min_chars
    ):
        if f" {key} " in padded:
            consider(key, building, "alias")
    for key, building in level_building_candidates(locations_by_site, site):
        if f" {key} " in padded:
            consider(key, building, "variant")
    return sorted(found.values(), key=lambda hit: (-hit.length, hit.building))


def find_zone_hits(
    locations_by_site: Dict[str, Sequence[dict]],
    building: str,
    *,
    text: str,
    site: str = "",
    zone_min_chars: int = DEFAULT_ZONE_MIN_CHARS,
    alias_min_chars: int = ALIAS_MIN_CHARS,
) -> List[ZoneHit]:
    """
    Every zone under ``building`` named in ``text``, one per path.

    Each zone leaf is expanded through ``zone_variants`` so "Floor 03" is found
    when the sheet says "3RD FLOOR" or "LEVEL 3". Every phrase is matched on
    token boundaries; ``zone_min_chars`` applies to the phrase, which is what
    keeps a bare "03" from ever matching.
    """
    haystack = normalize(text)
    if not haystack or not building:
        return []
    padded = f" {haystack} "
    found: Dict[str, ZoneHit] = {}

    def consider(path: str, phrase: str, kind: str) -> None:
        current = found.get(path)
        if current is None or len(phrase) > len(current.phrase):
            found[path] = ZoneHit(path, phrase, kind)

    for key, path in zone_candidates(locations_by_site, building, site, 1):
        leaf = path.split(ZONE_PATH_SEPARATOR)[-1]
        for phrase in zone_variants(normalize(leaf)):
            if len(phrase) < zone_min_chars:
                continue
            if f" {phrase} " in padded:
                consider(path, phrase, "name" if phrase == key else "variant")
                break
    for key, path in zone_alias_candidates(
        locations_by_site, building, site, alias_min_chars
    ):
        if f" {key} " in padded:
            consider(path, key, "alias")
    return sorted(found.values(), key=lambda hit: (-len(hit.phrase), hit.path))


def match_zones(
    locations_by_site: Dict[str, Sequence[dict]],
    building: str,
    *,
    text: str,
    site: str = "",
    zone_min_chars: int = DEFAULT_ZONE_MIN_CHARS,
    alias_min_chars: int = ALIAS_MIN_CHARS,
    max_zones: int = MAX_ZONE_MATCHES,
) -> List[str]:
    """
    Zone paths named in ``text`` under an already-chosen ``building``.

    Extracted so every mechanism that picks a building -- the rules matcher and
    the learned ranker -- fills Zone the same way. The ranker returned no zones
    at all before this, which left the Zone column permanently blank for exactly
    the organizations it exists to serve.
    """
    hits = find_zone_hits(
        locations_by_site,
        building,
        text=text,
        site=site,
        zone_min_chars=zone_min_chars,
        alias_min_chars=alias_min_chars,
    )
    return [hit.path for hit in hits][:max_zones]


def match_building(
    locations_by_site: Dict[str, Sequence[dict]],
    *,
    text: str,
    site: str = "",
    min_chars: int = DEFAULT_MIN_CHARS,
    zone_min_chars: int = DEFAULT_ZONE_MIN_CHARS,
    alias_min_chars: int = ALIAS_MIN_CHARS,
    max_zones: int = MAX_ZONE_MATCHES,
) -> Optional[Tuple[str, List[str], str]]:
    """
    Return (building, zone_paths, source) found in ``text``, or None.

    ``text`` should be the row's searchable content -- description, drawing
    number, site and project -- already concatenated by the caller.

    ``source`` is ``client_bifurcation`` when the matched building was authored
    by the client and ``taxonomy_match`` otherwise. The caller needs the
    distinction because the two carry different weight: a raw taxonomy name is
    only trusted for an organization with no trained head, while a name a human
    typed for this organization is also allowed to rescue a gated-out row.
    """
    # Names and aliases compete on one longest-match ranking, so a full
    # building name always beats a short abbreviation for a different building.
    hits = find_building_hits(
        locations_by_site,
        text=text,
        site=site,
        min_chars=min_chars,
        alias_min_chars=alias_min_chars,
    )
    if not hits:
        return None
    if len(hits) > 1 and hits[0].length == hits[1].length:
        # Ambiguous evidence is not evidence.
        logger.debug(
            "Zero-shot match refused, tie between %r",
            sorted(hit.building for hit in hits[:2]),
        )
        return None
    best = hits[0]
    zones = match_zones(
        locations_by_site,
        best.building,
        text=text,
        site=site,
        zone_min_chars=zone_min_chars,
        alias_min_chars=alias_min_chars,
        max_zones=max_zones,
    )
    return best.building, zones, best.source
