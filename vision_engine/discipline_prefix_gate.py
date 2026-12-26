"""
Prefix complementarity and OCR veto for locked discipline rules.

Drawing number leading token (e.g. M-201 → M) must match the rule primary when
prefix is in the known map; E-prefix uses Electrical vs Equipment disambiguation.
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Prefix discipline meanings come from DRAWING_PREFIX_MAPPINGS in config.ini.
# Keep this empty so missing/removed config prefixes do not silently fall back.
PREFIX_TO_PRIMARY = {}

E_PRIMARIES = frozenset({"Electrical", "Equipment"})

# Weak hints also come from DRAWING_PREFIX_MAPPINGS ("PREFIX = Discipline | hint").
_WEAK_PREFIX_HINTS = {}


_PLACEHOLDER_VALUES = {
    "",
    "-",
    "none",
    "none assigned",
    "nan",
    "null",
    "tbd",
    "unknown",
}
_LEADING_SHEET_RE = re.compile(r"^([A-Za-z]{1,3})(?:[\s._-]*)(\d+)([A-Za-z]?)$")
_COMPOSITE_LEADING_SHEET_RE = re.compile(
    r"^([A-Za-z]{1,3})(?:[\s._-]*)(\d{1,4})(?:[._-]\d{1,4}){1,3}[A-Za-z]?$"
)
_COMPACT_PRODUCT_RE = re.compile(r"(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9]{6,}")
_EMBEDDED_SHEET_RE = re.compile(r"\s([A-Za-z]{1,3})(?=\s*[-_]?\s*\d+[A-Za-z]?\b)")


def _clean_drawing_number(drawing_number: str) -> str:
    return str(drawing_number or "").strip()


def _is_placeholder(value: str) -> bool:
    return value.strip().lower() in _PLACEHOLDER_VALUES


def _looks_like_compact_product_code(value: str) -> bool:
    """
    Product/catalog identifiers often look like F4RD1AM..., PS520152EN, or
    23P18100. They should not act as drawing prefixes.
    """
    tokens = re.findall(r"[A-Za-z0-9]+", value or "")
    if re.fullmatch(r"[Ff]\d{1,2}[A-Za-z]?", value.strip()):
        return True
    if re.fullmatch(r"[A-Za-z]{1,4}[-_]\d{3,}(?:[-_][A-Za-z0-9]+)*", value.strip()):
        return True
    if re.fullmatch(
        r"#?[A-Za-z][-_][A-Za-z]{1,4}\d{2,}(?:[-_][A-Za-z0-9]+)*", value.strip()
    ):
        return True
    for token in tokens:
        if not _COMPACT_PRODUCT_RE.fullmatch(token):
            continue
        if not re.search(r"\d.*[A-Za-z]", token):
            continue
        return True
    return False


def _valid_leading_sheet_prefix(value: str) -> str:
    match = _LEADING_SHEET_RE.match(value)
    composite_match = None
    if not match:
        composite_match = _COMPOSITE_LEADING_SHEET_RE.match(value)
        if not composite_match:
            return ""

    if match:
        prefix, digits, suffix = match.groups()
    else:
        prefix, digits = composite_match.groups()
        suffix = ""
    prefix = prefix.upper()

    # F1/F2/F3 are often fixture/furniture/vendor sheet codes. Treat compact
    # one/two digit F sheets as non-discipline prefixes unless separated
    # (F-1) or explicitly written as fire protection (FP301).
    if (
        prefix == "F"
        and len(digits) <= 2
        and "-" not in value
        and "_" not in value
        and " " not in value
    ):
        return ""

    if suffix and len(value.replace("-", "").replace("_", "").replace(" ", "")) > 4:
        return ""

    return prefix


def extract_drawing_prefix(drawing_number: str) -> str:
    value = _clean_drawing_number(drawing_number)
    if not value or _is_placeholder(value):
        return ""
    if re.match(r"^[Ll]\d+\s*[-_]", value):
        return ""

    leading = _valid_leading_sheet_prefix(value)
    if leading:
        return leading

    # Compound sheet numbers like M300B3.2 or A110c.4 fail the standard regexes
    # and are mis-flagged as product codes.  The heuristic: a valid compound sheet
    # number has 1-3 leading letters followed by exactly 2-4 digits (zone/floor
    # code) that are NOT immediately followed by more digits.  This lets M300,
    # A110, SP300 through while rejecting PS520152EN (6 consecutive digits) and
    # F4RD1AM (single digit after the letter, typical of product codes).
    _simple_prefix_match = re.match(r"^([A-Za-z]{1,3})\d{2,4}(?!\d)", value)
    if _simple_prefix_match:
        return _simple_prefix_match.group(1).upper()

    if _looks_like_compact_product_code(value):
        return ""

    # Older drawing numbers often store the sheet prefix after the project
    # number, e.g. "6529 S5" or "6529 M-1". Treat only whitespace-separated
    # embedded prefixes as sheet prefixes so project codes like "1025-D-6" do
    # not accidentally become Architectural/Demolition sheets.
    for embedded in _EMBEDDED_SHEET_RE.finditer(value):
        return embedded.group(1).upper()
    return ""


def drawing_number_signal_text(
    drawing_number: str,
    *,
    enabled: bool = True,
    prefix_to_primary: Dict[str, str] = None,
) -> str:
    """
    Return drawing number text only when it looks useful for classification.

    Real sheet numbers should still support classification, including embedded
    forms such as "6529 M-1". Which prefixes are useful discipline signals is
    controlled by DRAWING_PREFIX_MAPPINGS; compact product/model identifiers are
    suppressed so they do not create fake discipline evidence in the priority
    classifier.
    """
    if not enabled:
        return ""
    value = _clean_drawing_number(drawing_number)
    if not value or _is_placeholder(value):
        return ""
    prefix = extract_drawing_prefix(value)
    effective_prefixes = (
        {str(key).upper() for key in prefix_to_primary}
        if prefix_to_primary is not None
        else set(PREFIX_TO_PRIMARY)
    )
    if prefix and prefix in effective_prefixes:
        return value
    if prefix or _looks_like_compact_product_code(value):
        return ""
    return ""


def drawing_prefix_support_hint(
    drawing_number: str,
    *,
    enabled: bool = True,
    prefix_to_primary: Dict[str, str] = None,
    prefix_hints: Dict[str, str] = None,
) -> str:
    """
    Drawing number as a weak supporting signal for priority-text classify only.
    Ambiguous prefixes (notably E) are intentionally ignored.

    Parameters
    ----------
    enabled:
        When False the hint is suppressed entirely (prefix signal disabled in config).
    prefix_hints:
        Prefix hint phrases from DRAWING_PREFIX_MAPPINGS.
    """
    if not enabled:
        return ""
    prefix = extract_drawing_prefix(drawing_number or "")
    if not prefix:
        return ""
    effective_map = (
        {str(key).upper(): str(value) for key, value in prefix_to_primary.items()}
        if prefix_to_primary is not None
        else dict(PREFIX_TO_PRIMARY)
    )
    effective_hints = (
        {str(key).upper(): str(value) for key, value in prefix_hints.items()}
        if prefix_hints is not None
        else dict(_WEAK_PREFIX_HINTS)
    )
    if prefix in effective_hints:
        return effective_hints[prefix]
    expected = effective_map.get(prefix, "")
    return expected.lower() if expected else ""


def _confidence_top_margin(
    confidence: Dict[str, float], restrict_to: List[str] = None
) -> Tuple[str, float, float]:
    if not confidence:
        return "Unknown", 0.0, 0.0
    items = list(confidence.items())
    if restrict_to:
        allowed = {x.lower() for x in restrict_to}
        items = [(k, v) for k, v in items if k.lower() in allowed]
    if not items:
        return "Unknown", 0.0, 0.0
    ordered = sorted(items, key=lambda x: x[1], reverse=True)
    top_k, top_s = ordered[0]
    second_s = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    return top_k, float(top_s), float(top_s - second_s)


def prefix_complements_locked_rule(
    drawing_number: str,
    rule_primary: str,
    priority_confidence: Dict[str, float],
    *,
    require_prefix_match: bool,
    e_ambiguous_policy: str,
    e_min_top_pct: float,
    e_min_margin_pct: float,
    enabled: bool = True,
    prefix_to_primary: Dict[str, str] = None,
) -> Tuple[bool, str]:
    """
    Returns (passes, reason_code).
    If require_prefix_match is False or enabled is False, always passes.

    Parameters
    ----------
    enabled:
        Master switch — when False the gate is bypassed entirely.
    prefix_to_primary:
        Prefix discipline mapping from DRAWING_PREFIX_MAPPINGS.
    """
    if not enabled:
        return True, "prefix_signal_disabled"

    if not require_prefix_match:
        return True, "prefix_gate_disabled"

    if not rule_primary or rule_primary in {"Unknown", "", "TBD"}:
        return True, "no_rule_primary"

    prefix = extract_drawing_prefix(drawing_number)
    if not prefix:
        return True, "prefix_empty_skip"

    effective_map = (
        {str(key).upper(): str(value) for key, value in prefix_to_primary.items()}
        if prefix_to_primary is not None
        else dict(PREFIX_TO_PRIMARY)
    )

    if prefix in effective_map:
        expected = effective_map[prefix]
        if rule_primary.strip().lower() == expected.lower():
            return True, "prefix_match"
        return True, "soft_prefix_mismatch"

    if prefix == "E":
        rp = rule_primary.strip()
        if rp in E_PRIMARIES:
            return True, "e_prefix_rule_electrical_or_equipment"
        top_e, top_s, margin = _confidence_top_margin(
            priority_confidence, list(E_PRIMARIES)
        )
        if top_e == "Unknown" or top_e not in E_PRIMARIES:
            if e_ambiguous_policy == "reject_locked":
                return False, "e_ambiguous_reject_locked"
            return True, "e_ambiguous_allow_locked"
        if top_s >= e_min_top_pct and margin >= e_min_margin_pct:
            if rp.lower() == top_e.lower():
                return True, "e_priority_disambiguated_match"
            return True, "soft_e_priority_mismatch"
        if e_ambiguous_policy == "reject_locked":
            return False, "e_ambiguous_reject_locked"
        return True, "e_ambiguous_allow_locked"

    # Unknown multi-letter or other prefix — do not enforce.
    return True, "prefix_unknown_skip"


def ocr_vetoes_locked_rule(
    rule_primary: str,
    ocr_confidence: Dict[str, float],
    *,
    enabled: bool,
    veto_min_top_pct: float,
    veto_min_margin_pct: float,
) -> Tuple[bool, str]:
    """
    Returns (veto, reason). veto True means do not accept locked_rules.
    """
    if not enabled or not ocr_confidence or not rule_primary:
        return False, ""

    ocr_top, top_s, margin = _confidence_top_margin(ocr_confidence)
    if ocr_top in {"Unknown", ""}:
        return False, ""

    if ocr_top.lower() == rule_primary.strip().lower():
        return False, ""

    if top_s >= veto_min_top_pct and margin >= veto_min_margin_pct:
        return True, "rule_rejected_ocr_disagreement"

    return False, ""


# --- S sheets: the whole sheet's keywords, with S a soft hint ---------------------
#
# "S" numbers Site and Structural sheets, but not only them: HS-0082 "S-1" is a sheet of
# mechanical SPECIFICATIONS. A short text can tip an S sheet the wrong way: CN Plaza
# garage S.3 ("PLAN, PARKING LEVEL - P3") became Site/Landscaping from its one "PARKING"
# while the sheet prints slab and wall details all over (NOORIENT-1121, 2026-11-21). So
# on an S sheet the whole sheet's keywords (lib/keywords.csv) may replace the engine's
# answer with the discipline they clearly favour. S is a soft hint (user, 2026-11-22):
# Site or Structural needs only to beat the engine's answer; any other discipline must
# also beat the stronger of Site and Structural. Only the discipline changes: the
# sub-discipline is left blank for review, since the org's own sub-disciplines
# ("Framing Plan") need not match keywords.csv's ("Framing").

S_SHEET_DISCIPLINES = ("Site", "Structural")
# Another discipline wins only with at least this many hits, from at least two different
# keywords, and this many times the engine's answer's hits (and, unless it is Site or
# Structural, this many times the stronger of those two).
S_SHEET_MIN_HITS = 6
S_SHEET_RATIO = 3
S_SHEET_MIN_KEYWORDS = 2
S_SHEET_REASON_KEYWORDS = 5


def _plain_words(text) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).strip()


def sheet_keyword_hits(ocr_text, keywords) -> Dict[str, int]:
    """{keyword: whole-word occurrences in the sheet's text}, for the keywords found."""
    text = _plain_words(ocr_text)
    hits: Dict[str, int] = {}
    for keyword in keywords:
        word = _plain_words(keyword)
        if not word:
            continue
        count = len(re.findall(r"(?<![a-z0-9])" + re.escape(word) + r"(?![a-z0-9])", text))
        if count:
            hits[word] = count
    return hits


def _shown_keywords(hits: Dict[str, int]) -> str:
    most = sorted(hits, key=lambda k: (-hits[k], k))[:S_SHEET_REASON_KEYWORDS]
    return ", ".join(sorted(most))


def s_sheet_by_sheet_keywords(results: dict, drawing_number: str, ocr_text, keyword_rows) -> dict:
    """The engine's ``results`` with the discipline the whole sheet's keywords clearly
    favour, when the drawing is an S sheet (S a soft hint toward Site / Structural);
    otherwise unchanged."""
    if extract_drawing_prefix(drawing_number) != "S":
        return results
    current = str(results.get("discipline") or "")
    words: Dict[str, List[str]] = {}
    for row in keyword_rows or []:
        if row.get("DISCIPLINE") and row.get("KEYWORD"):
            words.setdefault(row["DISCIPLINE"], []).append(row["KEYWORD"])
    hits = {name: sheet_keyword_hits(ocr_text, keywords) for name, keywords in words.items()}
    count = {name: sum(found.values()) for name, found in hits.items()}
    mine = count.get(current, 0)
    hinted = max([count.get(name, 0) for name in S_SHEET_DISCIPLINES])

    def wins(name: str) -> bool:
        if name == current or count[name] < max(S_SHEET_MIN_HITS, S_SHEET_RATIO * mine):
            return False
        if len(hits[name]) < S_SHEET_MIN_KEYWORDS:
            return False
        return name in S_SHEET_DISCIPLINES or count[name] >= S_SHEET_RATIO * hinted

    winners = [name for name in count if wins(name)]
    if not winners:
        return results
    best = max(winners, key=lambda name: (count[name], name in S_SHEET_DISCIPLINES))
    out = dict(results)
    out.update(
        discipline=best,
        sub_discipline="",
        discipline_source="s_sheet_keywords",
        discipline_fallback_reason=(
            f"s_sheet_keywords: {best} {count[best]} ({_shown_keywords(hits[best])}) "
            f"vs {current or 'blank'} {mine} ({_shown_keywords(hits.get(current, {}))})"
        ),
    )
    return out


def load_sheet_keywords(path: str = "lib/keywords.csv") -> List[dict]:
    """keywords.csv rows (KEYWORD, DISCIPLINE, SUB_DISCIPLINE); [] when it can't be read."""
    import csv
    import os

    if not os.path.isabs(path):
        path = os.path.join(os.getcwd(), path)
    try:
        with open(path, encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    except (OSError, csv.Error):
        return []
