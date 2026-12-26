import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

from .discipline_prefix_gate import extract_drawing_prefix

logger = logging.getLogger(__name__)


def _normalize_text(
    text: str, abbreviation_map: Optional[Dict[str, str]] = None
) -> str:
    if text is None:
        return ""

    normalized = str(text).lower().strip()
    replacements = {
        "sect'n": "sections",
        "det.": "details",
        "dets": "details",
        "h.v.a.c": "hvac",
        "plbg": "plumbing",
        "rcp": "reflected ceiling plan",
        "&": " and ",
        "/": " ",
        "-": " ",
    }
    if abbreviation_map:
        for key, value in abbreviation_map.items():
            replacements[str(key).lower()] = str(value).lower()

    for old, new in replacements.items():
        normalized = normalized.replace(old, new)

    normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _drawing_prefix(drawing_number: str) -> str:
    return extract_drawing_prefix(drawing_number or "")


def _contains_any(text: str, phrases: List[str]) -> bool:
    return any(str(p).lower() in text for p in phrases if p)


def _contains_all(text: str, phrases: List[str]) -> bool:
    return all(str(p).lower() in text for p in phrases if p)


def _split_output(output: str) -> Tuple[str, str]:
    if not output:
        return "Unknown", ""
    parts = [p.strip() for p in str(output).split(";") if str(p).strip()]
    if not parts:
        return "Unknown", ""
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], ";".join(parts[1:])


def load_rules_spec(
    spec_path: str = "lib/discipline_rules_spec.json",
) -> Dict[str, Any]:
    if not os.path.isabs(spec_path):
        spec_path = os.path.join(os.getcwd(), spec_path)

    with open(spec_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def classify_locked_discipline(
    description: str, drawing_number: str, spec: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Classify using the locked rules spec.

    Returns:
        {
            "discipline": str,
            "sub_discipline": str,
            "raw_output": str,
            "needs_review": bool,
            "reason": str
        }
    """
    rules = spec.get("rules", {})
    normalization = rules.get("normalization", {})
    abbreviation_map = normalization.get("normalize_abbreviations", {})

    desc = _normalize_text(description or "", abbreviation_map)
    prefix = _drawing_prefix(drawing_number or "")

    explicit_overrides = rules.get("explicit_overrides", [])
    for override in explicit_overrides:
        if "if_drawing_prefix_equals" in override:
            prefixes = [str(p).upper() for p in override["if_drawing_prefix_equals"]]
            if prefix in prefixes:
                output = override.get("then_output", "")
                discipline, sub_discipline = _split_output(output)
                return {
                    "discipline": discipline,
                    "sub_discipline": sub_discipline,
                    "raw_output": output,
                    "needs_review": False,
                    "reason": f"prefix_override:{prefix}",
                }

        if "if_description_contains" in override and _contains_any(
            desc, override["if_description_contains"]
        ):
            if "then_output" in override:
                output = override["then_output"]
                discipline, sub_discipline = _split_output(output)
                return {
                    "discipline": discipline,
                    "sub_discipline": sub_discipline,
                    "raw_output": output,
                    "needs_review": False,
                    "reason": "description_override",
                }

    for combo in rules.get("combination_rules", []):
        phrases = combo.get("if_description_contains_all", [])
        if phrases and _contains_all(desc, phrases):
            output = combo.get("then_output", "")
            discipline, sub_discipline = _split_output(output)
            return {
                "discipline": discipline,
                "sub_discipline": sub_discipline,
                "raw_output": output,
                "needs_review": False,
                "reason": "combination_rule",
            }

    added_output_parts: List[str] = []
    for override in explicit_overrides:
        if "then_output_add" in override and "if_description_contains" in override:
            if _contains_any(desc, override["if_description_contains"]):
                for part in str(override["then_output_add"]).split(";"):
                    clean_part = part.strip()
                    if clean_part and clean_part not in added_output_parts:
                        added_output_parts.append(clean_part)

    if added_output_parts:
        output = ";".join(added_output_parts)
        discipline, sub_discipline = _split_output(output)
        return {
            "discipline": discipline,
            "sub_discipline": sub_discipline,
            "raw_output": output,
            "needs_review": False,
            "reason": "added_outputs",
        }

    for conditional in rules.get("drawing_prefix_conditionals", []):
        if str(conditional.get("prefix", "")).upper() != prefix:
            continue
        if _contains_any(
            desc, conditional.get("if_description_contains", [])
        ) or _contains_any(desc, conditional.get("if_description_contains_any", [])):
            output = conditional.get("then_output", "")
            discipline, sub_discipline = _split_output(output)
            return {
                "discipline": discipline,
                "sub_discipline": sub_discipline,
                "raw_output": output,
                "needs_review": False,
                "reason": "prefix_conditional",
            }

    keyword_map = rules.get("keyword_map", {})
    for primary_discipline, sub_map in keyword_map.items():
        matched_subs = []
        for sub_discipline, keywords in sub_map.items():
            if _contains_any(desc, keywords):
                matched_subs.append(sub_discipline)
        if matched_subs:
            output = ";".join([primary_discipline] + matched_subs)
            return {
                "discipline": primary_discipline,
                "sub_discipline": ";".join(matched_subs),
                "raw_output": output,
                "needs_review": False,
                "reason": "keyword_map",
            }

    # Prefix fallback is weak evidence by design.
    for fallback in rules.get("drawing_prefix_fallbacks", []):
        fallback_prefix = str(fallback.get("prefix", "")).upper()
        if fallback_prefix == prefix:
            output = fallback.get("default_output", "")
            discipline, sub_discipline = _split_output(output)
            return {
                "discipline": discipline,
                "sub_discipline": sub_discipline,
                "raw_output": output,
                "needs_review": True,
                "reason": f"weak_prefix_fallback:{prefix}",
            }

    return {
        "discipline": "Unknown",
        "sub_discipline": "",
        "raw_output": "",
        "needs_review": True,
        "reason": "no_rule_match",
    }


def row_drawing_number(row_data: Any) -> str:
    candidates = [
        "drawing_number",
        "drawing number",
        "Drawing Number",
        "sheet_number",
        "sheet number",
        "document_id",
        "document id",
        "Document #",
        "document #",
    ]
    for column_name in candidates:
        if column_name in row_data:
            value = row_data[column_name]
            if value is None:
                continue
            value = str(value).strip()
            if value and value.lower() not in {"none assigned", "nan", "none"}:
                return value
    return ""
