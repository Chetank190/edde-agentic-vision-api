"""
Late-stage blend of full-OCR and site+description-only keyword scores.
Shared by utils.process_drawing_text and discipline_engine.service (no utils import).
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Optional, Tuple

from .classify import DrawingClassifier
from .discipline_admission import decide_discipline_admission


def _confidence_metrics(confidence: Dict[str, float]) -> Tuple[float, float]:
    if not confidence:
        return 0.0, 0.0
    ordered = sorted(confidence.items(), key=lambda x: x[1], reverse=True)
    top_score = float(ordered[0][1])
    second_score = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    return top_score, (top_score - second_score)


def _normalize_score_counter(scores: Counter) -> Dict[str, float]:
    total = float(sum(scores.values()))
    if total <= 0:
        return {}
    return dict(
        sorted(
            ((label, (score / total) * 100.0) for label, score in scores.items()),
            key=lambda item: item[1],
            reverse=True,
        )
    )


def _apply_org_taxonomy_boost(
    confidence: Dict[str, float],
    org_valid_disciplines: "FrozenSet[str]",
    boost_factor: float = 1.15,
) -> Dict[str, float]:
    """
    Multiply confidence scores for disciplines present in the org taxonomy.
    Returns a new dict sorted descending by boosted score.
    No-ops (returns unchanged dict) if org_valid_disciplines is empty or
    boost_factor is 1.0.
    """
    if not org_valid_disciplines or boost_factor == 1.0:
        return confidence
    boosted = {
        disc: score * (boost_factor if disc in org_valid_disciplines else 1.0)
        for disc, score in confidence.items()
    }
    total = float(sum(boosted.values()))
    if total > 0:
        boosted = {disc: (score / total) * 100.0 for disc, score in boosted.items()}
    return dict(sorted(boosted.items(), key=lambda x: x[1], reverse=True))


def _rank_subdisciplines_for_discipline(
    cleaned_text: str, classifier: DrawingClassifier, discipline: str
) -> Dict[str, float]:
    if not cleaned_text or not discipline or discipline == "Unknown":
        return {}

    sub_scores = Counter()
    discipline_mask = (
        classifier.mapping["DISCIPLINE"].str.lower() == discipline.lower().strip()
    )
    rows = classifier.mapping[discipline_mask]

    for _, row in rows.iterrows():
        keyword = row["KEYWORD"]
        sub_discipline = row["SUB_DISCIPLINE"]
        variants = classifier.keyword_variations.get(keyword, [keyword])
        for variant in variants:
            pattern = r"\b" + re.escape(variant) + r"(?:s|es|ing|ed)?\b"
            matches = len(re.findall(pattern, cleaned_text, re.IGNORECASE))
            if matches > 0:
                sub_scores[sub_discipline] += matches * (len(variant.split()) + 1)

    total = sum(sub_scores.values())
    if total <= 0:
        return {}
    return {
        sub: (score / total) * 100.0
        for sub, score in sorted(sub_scores.items(), key=lambda x: x[1], reverse=True)
    }


def _select_subdisciplines(
    sub_confidence: Dict[str, float],
    threshold_pct: float,
    *,
    max_count: int = 2,
    close_margin_pct: float = 12.0,
) -> str:
    ordered = [
        (sub, float(pct))
        for sub, pct in sorted(sub_confidence.items(), key=lambda x: x[1], reverse=True)
        if float(pct) >= threshold_pct
    ]
    if not ordered:
        return ""

    specifics = [(sub, pct) for sub, pct in ordered if sub.strip().lower() != "general"]
    if specifics:
        ordered = specifics

    top_sub, top_pct = ordered[0]
    selected = [top_sub]
    for sub, pct in ordered[1:]:
        if len(selected) >= max_count:
            break
        if pct >= top_pct - close_margin_pct:
            selected.append(sub)

    return "; ".join(selected)


def late_stage_merge_full_ocr_with_site_description(
    classifier: DrawingClassifier,
    cleaned_ocr_text: str,
    site_description_text: str,
    late_weight: float,
    discipline_threshold_pct: float,
    discipline_margin_threshold_pct: float,
    sub_discipline_threshold_pct: float,
    sd_conclusive_top_pct: Optional[float] = None,
    sd_conclusive_margin_pct: Optional[float] = None,
    discipline_enable_best_effort: int = 0,
    discipline_tbd_max_top_pct: float = 20.0,
    discipline_best_effort_min_top_pct: float = 25.0,
    discipline_best_effort_min_margin_pct: float = 5.0,
) -> Optional[Dict]:
    """
    Blend raw confidence-path scores from full OCR with site+description-only text.
    Only runs when site_description_text meets the SD gate (default: same as strict
    thresholds); final merged label still uses strict discipline_threshold_pct /
    discipline_margin_threshold_pct.
    """
    if late_weight <= 0 or not cleaned_ocr_text or not site_description_text:
        return None

    sd_gate_top = (
        sd_conclusive_top_pct
        if sd_conclusive_top_pct is not None
        else discipline_threshold_pct
    )
    sd_gate_margin = (
        sd_conclusive_margin_pct
        if sd_conclusive_margin_pct is not None
        else discipline_margin_threshold_pct
    )

    sd_confidence = _normalize_score_counter(
        classifier.discipline_score_counter_for_confidence(site_description_text)
    )
    sd_top, sd_margin = _confidence_metrics(sd_confidence)
    sd_top_discipline = (
        next(iter(sd_confidence.keys())) if sd_confidence else "Unknown"
    )
    sd_conclusive = (
        sd_top_discipline not in {"Unknown", ""}
        and sd_top >= sd_gate_top
        and sd_margin >= sd_gate_margin
    )
    if not sd_conclusive:
        return None

    ocr_raw = classifier.discipline_score_counter_for_confidence(cleaned_ocr_text)
    sd_raw = classifier.discipline_score_counter_for_confidence(site_description_text)
    merged_raw: Counter = Counter()
    for key in set(ocr_raw.keys()) | set(sd_raw.keys()):
        merged_raw[key] = (1.0 - late_weight) * ocr_raw[key] + late_weight * sd_raw[
            key
        ]

    total_merged = float(sum(merged_raw.values()))
    if total_merged <= 0:
        return None

    merged_confidence = {
        disc: (score / total_merged) * 100.0
        for disc, score in merged_raw.items()
    }
    merged_confidence = dict(
        sorted(merged_confidence.items(), key=lambda x: x[1], reverse=True)
    )

    predicted_discipline = next(iter(merged_confidence.keys()))
    top_score, margin = _confidence_metrics(merged_confidence)
    admission = decide_discipline_admission(
        predicted_discipline,
        top_score,
        margin,
        discipline_threshold_pct,
        discipline_margin_threshold_pct,
        best_effort_enabled=int(discipline_enable_best_effort or 0) == 1,
        tbd_max_top_pct=float(discipline_tbd_max_top_pct),
        best_effort_min_top_pct=float(discipline_best_effort_min_top_pct),
        best_effort_min_margin_pct=float(discipline_best_effort_min_margin_pct),
    )
    discipline_confident = admission.discipline_confident
    best_effort = admission.best_effort

    sub_confidence = _rank_subdisciplines_for_discipline(
        cleaned_ocr_text, classifier, predicted_discipline
    )
    sub_discipline = ""
    if discipline_confident and not best_effort:
        sub_discipline = _select_subdisciplines(
            sub_confidence, sub_discipline_threshold_pct
        )

    if discipline_confident:
        fallback_reason = admission.fallback_reason or ""
    else:
        fallback_reason = admission.fallback_reason or "late_stage_merge_below_threshold"

    return {
        "source": "full_ocr_site_description_merge",
        "discipline": predicted_discipline if discipline_confident else "TBD",
        "sub_discipline": sub_discipline if discipline_confident else "",
        "confidence": merged_confidence,
        "discipline_confident": discipline_confident,
        "fallback_reason": fallback_reason,
        "sub_confidence": sub_confidence,
    }
