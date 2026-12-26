"""
Strict vs best-effort vs TBD for discipline classifier scores (percentages).

Used by utils.process_drawing_text, discipline_engine.service, and late merge.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DisciplineAdmission:
    """Whether to accept the top label from confidence scores."""

    accepted: bool
    best_effort: bool
    fallback_reason: str

    @property
    def discipline_confident(self) -> bool:
        """If True, downstream may skip further fallback (e.g. full OCR)."""
        return self.accepted


def decide_discipline_admission(
    predicted_discipline: str,
    top_score: float,
    margin: float,
    strict_top: float,
    strict_margin: float,
    *,
    best_effort_enabled: bool,
    tbd_max_top_pct: float,
    best_effort_min_top_pct: float,
    best_effort_min_margin_pct: float,
) -> DisciplineAdmission:
    """
    strict: top >= strict_top and margin >= strict_margin and valid pred.
    Hard TBD: top_score < tbd_max_top_pct (all scores too low).
    Best-effort: strict failed, pred valid, top/margin meet relaxed mins (if enabled).
    Else: TBD with below_discipline_threshold.
    """
    pred_ok = bool(
        predicted_discipline
        and str(predicted_discipline).strip()
        and str(predicted_discipline).strip().lower() != "unknown"
    )

    if pred_ok and top_score >= strict_top and margin >= strict_margin:
        return DisciplineAdmission(True, False, "")

    if top_score < float(tbd_max_top_pct):
        return DisciplineAdmission(False, False, "below_absolute_confidence_floor")

    if not pred_ok:
        return DisciplineAdmission(False, False, "below_discipline_threshold")

    if (
        best_effort_enabled
        and top_score >= float(best_effort_min_top_pct)
        and margin >= float(best_effort_min_margin_pct)
    ):
        return DisciplineAdmission(True, True, "best_effort_relaxed_thresholds")

    return DisciplineAdmission(False, False, "below_discipline_threshold")
