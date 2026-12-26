"""
Model-primary classification with the rules engine as fallback.

The model answers when it is confident and its answer is valid for the selected
organisation. Everything else delegates to ``classify_row``, which is NOT
modified by this module -- the rules engine remains exactly what it was.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

from .model_artifact import ModelBundle, build_feature_text
from .score_cache import MISSING, ScoreCache, pending_texts
from .service import classify_row

logger = logging.getLogger(__name__)

MODEL_SOURCE = "model"
LOW_CONFIDENCE_REASON = "model_low_confidence"
OUTSIDE_TAXONOMY_REASON = "model_outside_org_taxonomy"
# The rules path caps sub-disciplines at 4 and joins with "; ". Match it.
MAX_SUB_DISCIPLINES = 4
SUB_DISCIPLINE_SEPARATOR = "; "
SUB_SOURCE_MODEL = "model"
SUB_SOURCE_RULES = "rules_fallback"


def predict_discipline(
    bundle: ModelBundle, text: str
) -> Tuple[Optional[str], float, Dict[str, float]]:
    """
    Return (label, confidence, scores).

    ``scores`` is ``{discipline: percentage}`` in the same shape ``classify_row``
    produces, because the UI and CLI derive their `discipline_conf_top_pct` and
    `discipline_conf_margin_pct` columns from ``result["confidence"]`` via
    `_top_margin`. Returning only a scalar leaves those columns at 0.0 and makes
    every model row look like a low-confidence problem row.

    Returns (None, 0.0, {}) when prediction is impossible.
    """
    pipeline = getattr(bundle, "discipline_pipeline", None)
    if pipeline is None:
        return None, 0.0, {}
    try:
        key = (pipeline, None, text)
        proba = _DISCIPLINE_CACHE.get(key)
        if proba is MISSING:
            proba = tuple(pipeline.predict_proba([text])[0])
            _DISCIPLINE_CACHE.put(key, proba)
        classes = list(pipeline.classes_)
        scores = {
            str(label): float(value) * 100.0 for label, value in zip(classes, proba)
        }
        best = max(range(len(classes)), key=lambda i: proba[i])
        return str(classes[best]), float(proba[best]), scores
    except Exception as exc:
        logger.debug("Model prediction failed (%s); falling back", type(exc).__name__)
        return None, 0.0, {}


# One scoring result per distinct text, per pipeline.
#
# Sized to hold more than one warm chunk: the batch pass fills a chunk and the
# row loop consumes it immediately, so a cache smaller than the chunk would
# evict its own earliest entries before they were read. Each sub-discipline
# entry holds 117 (label, score) pairs at roughly 11.5 KB, which is why this is
# capped at all -- an early 8192 grew the heap 58 MB over 2,027 rows and bought
# nothing over 512, because a workbook's repeated titles cluster locally.
_SCORE_CACHE_SIZE = 1024

_SUB_CACHE = ScoreCache(_SCORE_CACHE_SIZE)
_DISCIPLINE_CACHE = ScoreCache(_SCORE_CACHE_SIZE)


def _rank(labels: Tuple[str, ...], scores) -> Tuple[Tuple[str, float], ...]:
    return tuple(
        sorted(zip(labels, map(float, scores)), key=lambda p: p[1], reverse=True)
    )


def _sub_head(bundle: ModelBundle):
    """(pipeline, labels) for the sub-discipline head, or (None, ())."""
    pipeline = getattr(bundle, "sub_discipline_pipeline", None)
    labels = tuple(getattr(bundle, "sub_discipline_labels", []) or [])
    if pipeline is None or not labels:
        return None, ()
    return pipeline, labels


def _sub_discipline_scores(bundle: ModelBundle, text: str) -> List[Tuple[str, float]]:
    """Return every (label, margin) from the sub-discipline head, best first."""
    pipeline, labels = _sub_head(bundle)
    if pipeline is None:
        return []
    key = (pipeline, labels, text)
    cached = _SUB_CACHE.get(key)
    if cached is not MISSING:
        return list(cached)
    try:
        scores = pipeline.decision_function([text])[0]
    except Exception as exc:
        logger.debug("Sub-discipline prediction failed (%s)", type(exc).__name__)
        return []
    ranked = _rank(labels, scores)
    _SUB_CACHE.put(key, ranked)
    return list(ranked)


def warm_scores(bundle: ModelBundle, texts: Sequence[str]) -> int:
    """
    Score a batch of texts in one call each, filling the caches.

    This is the whole optimisation. The row loop is unchanged and still runs a
    row at a time -- it simply finds its answers already computed. Batched and
    per-row results were compared over 400 real rows on both heads and came out
    bit-identical (``max|diff| == 0.0``), so this cannot change an answer.

    Returns how many texts were actually scored. Never raises: a failed batch
    leaves the cache empty and every row scores itself exactly as before.
    """
    warmed = 0
    for pipeline, labels, cache, call in (
        (
            getattr(bundle, "discipline_pipeline", None),
            None,
            _DISCIPLINE_CACHE,
            "predict_proba",
        ),
        (*_sub_head(bundle), _SUB_CACHE, "decision_function"),
    ):
        if pipeline is None:
            continue
        def key_for(text, _p=pipeline, _l=labels):
            return (_p, _l, text)

        pending = pending_texts(cache, key_for, texts)
        if not pending:
            continue
        try:
            matrix = getattr(pipeline, call)(pending)
        except Exception as exc:  # noqa: BLE001 - reported, never propagated
            logger.debug("Batch scoring failed (%s); rows will score themselves",
                         type(exc).__name__)
            continue
        for text, row in zip(pending, matrix):
            cache.put(key_for(text),
                      _rank(labels, row) if labels is not None else tuple(row))
        cache.warmed += len(pending)
        warmed += len(pending)
    return warmed


def cache_info() -> dict:
    """Hit/miss counters for both heads, for the run log."""
    return {"discipline": _DISCIPLINE_CACHE.info(), "sub_discipline": _SUB_CACHE.info()}


def clear_score_cache() -> None:
    """Drop cached scores, e.g. after a model is reloaded in-process."""
    _SUB_CACHE.clear()
    _DISCIPLINE_CACHE.clear()


def _select_from_scores(scores, max_labels: int) -> List[str]:
    """The labels a one-vs-rest boundary actually asserts."""
    return [label for label, score in scores if score > 0][:max_labels]


def select_sub_disciplines(bundle: ModelBundle, text: str,
                           max_labels: int = MAX_SUB_DISCIPLINES) -> List[str]:
    """
    Return the sub-disciplines the model actually predicts, best first.

    Sub-discipline is genuinely multi-label -- 38.7% of training documents carry
    more than one -- so this applies the one-vs-rest decision boundary (a
    positive margin means "this label applies") rather than taking only the top
    scorer. Capped at ``max_labels`` to match the rules path, which also caps
    at 4 and joins with "; ".

    Returns an empty list when no label clears the boundary. That is a real
    answer, not a failure: about 16% of documents genuinely have no
    sub-discipline, and inventing one would be overconfident. The ranked
    suggestions in ``discipline_sub_suggestions`` still give a reviewer hints.
    """
    return _select_from_scores(_sub_discipline_scores(bundle, text), max_labels)


def predict_sub_disciplines(bundle: ModelBundle, text: str,
                            top_n: int = 3) -> List[Tuple[str, float]]:
    """
    Return up to top_n (label, score) sub-discipline suggestions.

    Ranked suggestions, not an authority: measured precision@1 is 73.7% while
    exact-set accuracy is 42.0%, so the top pick is usually right but the full
    set usually is not.
    """
    return _sub_discipline_scores(bundle, text)[:top_n]


def borrow_sub_discipline(rules_result: Dict, model_discipline: str,
                          org_taxonomy=None) -> str:
    """
    Take a sub-discipline from a rules-engine result, but only if it is valid
    for the discipline the *model* chose.

    The rules engine picks its sub-discipline to suit its own discipline. When
    the two agree, the sub transfers cleanly. When they disagree it is suspect:
    attaching a Mechanical sub-discipline (say ``Plumbing; Piping``) to a
    drawing the model called Structural is worse than leaving the field blank.

    So it is accepted when either:

    * the rules engine reached the same discipline as the model, or
    * the organisation's taxonomy vouches for that sub-discipline under the
      model's discipline -- multi-valued subs are filtered to the valid parts.

    Returns "" when nothing can be transferred safely.
    """
    sub = str(rules_result.get("sub_discipline") or "").strip()
    if not sub:
        return ""

    rules_discipline = str(rules_result.get("discipline") or "").strip()
    if rules_discipline.lower() == str(model_discipline or "").strip().lower():
        return sub

    valid_map = getattr(org_taxonomy, "valid_sub_disciplines", None) or {}
    valid = valid_map.get(str(model_discipline or "").strip().lower()) or frozenset()
    if not valid:
        return ""

    kept = [
        part for part in (p.strip() for p in sub.split(SUB_DISCIPLINE_SEPARATOR))
        if part and part.lower() in valid
    ]
    return SUB_DISCIPLINE_SEPARATOR.join(kept)


def _allowed_by_taxonomy(org_taxonomy, discipline: str) -> bool:
    """
    True when the org defines this discipline, or when no taxonomy is known.

    The attribute is ``valid_disciplines`` — see ``OrgTaxonomyContext`` in
    ``org_taxonomy_fetch.py``. Reading a differently-named attribute here makes
    the guard silently pass everything, which is exactly what happened before.
    """
    if org_taxonomy is None:
        return True
    allowed = getattr(org_taxonomy, "valid_disciplines", None)
    if not allowed:
        return True
    return discipline in allowed


def classify_row_with_model(
    classifier,
    *,
    site: str = "",
    description: str = "",
    drawing_number: str = "",
    ocr_text: str = "",
    bundle: Optional[ModelBundle] = None,
    org_taxonomy=None,
    threshold: float = 0.60,
    **classify_row_kwargs,
) -> Dict:
    """
    Classify one row, model first, rules engine second.

    Falls through to ``classify_row`` unchanged when there is no bundle, the
    model is not confident enough, the prediction is not valid for the selected
    organisation, or prediction raises.
    """
    def _run_rules() -> Dict:
        return classify_row(
            classifier,
            site=site,
            description=description,
            drawing_number=drawing_number,
            ocr_text=ocr_text,
            org_taxonomy=org_taxonomy,
            **classify_row_kwargs,
        )

    def _fallback(reason: Optional[str]) -> Dict:
        result = _run_rules()
        if reason and not result.get("discipline_fallback_reason"):
            result["discipline_fallback_reason"] = reason
        return result

    if bundle is None:
        return _fallback(None)

    text = build_feature_text(description, drawing_number, site)
    discipline, confidence, scores = predict_discipline(bundle, text)

    if discipline is None:
        return _fallback(LOW_CONFIDENCE_REASON)
    if not _allowed_by_taxonomy(org_taxonomy, discipline):
        return _fallback(OUTSIDE_TAXONOMY_REASON)
    if confidence < threshold:
        return _fallback(LOW_CONFIDENCE_REASON)

    # Scored ONCE. These two lines used to call predict_ and select_, each of
    # which ran the full 117-estimator head over the same text -- the identical
    # computation, twice, on adjacent lines.
    sub_scores = _sub_discipline_scores(bundle, text)
    suggestions = sub_scores[:3]
    selected = _select_from_scores(sub_scores, MAX_SUB_DISCIPLINES)
    sub_text = SUB_DISCIPLINE_SEPARATOR.join(selected)
    sub_source = SUB_SOURCE_MODEL if sub_text else ""

    # The model names no sub-discipline for roughly a third of the rows it
    # answers. Rather than leave the column blank, ask the rules engine -- but
    # only keep its answer if it is valid for the discipline the model chose.
    if not sub_text:
        borrowed = borrow_sub_discipline(_run_rules(), discipline, org_taxonomy)
        if borrowed:
            sub_text, sub_source = borrowed, SUB_SOURCE_RULES

    ranked = sorted(scores.values(), reverse=True)
    margin = (ranked[0] - ranked[1]) if len(ranked) > 1 else confidence * 100.0
    return {
        "discipline": discipline,
        "sub_discipline": sub_text,
        "discipline_sub_source": sub_source,
        "discipline_source": MODEL_SOURCE,
        # Consumed by the UI/CLI via _top_margin() to fill the confidence columns.
        "confidence": scores,
        "discipline_conf_top_pct": confidence * 100.0,
        "discipline_conf_margin_pct": margin,
        "discipline_fallback_reason": "",
        "discipline_needs_review": False,
        "discipline_review_reason": "",
        "discipline_model_version": getattr(bundle, "model_version", ""),
        "discipline_sub_suggestions": "; ".join(
            f"{label} ({score:.2f})" for label, score in suggestions
        ),
    }
