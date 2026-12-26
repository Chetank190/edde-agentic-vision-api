from typing import Dict, Tuple


def confidence_metrics(confidence: Dict[str, float]) -> Tuple[float, float]:
    if not confidence:
        return 0.0, 0.0
    ordered = sorted(confidence.items(), key=lambda x: x[1], reverse=True)
    top = float(ordered[0][1])
    second = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    return top, (top - second)


def confident_enough(
    confidence: Dict[str, float], min_top: float, min_margin: float
) -> bool:
    top, margin = confidence_metrics(confidence)
    return top >= min_top and margin >= min_margin

