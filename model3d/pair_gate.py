"""Decide whether parallel line-pair walls are trustworthy.

Uses the same measurements as ``check_walls.measure``: if pair gaps are spread across
150–600 mm without a sharp peak, pairs are mostly casework / millwork — use poche fills only.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

# Defaults tuned on UHN-000026 (learning/12): real partitions peak; casework spreads.
PEAK_SHARE_MIN = 0.28
SPREAD_150_600_MAX = 0.55


@dataclass(frozen=True)
class PairDecision:
    use_pairs: bool
    reason: str
    gap_peak_share: Optional[float] = None
    gap_share_150_600: Optional[float] = None
    pair_rectangles: int = 0
    fill_polygons: int = 0

    def summary(self) -> dict:
        return asdict(self)


def decide_pairs(measured: dict, *, force_pairs: Optional[bool] = None,
                 force_no_pairs: bool = False) -> PairDecision:
    """``measured`` is the dict from ``check_walls.measure`` (or the same keys)."""
    if force_no_pairs:
        return PairDecision(False, "forced --no-pairs",
                            measured.get("gap_peak_share"), measured.get("gap_share_150_600"),
                            int(measured.get("pair_rectangles") or 0),
                            int(measured.get("fill_polygons") or 0))
    if force_pairs is True:
        return PairDecision(True, "forced pairs",
                            measured.get("gap_peak_share"), measured.get("gap_share_150_600"),
                            int(measured.get("pair_rectangles") or 0),
                            int(measured.get("fill_polygons") or 0))
    # fills on a wall's own layer say the CAD draws walls as solids (pairs with spread gaps are then casework,
    # UHN-000064); a wall pattern layer's fills say nothing of the pairs: HPHA's electrical layouts hatch only the
    # new walls on A-WALL-PATT and draw every existing wall as a line pair (HPHA-06913 lost its 34 rooms)
    fills = int(measured.get("fill_polygons") or 0) - int(measured.get("pattern_fill_polygons") or 0)
    pairs = int(measured.get("pair_rectangles") or 0)
    peak = float(measured.get("gap_peak_share") or 0.0)
    spread = float(measured.get("gap_share_150_600") or 0.0)
    if pairs == 0:
        return PairDecision(False, "no pair rectangles", peak, spread, pairs, fills)
    if fills > 0 and (peak < PEAK_SHARE_MIN or spread > SPREAD_150_600_MAX):
        return PairDecision(
            False,
            f"pairs look like casework (peak_share={peak:.2f} spread_150_600={spread:.2f})",
            peak, spread, pairs, fills,
        )
    if fills == 0 and pairs > 0:
        return PairDecision(True, "fills empty; pairs only source", peak, spread, pairs, fills)
    return PairDecision(True, "pair gap peak acceptable", peak, spread, pairs, fills)
