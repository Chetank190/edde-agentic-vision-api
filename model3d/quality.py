"""A quality grade for every 3D model: High, Medium or Low, with the reasons.

The grade only says how much of the model was confirmed, not that it was compared with the building:

* Low (a hard fault): the view's own dimensions disagree with its printed scale; a printed scale nothing measured
  on a sheet whose text is smaller than any drafting standard prints it (a reduced print, ``REDUCED_TEXT_PT``); its
  doors do (a printed
  scale with nothing measured: the median door is not 0.78-1.8 m wide, ``door_scale``); the walls are not
  a closed solid; or the 3D walls at the floor do not have the 2D walls' area (more than 1 % off).
  On an imperial sheet, a printed scale at which hardly any door is a standard leaf width (``door_leaves``:
  HPHA's at their printed scales, 0-5 % of them; UHN's 60-86 %) is a hard fault too, as is a scale borrowed
  from the job's sections when this sheet's doors fit standard widths at its printed scale and not at the job's.
* Medium (unconfirmed): the scale is only the printed label, borrowed from the sheet, from the job's section
  sheets (``sheet_scale``) or its views reissued full size (``twins``), or typed in;
  the walls come from line pairs only, with no filled wall hatch to confirm them (``check_walls``'s
  metrics) or from a grey fill on a PDF with no CAD layers (``walls.unlayered_wall_fills``); or a door's
  swing side was guessed. A printed scale the doors agree with stays Medium, with that said: doors catch a
  scale twice or half what it should be, not one a few per cent off.
* High: none of these. A scale measured on the view's own sheet (``sheet_scale``: level marks, travel
  distances) counts as confirmed, as does a printed label those sizes confirm.

``wall_checks`` measures a finished scene: whether the walls are one closed solid and how the area
they stand on (a 10 cm slab at the floor, intersected with Manifold) compares with the 2D walls.
"""
import statistics
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# a door's clear width, as the built plans measure them (2026-12-22, learning/45): 915 mm on UHN's (1:20-1:100),
# a median of 1.21-1.49 m on HPHA's hospital floors (bed doors, pairs). A scale twice what it should be makes
# those 1.83-2.98 m, half makes them 0.46-0.74 m: outside this band
DOOR_MEDIAN_MM = (780.0, 1800.0)
DOOR_CHECK_MIN = 5

# standard door leaves in inches: singles 24-48" by 2", pairs of them. HPHA's doors at x0.742 of the printed
# scale are 81-100 % these (36", 42", 48" pairs); at the printed scale 0-5 %. UHN's (metric sheets, 915 mm doors)
# are 60-86 % at theirs, 14-25 % at x0.742 (2026-12-22, learning/48)
LEAF_IN = sorted({w for x in range(24, 50, 2) for w in (x, 2 * x)})
LEAF_TOL = 0.006
LEAF_LOW = 0.3   # below this share of standard leaves, the scale is wrong
LEAF_GOOD = 0.6  # at or above it, the doors are standard leaves at that scale

# a sheet's most common text below this size (``sheet_scale.sheet_text_pt``) is smaller than any drafting standard
# letters a full-size sheet: 1/16" lettering is about 6.3 pt, 3/32" 9.5 pt (HPHA's and VH's full-size sheets); the
# smallest on a full-size sheet in the jobs is 5.75 pt (HPHA's electrical sheets, true within 3.4 %); HPHA's
# 11 x 17 prints, 2.1 times reduced, 3.75 pt (2026-12-23, learning/49)
REDUCED_TEXT_PT = 5.0


def door_scale(widths_mm: Sequence[float], band: Tuple[float, float] = DOOR_MEDIAN_MM,
               min_doors: int = DOOR_CHECK_MIN) -> Optional[dict]:
    """Whether the doors' median width is a door's, at the scale used: ``{doors, median_mm, agrees}``; None
    with fewer than ``min_doors`` doors."""
    w = [float(x) for x in widths_mm if x]
    if len(w) < min_doors:
        return None
    m = statistics.median(w)
    return {"doors": len(w), "median_mm": round(m), "agrees": band[0] <= m <= band[1]}


def door_leaves(widths_mm: Sequence[float], tol: float = LEAF_TOL, min_doors: int = DOOR_CHECK_MIN) -> Optional[dict]:
    """How many doors are a standard leaf width (``LEAF_IN``, within ``tol``): ``{doors, standard}`` with
    ``standard`` the share; None with fewer than ``min_doors`` doors. A scale a few per cent off moves every door
    off the standard sizes, where the median-width check (``door_scale``) cannot tell."""
    w = [float(x) for x in widths_mm if x]
    if len(w) < min_doors:
        return None
    leaves = [x * 25.4 for x in LEAF_IN]
    ok = sum(1 for x in w if any(abs(x - L) <= tol * L for L in leaves))
    return {"doors": len(w), "standard": round(ok / len(w), 2)}


def grade_model(scale_source: str, metrics_ok: bool, walls_closed: Optional[bool],
                footprint_ratio: Optional[float], door_sources: Iterable[str] = (), fills: int = 0,
                door_widths_mm: Sequence[float] = (), unlayered: bool = False, imperial: bool = False,
                scale_factor: Optional[float] = None, sheet_text_pt: Optional[float] = None) -> dict:
    """``fills``: wall fills in the view (``check_walls``): with some drawn, unconfirmed walls are line pairs whose
    gaps spread as casework's do, not walls with no hatch at all (HPHA-06806 Levels 0-2).
    ``door_widths_mm``: the doors found, to check a printed scale nothing measured (``door_scale``).
    ``unlayered``: the walls are a grey fill found on a PDF without CAD layers (``walls.unlayered_wall_fills``).
    ``imperial``: the sheet prints feet and inches, so its doors are checked against standard leaf widths.
    ``scale_factor``: the scale used over the printed one, when ``sheet_scale`` changed it.
    ``sheet_text_pt``: the size most of the sheet's text is set in (``sheet_scale.sheet_text_pt``)."""
    hard: List[str] = []
    soft: List[str] = []
    s = scale_source or ""
    doors = door_scale(door_widths_mm)
    leaves = door_leaves(door_widths_mm) if imperial else None
    confirmed = s.startswith("measured") or "confirmed by the sheet" in s
    printed_only = s.startswith("printed") and "disagree" not in s and not confirmed
    if printed_only and leaves and leaves["standard"] < LEAF_LOW:
        hard.append(f"hardly any door is a standard door width at the printed scale ({100 * leaves['standard']:.0f}% "
                    f"of {leaves['doors']} doors are 24-48\" leaves or pairs of them)")
    if scale_factor and leaves and s.startswith(("measured", "job sections", "job reissues", "building grid")):
        at_printed = door_leaves([w / scale_factor for w in door_widths_mm])
        if at_printed and at_printed["standard"] >= LEAF_GOOD and at_printed["standard"] - leaves["standard"] >= 0.3:
            hard.append(f"the doors are standard widths at the printed scale ({100 * at_printed['standard']:.0f}%), "
                        f"not at this one ({100 * leaves['standard']:.0f}%)")
    if printed_only and sheet_text_pt is not None and sheet_text_pt < REDUCED_TEXT_PT:
        hard.append(f"the sheet's text is {sheet_text_pt:g} pt, smaller than any drafting standard prints it on a "
                    f"full-size sheet (3/32\" text is about 9.5 pt): a reduced print, so its printed scale does not hold")
    if printed_only and doors and not doors["agrees"]:
        hard.append(f"the door sizes disagree with the printed scale (median {doors['median_mm']} mm over "
                    f"{doors['doors']} doors; a door is 0.78-1.8 m)")
    # no semicolon: the coverage CSV joins reasons with "; "
    agree = (f", but the door sizes agree with it: median {doors['median_mm']} mm over {doors['doors']} doors"
             if printed_only and doors and doors["agrees"] else "")
    if "disagree" in s:
        hard.append("the view's own dimensions disagree with its printed scale")
    elif s.startswith("calibrated") or confirmed:
        pass
    elif s.startswith("job sections"):
        soft.append("scale from the job's section sheets (level marks on other sheets of its size), not measured on this one")
    elif s.startswith("building grid"):
        soft.append("scale from the building's grid on another floor (its grid lines fit only at this scale), not "
                    "measured on this sheet")
    elif s.startswith("job reissues"):
        soft.append("scale from the same views reissued full size (other sheets of the job), not measured on this one")
    elif s.startswith("printed") and "do not confirm" in s:
        soft.append(f"scale from the printed label only (the view's dimensions do not confirm it{agree})")
    elif s.startswith("printed"):
        soft.append(f"scale from the printed label only (no dimension in the view to measure{agree})")
    elif s.startswith("sheet dimensions"):
        soft.append("scale borrowed from dimensions elsewhere on the sheet")
    elif s.startswith("--"):
        soft.append(f"scale given by hand ({s})")
    else:
        soft.append("scale source unknown")
    if walls_closed is False:
        hard.append("the walls are not a closed solid")
    if footprint_ratio is not None and abs(footprint_ratio - 1.0) > 0.01:
        hard.append(f"the 3D walls stand on {100 * (footprint_ratio - 1):+.1f}% of the 2D walls' area")
    if unlayered:
        soft.append("walls from the sheet's grey wall fill (the PDF has no CAD layers to name them)")
    elif not metrics_ok:
        soft.append("line-pair walls not confirmed (their gaps spread as casework's do, a wall hatch on part only)"
                    if fills else "walls from line pairs only (no filled wall hatch to confirm them)")
    guessed = sum(1 for d in door_sources if d == "guess")
    if guessed:
        soft.append(f"{guessed} door swing side{'s' if guessed > 1 else ''} guessed (no leaf drawn)")
    grade = "Low" if hard else ("Medium" if soft else "High")
    return {"grade": grade, "reasons": hard + soft,
            "checks": {"walls_closed": walls_closed, "door_scale": doors, "door_leaves": leaves,
                       "footprint_ratio": None if footprint_ratio is None else round(footprint_ratio, 4)}}


def wall_checks(scene, area_m2: Optional[float]) -> Tuple[Optional[bool], Optional[float]]:
    """(walls closed, 3D footprint / 2D area) for a scene from ``export.extrude``; None when it
    cannot be measured (no walls, no area, or no ``manifold3d``)."""
    import trimesh

    if "walls" not in getattr(scene, "geometry", {}):
        return None, None
    walls = scene.geometry["walls"].copy()
    walls.merge_vertices()  # the glb keeps one set of vertices per face, for the colours
    # closed: every edge shared by an even number of faces. An open hole leaves an edge used once;
    # two closed bodies that touch along an edge (Manifold keeps them apart) share it four times,
    # which merging points would otherwise call "not watertight".
    _, uses = np.unique(walls.edges_sorted, axis=0, return_counts=True)
    closed = bool(len(uses)) and bool((uses % 2 == 0).all())
    if not area_m2:
        return closed, None
    try:
        import manifold3d  # noqa: F401
    except ImportError:
        return closed, None
    (x0, _, z0), (x1, _, z1) = walls.bounds
    slab = trimesh.creation.box(extents=(x1 - x0 + 2, 0.1, z1 - z0 + 2))
    slab.apply_translation(((x0 + x1) / 2, 0.05, (z0 + z1) / 2))
    try:
        cut = trimesh.boolean.intersection([walls, slab], engine="manifold", check_volume=False)
    except Exception:
        return closed, None
    return closed, cut.volume / 0.1 / area_m2
