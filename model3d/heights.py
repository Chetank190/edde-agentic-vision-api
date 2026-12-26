"""Real heights from a sheet's own text: ceiling heights from the ceiling plans, door heights from a
door schedule. Code only, no AI: the AI height readings were unreliable (learning/36, 2026-12-18).

Ceiling tags are read inside ceiling-plan views only, and only when the text says it is a height:
``2440 AFF``, ``CLG 2700``, ``CH=2600``, ``8'-0" A.F.F.``, or a bare value on a ceiling layer
(``A-CLNG-IDEN``, ``A-CLG-HGHT``). A bare ``2440`` or ``8'-0"`` elsewhere is a dimension. Values
outside 2.1-6.0 m are not ceilings (``1200MM AFF`` is a receptacle). The most common tag wins.

A door schedule is a ``DOOR SCHEDULE`` title with a ``HEIGHT`` / ``HT`` header below it; the values
in that column (mm, or feet and inches) between 1.8 and 3.0 m are door heights; the most common
one wins, and it needs at least two.

``sheet_heights`` gives the values with where they came from; ``None`` when the sheet does not say.
"""
import collections
import re
from typing import Optional, Sequence

import fitz

from model3d.ftin import QUOTES, inches

CEILING_LAYERS = re.compile(r"CLNG|CLG|CEIL|RCP", re.I)
DIM_LAYERS = re.compile(r"DIM", re.I)
AFF = r"(?:\s*(?:MM)?\s*A\.?\s?F\.?\s?F\.?)"
PREFIX = r"(?:(?:CLG|CEILING|C\.?H\.?|CH)\s*(?:HT\.?|HEIGHT)?\s*[@:=]?\s*)"
METRIC = re.compile(rf"^(?P<pre>{PREFIX})?\+?(?P<mm>\d{{4}})\s*(?:MM)?(?P<aff>{AFF})?$", re.I)
IMPERIAL = re.compile(rf"""^(?P<pre>{PREFIX})?(?P<ft>\d{{1,2}})\s*'\s*-?\s*(?P<inch>\d{{1,4}})(?:\s+(?P<n>\d{{1,2}})/(?P<d>\d{{1,2}}))?\s*"(?P<aff>{AFF})?$""", re.I)


def _feet_m(ft: str, inch: str, n: Optional[str], d: Optional[str]) -> Optional[float]:
    """Metres for printed feet, inches and a fraction (model3d/ftin.py); None when they are no reading."""
    total = inches(ft, inch, n, d)
    return None if total is None else total * 0.0254


def ceiling_tag_m(text: str, layer: str = "") -> Optional[float]:
    """Metres for a ceiling-height tag, or None when the text is not one."""
    if DIM_LAYERS.search(layer or ""):
        return None
    t = " ".join(text.translate(QUOTES).split())
    on_layer = bool(CEILING_LAYERS.search(layer or ""))
    m = METRIC.match(t)
    if m:
        value = int(m.group("mm")) / 1000
    else:
        m = IMPERIAL.match(t)
        if not m:
            return None
        value = _feet_m(m.group("ft"), m.group("inch"), m.group("n"), m.group("d"))
        if value is None:
            return None
    if not (on_layer or m.group("pre") or m.group("aff")):
        return None
    return value if 2.1 <= value <= 6.0 else None


def door_height_m(text: str) -> Optional[float]:
    t = " ".join(text.translate(QUOTES).split())
    if re.fullmatch(r"\d{4}", t):
        value = int(t) / 1000
    else:
        m = re.fullmatch(r"""(\d)\s*'\s*-?\s*(\d{1,4})(?:\s+(\d{1,2})/(\d{1,2}))?\s*"?""", t)
        if m:
            value = _feet_m(m.group(1), m.group(2), m.group(3), m.group(4))
            if value is None:
                return None
        elif re.fullmatch(r'\d{2}"', t):
            value = int(t[:-1]) * 0.0254
        else:
            return None
    return value if 1.8 <= value <= 3.0 else None


def _spans(page):
    """(text, rect in view points, layer) for each text span."""
    out = []
    for span in page.pdf_page.get_texttrace():
        text = "".join(chr(c[0]) for c in span["chars"]).strip()
        if text:
            out.append((text, page.to_view(fitz.Rect(span["bbox"])), span.get("layer") or ""))
    return out


def _mode(values):
    c = collections.Counter(round(v, 3) for v in values)
    best, n = c.most_common(1)[0]
    return best, n


def sheet_heights(page, views: Sequence = ()) -> dict:
    spans = _spans(page)
    out = {"ceiling_m": None, "ceiling_tags": 0, "ceiling_source": "no ceiling-height tags in a ceiling plan",
           "door_m": None, "door_source": "no door schedule with a height column"}
    # ceiling tags inside the ceiling plans
    regions = []
    for v in views:
        if getattr(v, "kind", "") == "ceiling_plan" and v.region:
            regions.append(fitz.Rect(*page.frac_to_view(v.region)))
    tags = []
    for text, r, layer in spans:
        centre = fitz.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if any(reg.contains(centre) for reg in regions):
            value = ceiling_tag_m(text, layer)
            if value is not None:
                tags.append(value)
    if tags:
        best, n = _mode(tags)
        out.update(ceiling_m=best, ceiling_tags=len(tags),
                   ceiling_source=f"ceiling plan: {n} of {len(tags)} ceiling tags read {best:.3f} m")
    # the door schedule's height column
    for text, title, _ in spans:
        if not re.search(r"\bDOOR\b.*\bSCHEDULE\b", text, re.I):
            continue
        heads = [(t, r) for t, r, _ in spans if re.fullmatch(r"HEIGHT|HT\.?|HGT\.?", t, re.I)
                 and 0 < r.y0 - title.y1 <= 120 and title.x0 - 50 <= r.x0 <= title.x0 + 1200]
        for _, head in heads:
            cx, w = (head.x0 + head.x1) / 2, max(head.width, 10)
            col = [door_height_m(t) for t, r, _ in spans
                   if abs((r.x0 + r.x1) / 2 - cx) <= w and 0 < r.y0 - head.y1 <= 1500]
            col = [v for v in col if v is not None]
            if len(col) >= 2:
                best, n = _mode(col)
                out.update(door_m=best, door_source=f"door schedule: {n} of {len(col)} doors {best:.3f} m high")
                return out
    return out
