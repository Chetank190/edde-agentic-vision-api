"""A sheet's legend: which line style means what.

A legend is a heading ("LEGEND", "LIFE SAFETY LEGEND") with rows under it, each a short sample of a
line style beside its label: HPHA-06806 draws "1 HR FRR" as a thick blue line on A-DETAIL LINE,
"TRAVEL DISTANCE" as a thin blue line on A-HIDDEN. Rows are read in view space (as the sheet is
read, page rotation applied); a style is the sample's layer, colour and line width, enough to find
the same lines in a plan view.
"""
import collections
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import fitz

HEADING = re.compile(r"^\s*(?:[A-Z][A-Z ]{0,30}\s)?LEGEND\s*:?\s*$", re.I)
NOT_SYMBOL_LAYERS = re.compile(r"BORDER|VIEWPORT|TTLB|NPLT", re.I)


@dataclass
class LegendRow:
    label: str
    layer: str
    color: Tuple[float, ...]
    width: float
    sample: Tuple[float, float, float, float]  # the sample's box, in unrotated points

    def matches(self, drawing, width_tol: float = 0.15) -> bool:
        """``drawing`` (a get_drawings() item) is drawn in this row's style."""
        return ((drawing.get("layer") or "") == self.layer and _color(drawing) == self.color
                and abs((drawing.get("width") or 0.0) - self.width) <= width_tol * max(self.width, 0.1))


def _color(drawing) -> Tuple[float, ...]:
    return tuple(round(float(c), 2) for c in (drawing.get("color") or ()))


def _text_lines(pdf_page):
    """(text, unrotated rect) of every text line on the page."""
    out = []
    for block in pdf_page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            text = " ".join(s["text"] for s in line["spans"]).strip()
            if text:
                out.append((text, fitz.Rect(line["bbox"])))
    return out


def read_legend(page, drawings: Optional[list] = None, max_rows: int = 40) -> List[LegendRow]:
    """Every legend row on the page whose symbol is a stroked line style, in reading order.

    Rows are the text lines below a heading, left-aligned with each other, until a gap of more than
    three row heights; a row's symbol is the stroked drawing (most of them, when the sample is drawn
    dashed as separate pieces) on the row's line and to the left of its label, within ten text
    heights. White strokes (text masks) and sheet furniture (border, viewport) are not symbols."""
    pp = page.pdf_page
    rot = pp.rotation_matrix
    lines = [(t, r, r * rot) for t, r in _text_lines(pp)]
    drawings = pp.get_drawings() if drawings is None else drawings
    strokes = []
    for d in drawings:
        if d.get("color") is None or _color(d) == (1.0, 1.0, 1.0) or NOT_SYMBOL_LAYERS.search(d.get("layer") or ""):
            continue
        strokes.append((d, fitz.Rect(d["rect"]) * rot))
    rows: List[LegendRow] = []
    for text, _, head in lines:
        if not HEADING.match(text):
            continue
        below = sorted(((t, r, v) for t, r, v in lines
                        if v.y0 >= head.y1 - 1 and head.x0 - 60 <= v.x0 <= head.x1 + 200 and v.y0 <= head.y1 + 600),
                       key=lambda x: x[2].y0)
        last_y = head.y1
        for t, r, v in below[:max_rows]:
            h = max(v.height, 1.0)
            if v.y0 - last_y > 3 * h:
                break
            last_y = v.y1
            band0, band1 = v.y0 - 0.3 * h, v.y1 + 0.3 * h
            cands = [(d, s) for d, s in strokes
                     if band0 <= (s.y0 + s.y1) / 2 <= band1 and s.x1 <= v.x0 + 1 and s.x0 >= v.x0 - 10 * h
                     and s.width <= 10 * h]
            if not cands:
                continue
            styles = collections.Counter(((d.get("layer") or ""), _color(d), round(d.get("width") or 0.0, 2)) for d, _ in cands)
            (layer, color, width), _ = styles.most_common(1)[0]
            mine = [fitz.Rect(d["rect"]) for d, _ in cands
                    if ((d.get("layer") or ""), _color(d), round(d.get("width") or 0.0, 2)) == (layer, color, width)]
            # by hand: a straight sample line has an empty rect, which a Rect union may drop
            box = (min(m.x0 for m in mine), min(m.y0 for m in mine), max(m.x1 for m in mine), max(m.y1 for m in mine))
            rows.append(LegendRow(label=t, layer=layer, color=color, width=width, sample=box))
    return rows
