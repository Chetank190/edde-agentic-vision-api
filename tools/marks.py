"""Marks and the verification view: numbered badges burned onto a tile.

Marks live in page fractions, so they stay put at any zoom. ``view_marks`` renders a tile
with every mark inside it boxed and badged (#1, #2, ... per label), which is what the model
looks at to find misses and wrong labels. Pillow's ``ImageDraw.text`` has no background
argument: a badge is a filled rectangle with the number drawn on top.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

from PIL import Image, ImageDraw

from page_source import Page
from tools.coords import global_to_local, intersects, normalize_box
from tools.tiling import Tile, _font, tile

PALETTE = [(0, 90, 255), (230, 30, 30), (0, 160, 60), (200, 0, 200), (255, 140, 0),
           (0, 170, 190), (120, 60, 20), (90, 90, 90)]


@dataclass
class Mark:
    id: int
    label: str
    box: List[float]  # page fractions
    source: str = "model"  # model | candidate | label
    note: str = ""


@dataclass
class MarkSet:
    marks: List[Mark] = field(default_factory=list)
    _next: int = 1

    def add(self, label: str, box: Sequence[float], source: str = "model", note: str = "") -> Mark:
        m = Mark(id=self._next, label=label.strip(), box=normalize_box(box), source=source, note=note)
        self._next += 1
        self.marks.append(m)
        return m

    def remove(self, ids: Sequence[int]) -> int:
        before = len(self.marks)
        drop = set(int(i) for i in ids)
        self.marks = [m for m in self.marks if m.id not in drop]
        return before - len(self.marks)

    def relabel(self, mark_id: int, label: str) -> bool:
        for m in self.marks:
            if m.id == int(mark_id):
                m.label = label.strip()
                return True
        return False

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for m in self.marks:
            out[m.label] = out.get(m.label, 0) + 1
        return out

    def by_label(self) -> Dict[str, List[Mark]]:
        out: Dict[str, List[Mark]] = {}
        for m in self.marks:
            out.setdefault(m.label, []).append(m)
        return out

    def to_json(self) -> str:
        return json.dumps([asdict(m) for m in self.marks])


def render_marks(tile_obj: Tile, marks: Sequence[Mark], labels_order: Optional[List[str]] = None
                 ) -> Image.Image:
    """Draw boxes and badges for the marks that fall in the tile."""
    img = tile_obj.image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    labels = labels_order or sorted({m.label for m in marks})
    color_of = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(labels)}
    seq: Dict[str, int] = {}
    font = _font(max(12, min(W, H) // 60))
    for m in sorted(marks, key=lambda m: m.id):
        seq[m.label] = seq.get(m.label, 0) + 1
        if not intersects(m.box, tile_obj.region):
            continue
        lx0, ly0, lx1, ly1 = global_to_local(m.box, tile_obj.region)
        box = [lx0 * W / 1000, ly0 * H / 1000, lx1 * W / 1000, ly1 * H / 1000]
        color = color_of.get(m.label, PALETTE[0])
        draw.rectangle(box, outline=color, width=max(2, W // 600))
        # an empty label badges the bare id (candidate overlays)
        text = f"{m.label}#{seq[m.label]} ({m.id})" if m.label else str(m.id)
        tb = draw.textbbox((0, 0), text, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        bx, by = box[0], max(0, box[1] - th - 6)
        draw.rectangle([bx, by, bx + tw + 6, by + th + 6], fill=color)
        draw.text((bx + 3, by + 3 - tb[1]), text, fill=(255, 255, 255), font=font)
    return img


def view_marks(page: Page, marks: MarkSet, region: Sequence[float] = (0, 0, 1, 1),
               max_px: int = 2000) -> Tile:
    t = tile(page, region, max_px=max_px)
    labels = sorted({m.label for m in marks.marks})
    img = render_marks(t, marks.marks, labels)
    return Tile(image=img, region=t.region, dpi=t.dpi, scale=t.scale)
