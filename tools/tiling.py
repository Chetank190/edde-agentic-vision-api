"""Dynamic tiling: render a region of a page at the highest resolution that fits a pixel budget.

The model downsamples every image it gets, so a whole 36x48 in sheet is unreadable. A tile
is a small region rendered sharp: DPI is chosen so the long side stays <= ``max_px``, and
never above ``max_dpi``. ``clip`` in ``get_pixmap`` is in view (rotated) space, which is
what the fractions describe (checked on a rotation-270 UHN sheet).
"""

import io
import base64
from dataclasses import dataclass
from typing import Optional, Sequence

import fitz
from PIL import Image

from page_source import Page
from tools.coords import normalize_box


@dataclass
class Tile:
    image: Image.Image
    region: list  # page fractions [x0, y0, x1, y1]
    dpi: Optional[float]  # PDF only
    scale: float  # output pixels per view unit

    @property
    def size(self):
        return self.image.size

    def to_png_bytes(self) -> bytes:
        buf = io.BytesIO()
        self.image.save(buf, format="PNG", optimize=True)
        return buf.getvalue()

    def to_data_url(self, fmt: str = "PNG") -> str:
        buf = io.BytesIO()
        if fmt.upper() == "JPEG":
            self.image.convert("RGB").save(buf, format="JPEG", quality=90)
            mime = "image/jpeg"
        else:
            self.image.save(buf, format="PNG", optimize=True)
            mime = "image/png"
        return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def tile(page: Page, region: Sequence[float] = (0, 0, 1, 1), max_px: int = 2000,
         max_dpi: float = 300.0, hidden_layers: Optional[Sequence[str]] = None) -> Tile:
    """Render ``region`` (page fractions) with its long side <= ``max_px``.

    ``hidden_layers``: layer-name patterns to switch off for this render (PDF with
    optional content only; see ``tools.layers``).
    """
    region = [min(max(v, 0.0), 1.0) for v in normalize_box(region)]
    if region[2] - region[0] <= 0 or region[3] - region[1] <= 0:
        raise ValueError(f"empty region {region}")
    x0, y0, x1, y1 = page.frac_to_view(region)
    w, h = x1 - x0, y1 - y0

    if page.kind == "pdf":
        dpi = min(max_dpi, max_px * 72.0 / max(w, h))
        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)  # get_pixmap(dpi=) wants an int
        clip = fitz.Rect(x0, y0, x1, y1)
        if hidden_layers:
            from tools.layers import layers_hidden

            with layers_hidden(page, hidden_layers):
                pix = page.doc[page.page_number].get_pixmap(matrix=matrix, clip=clip, alpha=False)
        else:
            pix = page.pdf_page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        return Tile(image=img, region=region, dpi=dpi, scale=dpi / 72.0)

    crop = page.image.crop((int(x0), int(y0), int(round(x1)), int(round(y1))))
    scale = min(1.0, max_px / max(crop.width, crop.height))
    if scale < 1.0:
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))),
                           Image.LANCZOS)
    return Tile(image=crop, region=region, dpi=None, scale=scale)


def overview(page: Page, max_px: int = 1600, grid: int = 10) -> Tile:
    """The whole page with a labelled grid (A..J across, 1..10 down) so the model can say
    where to look without guessing coordinates."""
    from PIL import ImageDraw

    t = tile(page, (0, 0, 1, 1), max_px=max_px)
    img = t.image.copy()
    draw = ImageDraw.Draw(img)
    W, H = img.size
    font = _font(max(12, W // 80))
    for i in range(1, grid):
        x, y = W * i / grid, H * i / grid
        draw.line([(x, 0), (x, H)], fill=(255, 0, 255), width=1)
        draw.line([(0, y), (W, y)], fill=(255, 0, 255), width=1)
    for c in range(grid):
        draw.text((W * (c + 0.5) / grid, 2), chr(ord("A") + c), fill=(255, 0, 255), font=font)
    for r in range(grid):
        draw.text((2, H * (r + 0.5) / grid), str(r + 1), fill=(255, 0, 255), font=font)
    return Tile(image=img, region=t.region, dpi=t.dpi, scale=t.scale)


def _font(size: int):
    from PIL import ImageFont

    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()
