"""One page of a drawing, PDF or raster, behind one interface.

Coordinates:
- **view space** is what a person (and the model) sees: the rendered page, rotation
  applied. PDF: points of ``page.rect``; raster: pixels.
- **fractions** are view space divided by the view size, ``[x0, y0, x1, y1]`` in 0..1.
  Every tool takes and returns fractions, so a box means the same thing at any zoom.
- PDF text and vector paths come from PyMuPDF in *unrotated* page space; use
  ``to_view`` / ``to_pdf`` to convert (``page.rotation_matrix`` and its inverse).
"""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import fitz  # PyMuPDF
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

RASTER_EXTS = (".tif", ".tiff", ".jpg", ".jpeg", ".png")
Box = Sequence[float]


@dataclass
class Page:
    path: str
    page_number: int
    kind: str  # "pdf" | "raster"
    width: float  # view space (points for PDF, pixels for raster)
    height: float
    rotation: int = 0
    word_count: int = 0
    layer_names: List[str] = field(default_factory=list)
    doc: Optional[fitz.Document] = None
    image: Optional[Image.Image] = None

    @property
    def has_text(self) -> bool:
        return self.word_count >= 30

    @property
    def has_layers(self) -> bool:
        return bool(self.layer_names)

    @property
    def pdf_page(self) -> fitz.Page:
        if self.doc is None:
            raise ValueError("not a PDF page")
        # Loading parses the page again: ~8 ms on a sheet with 215,000 paths, paid on every
        # coordinate conversion (to_view / to_pdf). One page object while the document is open.
        cached = self.__dict__.get("_pdf_page")
        if cached is None or cached.parent is None:
            cached = self.doc[self.page_number]
            self.__dict__["_pdf_page"] = cached
        return cached

    # -- coordinates -----------------------------------------------------------
    def frac_to_view(self, box: Box) -> Tuple[float, float, float, float]:
        x0, y0, x1, y1 = box
        return (x0 * self.width, y0 * self.height, x1 * self.width, y1 * self.height)

    def view_to_frac(self, box: Box) -> Tuple[float, float, float, float]:
        x0, y0, x1, y1 = box
        return (x0 / self.width, y0 / self.height, x1 / self.width, y1 / self.height)

    def to_view(self, rect_or_point):
        """Unrotated PDF coordinates (``fitz.Rect`` / ``fitz.Point``) -> view space."""
        if self.kind != "pdf":
            return rect_or_point
        return rect_or_point * self.pdf_page.rotation_matrix

    def to_pdf(self, rect_or_point):
        """View space -> unrotated PDF coordinates."""
        if self.kind != "pdf":
            return rect_or_point
        return rect_or_point * self.pdf_page.derotation_matrix

    def describe(self) -> dict:
        return {
            "file": os.path.basename(self.path),
            "page": self.page_number,
            "kind": self.kind,
            "width": round(self.width, 1),
            "height": round(self.height, 1),
            "units": "pt" if self.kind == "pdf" else "px",
            "rotation": self.rotation,
            "words": self.word_count,
            "has_text": self.has_text,
            "layers": len(self.layer_names),
        }

    def close(self) -> None:
        if self.doc is not None:
            self.doc.close()
            self.doc = None
        if self.image is not None:
            self.image.close()
            self.image = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def layer_names(doc: fitz.Document) -> List[str]:
    """Optional-content group names; empty for a flattened PDF."""
    try:
        return [cfg["text"] for cfg in doc.layer_ui_configs() if cfg.get("type") != "label"]
    except Exception:
        return []


def open_page(path: str, page_number: int = 0) -> Page:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        doc = fitz.open(path)
        if not 0 <= page_number < len(doc):
            doc.close()
            raise ValueError(f"{path}: page {page_number} out of range ({len(doc)} pages)")
        page = doc[page_number]
        return Page(
            path=path,
            page_number=page_number,
            kind="pdf",
            width=page.rect.width,
            height=page.rect.height,
            rotation=page.rotation,
            word_count=len(page.get_text("words")),
            layer_names=layer_names(doc),
            doc=doc,
        )
    if ext in RASTER_EXTS:
        img = Image.open(path)
        if page_number:
            img.seek(page_number)
        img = img.convert("RGB")
        return Page(path=path, page_number=page_number, kind="raster",
                    width=img.width, height=img.height, image=img)
    raise ValueError(f"unsupported file type: {path}")
