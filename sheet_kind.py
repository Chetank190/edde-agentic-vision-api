"""Classify a drawing page so extract / 3D can route without guessing.

Kinds (primary, mutually exclusive):
- ``raster`` — TIFF/JPEG/PNG (no PDF text layer possible)
- ``scan`` — PDF with too few text words to treat as searchable (``Page.has_text`` is false)
- ``searchable`` — PDF with a usable text layer (``word_count >= 30``)

Orthogonal flags (not exclusive of the primary kind):
- ``has_vectors`` — PDF has path drawings (CAD / vector content)
- ``has_layers`` — optional-content groups present
- ``vector_plan`` — PDF with vectors (eligible for the 2D→3D wall path)

``route`` is the extract cascade hint: ``cheap_first`` for searchable text layers,
``full_agent`` for scans and rasters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

from page_source import Page

# Same floor as Page.has_text
TEXT_WORD_FLOOR = 30


@dataclass(frozen=True)
class SheetKind:
    kind: str  # searchable | scan | raster
    has_text: bool
    has_vectors: bool
    has_layers: bool
    word_count: int
    drawing_count: int
    route: str  # cheap_first | full_agent
    vector_plan: bool

    def summary(self) -> dict:
        return asdict(self)


def _drawing_count(page: Page) -> int:
    if page.kind != "pdf":
        return 0
    try:
        return len(page.pdf_page.get_drawings())
    except Exception:
        return 0


def classify_page(page: Page) -> SheetKind:
    """Inspect an open ``Page`` and return its kind + extract route."""
    words = int(page.word_count or 0)
    drawings = _drawing_count(page)
    has_vectors = drawings > 0
    has_layers = bool(page.has_layers)
    if page.kind == "raster":
        return SheetKind(
            kind="raster",
            has_text=False,
            has_vectors=False,
            has_layers=False,
            word_count=words,
            drawing_count=0,
            route="full_agent",
            vector_plan=False,
        )
    has_text = words >= TEXT_WORD_FLOOR
    if has_text:
        return SheetKind(
            kind="searchable",
            has_text=True,
            has_vectors=has_vectors,
            has_layers=has_layers,
            word_count=words,
            drawing_count=drawings,
            route="cheap_first",
            vector_plan=has_vectors,
        )
    return SheetKind(
        kind="scan",
        has_text=False,
        has_vectors=has_vectors,
        has_layers=has_layers,
        word_count=words,
        drawing_count=drawings,
        route="full_agent",
        vector_plan=has_vectors,
    )


def classify_path(path: str, page_number: int = 0) -> SheetKind:
    """Open a file, classify page 0 (or ``page_number``), close it."""
    from page_source import open_page

    with open_page(path, page_number) as page:
        return classify_page(page)


def kind_from_label_role(role: Optional[str]) -> Optional[str]:
    """Map a manifest / label ``role`` to a primary kind when no page is open yet."""
    role = (role or "").strip().lower()
    if role in ("text_layer", "searchable", "text"):
        return "searchable"
    if role in ("scan", "image_only", "raster", "non_searchable", "non-searchable"):
        return "scan" if role != "raster" else "raster"
    return None
