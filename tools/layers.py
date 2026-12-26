"""Layer isolation: hide CAD layers before the model looks.

Two cases, both seen in the UHN test set:
- PDFs with optional content groups (OCGs; UHN-000025/26 have 85 and 168): switch groups
  off through the layer UI configs and render. PyMuPDF has no ``set_ocg``.
- PDFs whose paths carry a layer *name* (marked content) but no OCGs (UHN-000015/18/19):
  nothing to switch, so ``redraw`` paints only the kept paths onto a blank page.
Flattened PDFs and scans have neither; the tools say so instead of pretending.
"""

import re
from contextlib import contextmanager
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import fitz
from PIL import Image

from page_source import Page


def _matcher(patterns: Sequence[str]) -> Callable[[str], bool]:
    regs = [re.compile(p, re.I) for p in patterns if p]
    return lambda name: any(r.search(name or "") for r in regs)


def ocg_names(page: Page) -> Dict[int, str]:
    """``{xref: name}`` of the optional content groups (empty when there are none)."""
    if page.kind != "pdf":
        return {}
    return {xref: info.get("name", "") for xref, info in page.doc.get_ocgs().items()}


def path_layer_counts(page: Page) -> Dict[str, int]:
    """How many vector paths each layer name carries (marked content or OCG)."""
    if page.kind != "pdf":
        return {}
    counts: Dict[str, int] = {}
    for path in page.pdf_page.get_drawings():
        name = path.get("layer") or ""
        counts[name] = counts.get(name, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def list_layers(page: Page) -> dict:
    """What can be hidden on this page, and how."""
    if page.kind != "pdf":
        return {"mode": "none", "reason": "raster image: no layers", "layers": []}
    ocgs = ocg_names(page)
    counts = path_layer_counts(page)
    if ocgs:
        names = sorted(set(ocgs.values()))
        return {"mode": "ocg", "layers": [{"name": n, "paths": counts.get(n, 0)} for n in names]}
    named = {k: v for k, v in counts.items() if k}
    if named:
        return {"mode": "redraw", "layers": [{"name": k, "paths": v} for k, v in named.items()]}
    return {"mode": "none", "reason": "flattened PDF: no layer names", "layers": []}


@contextmanager
def layers_hidden(page: Page, patterns: Sequence[str]):
    """Switch off every OCG whose name matches one of ``patterns`` (regex), then restore.

    Uses the layer UI configs (``set_layer_ui_config``): on PyMuPDF 1.24
    ``set_layer(-1, off=[xref])`` keeps the group in the "on" list and the render is unchanged.
    """
    match = _matcher(patterns)
    configs = page.doc.layer_ui_configs() if page.kind == "pdf" else []
    targets = [c for c in configs if c.get("type") != "label" and match(c.get("text", ""))]
    if not targets:
        yield []
        return
    for c in targets:
        page.doc.set_layer_ui_config(c["number"], fitz.PDF_OC_OFF)
    try:
        yield [c["text"] for c in targets]
    finally:
        for c in targets:
            page.doc.set_layer_ui_config(c["number"], fitz.PDF_OC_ON if c.get("on") else fitz.PDF_OC_OFF)


def iter_paths(page: Page, keep: Optional[Callable[[dict], bool]] = None) -> Iterable[dict]:
    for path in page.pdf_page.get_drawings():
        if keep is None or keep(path):
            yield path


def redraw(page: Page, keep_layers: Optional[Sequence[str]] = None,
           hide_layers: Optional[Sequence[str]] = None,
           keep: Optional[Callable[[dict], bool]] = None) -> fitz.Document:
    """A new one-page PDF holding only the kept vector paths, same size and rotation.

    Text is not copied (it is not a path). Use for marked-content layers, or to show
    exactly the linework a geometry step used.
    """
    keep_m = _matcher(keep_layers) if keep_layers else None
    hide_m = _matcher(hide_layers) if hide_layers else None

    def wanted(path):
        name = path.get("layer") or ""
        if keep_m and not keep_m(name):
            return False
        if hide_m and hide_m(name):
            return False
        return keep(path) if keep else True

    src = page.pdf_page
    out = fitz.open()
    dst = out.new_page(width=src.mediabox.width, height=src.mediabox.height)
    shape = dst.new_shape()
    for path in iter_paths(page, wanted):
        for item in path["items"]:
            kind = item[0]
            if kind == "l":
                shape.draw_line(item[1], item[2])
            elif kind == "re":
                shape.draw_rect(item[1])
            elif kind == "qu":
                shape.draw_quad(item[1])
            elif kind == "c":
                shape.draw_bezier(item[1], item[2], item[3], item[4])
        shape.finish(
            color=path.get("color"),
            fill=path.get("fill"),
            width=path.get("width") or 0.5,
            closePath=bool(path.get("closePath")),
            even_odd=bool(path.get("even_odd")),
            fill_opacity=path.get("fill_opacity") or 1,
            stroke_opacity=path.get("stroke_opacity") or 1,
        )
    shape.commit()
    if src.rotation:
        dst.set_rotation(src.rotation)
    return out


def render_without(page: Page, hide_patterns: Sequence[str], region=(0, 0, 1, 1),
                   max_px: int = 2000) -> Image.Image:
    """Render ``region`` with matching layers hidden, by OCG or by redraw."""
    from tools.tiling import tile
    from page_source import Page as _Page

    info = list_layers(page)
    if info["mode"] == "ocg":
        return tile(page, region, max_px=max_px, hidden_layers=hide_patterns).image
    if info["mode"] == "redraw":
        doc = redraw(page, hide_layers=hide_patterns)
        tmp = _Page(path=page.path, page_number=0, kind="pdf", width=doc[0].rect.width,
                    height=doc[0].rect.height, rotation=doc[0].rotation, doc=doc)
        try:
            return tile(tmp, region, max_px=max_px).image
        finally:
            doc.close()
    return tile(page, region, max_px=max_px).image


def matching(names: Iterable[str], patterns: Sequence[str]) -> List[str]:
    m = _matcher(patterns)
    return [n for n in names if m(n)]
