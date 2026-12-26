"""Each drawing's text lines in edde-api's OCR table layout: the ``ocr_data`` documents queued for baseline-cad-api,
and ``<Folder>_box.xlsx`` (``GET /batches/{id}/download/box``). Made with no new Azure call (learning/51):

- a sheet with a text layer (vector PDFs): the PDF's own lines, read locally (PyMuPDF), in inches as the page is
  shown, confidence 1.0 (the text is the PDF's, not a reading of it);
- a scan: the lines Document Intelligence returned when this run's Buildings pass or summary check already sent
  the page (``save_docintel_lines`` keeps them beside the cached text); a scan read before they were kept has
  its cached text, line by line, with no boxes (``N/A``, as edde-api's ``format_polygon`` for a missing polygon);
  a scan never sent has none.

edde-api's layout (utils.analyze_read + clean_group): one row per line, ``Line_Number`` the line's 0-based index on
the page, ``Word_Content`` its words joined by a space, ``avg_word_confidence`` their mean, a line whose mean is
0.40 or less dropped.
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Tuple

from extract import classification as cls_mod

COLUMNS = ["Image_Name", "path", "Image_Directory", "Line_Boundary", "Line_Number", "Word_Content",
           "avg_word_confidence"]
MIN_CONFIDENCE = 0.40  # edde-api's clean_group(df, 0.40): a line whose words average this or less is dropped
NO_BOX = "N/A"  # edde-api's format_polygon for a line with no polygon
LINES_SUFFIX = ".lines.json"


def _num(v: float) -> float:
    r = round(float(v), 4)
    return int(r) if r == int(r) and isinstance(v, int) else r


def boundary(points) -> str:
    """``[x, y], [x, y], …`` (edde-api's format_polygon), 4 decimals."""
    pts = [(p.x, p.y) if hasattr(p, "x") else (p[0], p[1]) for p in (points or [])]
    if not pts:
        return NO_BOX
    return ", ".join(f"[{_num(x)}, {_num(y)}]" for x, y in pts)


def text_layer_lines(page) -> List[dict]:
    """A PyMuPDF page's text lines, as it is shown (its rotation applied), in inches."""
    import fitz

    m = page.rotation_matrix
    out: List[dict] = []
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            text = " ".join(" ".join(s.get("text", "") for s in line.get("spans", [])).split())
            if not text:
                continue
            x0, y0, x1, y1 = line["bbox"]
            corners = [fitz.Point(x0, y0) * m, fitz.Point(x1, y0) * m, fitz.Point(x1, y1) * m, fitz.Point(x0, y1) * m]
            out.append({"n": len(out), "text": text, "confidence": 1.0,
                        "boundary": boundary([(p.x / 72.0, p.y / 72.0) for p in corners])})
    return out


def docintel_lines(legacy) -> dict:
    """The first page's lines of a Document Intelligence result (azure_analyze's legacy shape), by edde-api's rule."""
    pages = getattr(legacy, "pages", None) or []
    if not pages:
        return {"unit": None, "width": None, "height": None, "lines": []}
    page = pages[0]
    lines = []
    for n, line in enumerate(getattr(page, "lines", None) or []):
        words = [w for w in (line.get_words() or []) if getattr(w, "content", None) is not None]
        confs = [float(w.confidence) for w in words if getattr(w, "confidence", None) is not None]
        if not words or not confs:
            continue
        mean = sum(confs) / len(confs)
        if mean <= MIN_CONFIDENCE:
            continue
        lines.append({"n": n, "text": " ".join(str(w.content) for w in words), "confidence": mean,
                      "boundary": boundary(getattr(line, "polygon", None))})
    return {"unit": getattr(page, "unit", None), "width": getattr(page, "width", None),
            "height": getattr(page, "height", None), "lines": lines}


def _lines_file(path: str) -> Optional[str]:
    text_file = cls_mod._docintel_content_file(path)
    return text_file[: -len(".txt")] + LINES_SUFFIX if text_file else None


def save_docintel_lines(path: str, legacy) -> Optional[str]:
    """Keep a Document Intelligence result's lines beside its cached text (by the file's content). Called where the
    page was sent anyway (classification._docintel_call): no call of its own."""
    target = _lines_file(path)
    if not target:
        return None
    os.makedirs(os.path.dirname(target), exist_ok=True)
    tmp = target + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(docintel_lines(legacy), fh, ensure_ascii=False)
    os.replace(tmp, target)
    return target


def _kept_lines(path: str) -> Optional[dict]:
    target = _lines_file(path)
    if target and os.path.isfile(target):
        try:
            with open(target, encoding="utf-8") as fh:
                return json.load(fh)
        except ValueError:
            return None
    return None


def _kept_text(path: str) -> str:
    cached = cls_mod._docintel_cached_file(path)
    if cached and os.path.isfile(cached):
        with open(cached, encoding="utf-8") as fh:
            return fh.read()
    return ""


def _rows(path: str, lines: List[dict]) -> List[dict]:
    name, folder = os.path.basename(path), os.path.dirname(path)
    return [dict(zip(COLUMNS, (name, path, folder, ln["boundary"], ln["n"], ln["text"], ln["confidence"])))
            for ln in lines]


def table(path: str, page_no: int = 0) -> Tuple[List[dict], Dict]:
    """``(rows, meta)``: the drawing's lines in edde-api's OCR columns, and where they came from (``text_source``:
    pdf_text_layer, document_intelligence, document_intelligence_text or none; ``unit``: inch or pixel)."""
    if path.lower().endswith(".pdf"):
        import fitz

        with fitz.open(path) as doc:
            page = doc[min(max(int(page_no or 0), 0), doc.page_count - 1)]
            lines = text_layer_lines(page)
            if lines:
                w, h = page.rect.width / 72.0, page.rect.height / 72.0
                return _rows(path, lines), {"text_source": "pdf_text_layer", "unit": "inch",
                                            "page_width": round(w, 4), "page_height": round(h, 4)}
    kept = _kept_lines(path)
    if kept is not None:
        return _rows(path, kept.get("lines") or []), {"text_source": "document_intelligence",
                                                      "unit": kept.get("unit"), "page_width": kept.get("width"),
                                                      "page_height": kept.get("height")}
    text = _kept_text(path)
    if text.strip():
        lines = [{"n": n, "text": t.strip(), "confidence": None, "boundary": NO_BOX}
                 for n, t in enumerate(text.splitlines()) if t.strip()]
        return _rows(path, [dict(ln, n=i) for i, ln in enumerate(lines)]), {"text_source": "document_intelligence_text",
                                                                          "unit": None}
    return [], {"text_source": "none", "unit": None}
