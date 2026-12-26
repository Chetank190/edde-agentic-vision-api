"""The tool-calling loop: the model looks, zooms, marks, checks its marks, submits.

Hard caps: ``max_steps`` model calls per task and the ledger's per-page / per-run CAD caps.
Every step is appended to ``<run_dir>/audit.jsonl``; every image the model was shown is
saved under ``<run_dir>/images/`` so a run can be reviewed without re-paying for it.
"""

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from agent.client import BudgetExceeded, VisionClient, image_part, parse_json_answer
from agent import prompts
from page_source import Page
from tools import candidates as cand_mod
from tools import layers as layers_mod
from tools import pdf_region
from tools.coords import local_to_global, normalize_box
from tools.marks import Mark, MarkSet, render_marks, view_marks
from tools.tiling import Tile, overview, tile

GRID = 10

# -- tool schemas -------------------------------------------------------------------------

_REGION_PROPS = {
    "cells": {"type": "string", "description": "Grid cells, e.g. 'H9' or 'H9:J10'."},
    "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
            "description": "Page fractions [x0, y0, x1, y1], 0..1, x first."},
}


def _fn(name: str, description: str, properties: dict, required: Sequence[str] = ()) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": list(required)}}}


TOOL_SPECS = {
    "view_tile": _fn("view_tile", "Render a region sharply (image returned).", dict(_REGION_PROPS)),
    "pdf_text": _fn("pdf_text", "Exact text of the PDF text layer in a region.", dict(_REGION_PROPS)),
    "list_layers": _fn("list_layers", "CAD layers on this sheet and their path counts.", {}),
    "hide_layers": _fn("hide_layers", "Hide layers (regex patterns) in later tiles; [] shows all.",
                       {"patterns": {"type": "array", "items": {"type": "string"}}}, ["patterns"]),
    "find_candidates": _fn(
        "find_candidates",
        "Find symbol-sized shapes in a region; returns ids and a badged image. Optionally give "
        "an example symbol (tile_id + 0-1000 box in that tile) to keep only look-alikes.",
        {**_REGION_PROPS, "example_tile_id": {"type": "string"},
         "example_box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}),
    "add_marks": _fn(
        "add_marks", "Mark items: by candidate ids, or by 0-1000 boxes inside a tile.",
        {"label": {"type": "string"},
         "candidate_ids": {"type": "array", "items": {"type": "integer"}},
         "tile_id": {"type": "string"},
         "boxes": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
        ["label"]),
    "remove_marks": _fn("remove_marks", "Remove marks by mark id.",
                        {"mark_ids": {"type": "array", "items": {"type": "integer"}}}, ["mark_ids"]),
    "relabel_mark": _fn("relabel_mark", "Change a mark's label.",
                        {"mark_id": {"type": "integer"}, "label": {"type": "string"}}, ["mark_id", "label"]),
    "view_marks": _fn("view_marks", "Render a region with all marks badged (image returned).",
                      dict(_REGION_PROPS)),
    "submit": _fn("submit", "Submit the final answer (ends the task).",
                  {"answer": {"type": "object"}}, ["answer"]),
}

TASK_TOOLS = {
    "title_block": ["view_tile", "pdf_text", "submit"],
    "extract_all": ["view_tile", "pdf_text", "submit"],
    "symbol_count": list(TOOL_SPECS),
}


def parse_cells(cells: str, grid: int = GRID) -> List[float]:
    """'H9' or 'H9:J10' -> page fractions."""
    parts = [p.strip().upper() for p in cells.split(":") if p.strip()]
    if not parts or len(parts) > 2:
        raise ValueError(f"bad cells {cells!r}")
    xs, ys = [], []
    for p in parts:
        m = re.fullmatch(r"([A-Z])(\d{1,2})", p)
        if not m:
            raise ValueError(f"bad cell {p!r}")
        c, r = ord(m.group(1)) - ord("A"), int(m.group(2)) - 1
        if not (0 <= c < grid and 0 <= r < grid):
            raise ValueError(f"cell {p!r} outside the {grid}x{grid} grid")
        xs += [c / grid, (c + 1) / grid]
        ys += [r / grid, (r + 1) / grid]
    return [min(xs), min(ys), max(xs), max(ys)]


# -- session ------------------------------------------------------------------------------

@dataclass
class TaskResult:
    task: str
    answer: Optional[dict]
    status: str  # submitted | no_submit | budget | max_steps | error
    steps: int
    cad: float
    seconds: float
    marks: List[dict] = field(default_factory=list)
    error: str = ""


class Session:
    def __init__(self, page: Page, run_dir: str, tile_max_px: int = 2000):
        self.page = page
        self.run_dir = run_dir
        self.tile_max_px = tile_max_px
        self.tiles: Dict[str, Tile] = {}
        self.marks = MarkSet()
        self.hidden: List[str] = []
        self.candidates: Dict[int, cand_mod.Candidate] = {}
        self.answer: Optional[dict] = None
        os.makedirs(os.path.join(run_dir, "images"), exist_ok=True)
        self._n = 0

    def save_image(self, img: Image.Image, name: str) -> str:
        self._n += 1
        path = os.path.join(self.run_dir, "images", f"{self._n:03d}_{name}.png")
        img.save(path)
        return path

    def region(self, args: dict) -> List[float]:
        if args.get("cells"):
            return parse_cells(args["cells"])
        if args.get("box"):
            return [min(max(float(v), 0.0), 1.0) for v in normalize_box(args["box"])]
        return [0.0, 0.0, 1.0, 1.0]

    def _new_tile(self, t: Tile, prefix: str = "T") -> str:
        tid = f"{prefix}{len(self.tiles) + 1}"
        self.tiles[tid] = t
        return tid

    # each handler returns (json-able result, [(label, PIL image)])
    def dispatch(self, name: str, args: dict) -> Tuple[Any, List[Tuple[str, Image.Image]]]:
        handler = getattr(self, f"_t_{name}", None)
        if handler is None:
            return {"error": f"unknown tool {name}"}, []
        try:
            return handler(args)
        except (ValueError, KeyError, TypeError) as exc:
            return {"error": str(exc)}, []

    def _t_view_tile(self, a):
        reg = self.region(a)
        if self.hidden and self.page.kind == "pdf" and layers_mod.list_layers(self.page)["mode"] == "redraw":
            img = layers_mod.render_without(self.page, self.hidden, reg, self.tile_max_px)
            base = tile(self.page, reg, max_px=self.tile_max_px)
            t = Tile(image=img, region=base.region, dpi=base.dpi, scale=base.scale)
        else:
            t = tile(self.page, reg, max_px=self.tile_max_px, hidden_layers=self.hidden or None)
        tid = self._new_tile(t)
        out = {"tile_id": tid, "region": [round(v, 4) for v in t.region], "pixels": list(t.size),
               "dpi": round(t.dpi, 1) if t.dpi else None, "hidden_layers": self.hidden}
        note = low_resolution_note(t)
        if note:
            out["note"] = note
        return out, [(tid, t.image)]

    def _t_pdf_text(self, a):
        reg = self.region(a)
        if self.page.kind != "pdf" or not self.page.has_text:
            return {"text": "", "note": "no text layer (scan or vector-only text)"}, []
        text = pdf_region.text_in_region(self.page, reg)
        return {"region": [round(v, 4) for v in reg], "text": text[:6000],
                "truncated": len(text) > 6000}, []

    def _t_list_layers(self, a):
        info = layers_mod.list_layers(self.page)
        info["layers"] = info["layers"][:80]
        return info, []

    def _t_hide_layers(self, a):
        self.hidden = [p for p in a.get("patterns", []) if isinstance(p, str) and p.strip()]
        info = layers_mod.list_layers(self.page)
        names = [l["name"] for l in info["layers"]]
        return {"hidden_patterns": self.hidden, "mode": info["mode"],
                "layers_matched": layers_mod.matching(names, self.hidden)[:80]}, []

    def _t_find_candidates(self, a):
        reg = self.region(a)
        example = None
        if a.get("example_tile_id") and a.get("example_box"):
            et = self.tiles[a["example_tile_id"]]
            example = local_to_global(a["example_box"], et.region)
        if self.page.kind == "pdf" and self.page.pdf_page.get_drawings():
            found = cand_mod.vector_clusters(self.page, region=(0, 0, 1, 1), hide_layers=self.hidden or None)
            if example is not None:
                found = cand_mod.merge(cand_mod.similar_to(found, example),
                                       cand_mod.similar_paths(self.page, example))
            found = [c for c in found if _inside(c.box, reg)]
            source = "vector"
        else:
            found = cand_mod.template_matches(self.page, example, region=reg) if example else []
            source = "template" if example else "none (scan: give an example symbol)"
        found = found[:300]
        self.candidates = {}
        for i, c in enumerate(found, 1):
            c.id = i
            self.candidates[i] = c
        t = tile(self.page, reg, max_px=self.tile_max_px, hidden_layers=self.hidden or None)
        img = render_marks(t, [Mark(id=c.id, label="", box=c.box) for c in found])
        tid = self._new_tile(Tile(image=img, region=t.region, dpi=t.dpi, scale=t.scale), prefix="C")
        return {"tile_id": tid, "source": source, "count": len(found),
                "candidates": [{"id": c.id, "box": [round(v, 4) for v in c.box]} for c in found[:120]]}, \
            [(tid, img)]

    def _t_add_marks(self, a):
        label = str(a.get("label", "")).strip() or "item"
        added = []
        for cid in a.get("candidate_ids") or []:
            c = self.candidates.get(int(cid))
            if c is None:
                continue
            added.append(self.marks.add(label, c.box, source="candidate").id)
        if a.get("boxes"):
            t = self.tiles.get(a.get("tile_id") or "")
            if t is None:
                return {"error": "boxes need the tile_id they were read from", "added": added}, []
            for b in a["boxes"]:
                if len(b) == 4:
                    added.append(self.marks.add(label, local_to_global(b, t.region), source="model").id)
        return {"added_mark_ids": added, "counts": self.marks.counts()}, []

    def _t_remove_marks(self, a):
        n = self.marks.remove(a.get("mark_ids") or [])
        return {"removed": n, "counts": self.marks.counts()}, []

    def _t_relabel_mark(self, a):
        ok = self.marks.relabel(int(a["mark_id"]), str(a["label"]))
        return {"ok": ok, "counts": self.marks.counts()}, []

    def _t_view_marks(self, a):
        reg = self.region(a)
        t = view_marks(self.page, self.marks, reg, max_px=self.tile_max_px)
        tid = self._new_tile(t, prefix="M")
        return {"tile_id": tid, "counts": self.marks.counts(),
                "marks_in_view": sum(1 for m in self.marks.marks if _inside(m.box, t.region))}, [(tid, t.image)]

    def _t_submit(self, a):
        ans = a.get("answer")
        if isinstance(ans, str):
            ans = parse_json_answer(ans) or {"text": ans}
        self.answer = ans if isinstance(ans, dict) else {"value": ans}
        return {"ok": True}, []


LOW_DPI = 100.0          # a PDF tile below this cannot show small title-block text
LOW_RASTER_SCALE = 0.5   # a scan shrunk to under half its pixels loses the same


def low_resolution_note(t: Tile) -> str:
    """A hint for the model when a tile is too coarse to read small text: a whole-height strip of a
    48 x 36 in sheet renders at 55 DPI (BENZ-000319). Empty when the tile is sharp enough."""
    if t.dpi is not None and t.dpi < LOW_DPI:
        return (f"rendered at {t.dpi:.0f} DPI: small text may be unreadable here; view a smaller region "
                "(fewer cells) to read it")
    if t.dpi is None and t.scale < LOW_RASTER_SCALE:
        return (f"scan shown at {t.scale:.0%} of its pixels: small text may be unreadable here; view a smaller "
                "region (fewer cells) to read it")
    return ""


def _inside(box, region) -> bool:
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return region[0] <= cx <= region[2] and region[1] <= cy <= region[3]


# -- loop ---------------------------------------------------------------------------------

def _audit(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, default=str) + "\n")


def run_task(client: VisionClient, page: Page, task: str, run_dir: str, *,
             item: str = "", description: str = "", where: str = "",
             max_steps: int = 12, tile_max_px: int = 2000, text_digest: str = "",
             overview_max_px: int = 1600, overview_detail: Optional[str] = None,
             org_context: str = "", ocr_text: str = "", summary_words: str = "") -> TaskResult:
    """Run one task on one page. ``task``: ``title_block``, ``extract_all`` or ``symbol_count``.

    ``overview_detail`` defaults to the client's image detail; use ``low`` on cheap-first
    overviews. ``org_context`` is appended to the system message (sites / statuses). ``ocr_text``: a scan's
    OCR text (Document Intelligence Read, ``text_digest.ocr_digest``), shown as OCR, not as the sheet's text.
    ``summary_words``: a scan's printed words, letters only (``text_digest.summary_words``), for its summary.
    """
    os.makedirs(run_dir, exist_ok=True)
    audit = os.path.join(run_dir, "audit.jsonl")
    session = Session(page, run_dir, tile_max_px=tile_max_px)
    page_key = f"{os.path.basename(page.path)}#{page.page_number}"
    if task == "title_block":
        text = prompts.TITLE_BLOCK.format(max_steps=max_steps)
    elif task == "extract_all":
        text = prompts.EXTRACT_ALL.format(max_steps=max_steps)
    elif task == "symbol_count":
        text = prompts.SYMBOL_COUNT.format(item=item, where=f" ({where})" if where else "",
                                           description=description, max_steps=max_steps)
    else:
        raise ValueError(f"unknown task {task}")
    tools = [TOOL_SPECS[n] for n in TASK_TOOLS[task]]
    ov = overview(page, max_px=overview_max_px, grid=GRID)
    session.save_image(ov.image, "overview")
    detail = client.detail
    ov_detail = (overview_detail or detail).strip() or detail
    # The prefix every sheet of a task shares (tools, system, task text: about 1,700 tokens) comes
    # first and goes out under one cache key per task, so it is read from the cache on every sheet
    # after the first. Then this sheet: its facts, the text digest, the overview. Every later step
    # only appends, so a step re-reads all earlier ones from the cache too.
    # the file name is how the sheet was filed, not something it prints: shown it, the agent wrote it as the
    # Document # of scans with no clear number (STM-0219 prints LAYOUT # A11685; learning/24)
    shown = {k: v for k, v in page.describe().items() if k != "file"}
    lead: List[dict] = [{"type": "text", "text": "Sheet: " + json.dumps(shown)}]
    if text_digest:
        lead.append({"type": "text", "text": "Text printed on the sheet (its own text layer, reading order, "
                                             "numbers-only tokens left out):\n" + text_digest})
    elif ocr_text:
        # learning/35: a scan's OCR text helps find and spell title-block values; it is never taken as printed text
        lead.append({"type": "text", "text": "OCR text of this scan (Azure Document Intelligence Read, title-block "
                                             "lines first). OCR misreads characters (Z/2, O/0, S/5, I/1, B/8): use "
                                             "it to find and spell names; read every number, date and mark in a "
                                             "tile, and where it and the image differ, the image decides:\n"
                                             + ocr_text})
    elif summary_words:
        # learning/45: a scan's summary is checked against its OCR words afterwards; shown them, the model can keep
        # to what is printed. Letters only: every value is still read in the image
        lead.append({"type": "text", "text": "Words printed on this scan (OCR, words of letters only; numbers, codes "
                                             "and marks left out). They are for the summary: a room, system, trade "
                                             "or scope word it uses should be one of these, as every word the "
                                             "summary uses is checked against the sheet. Read every field's value "
                                             "in the image:\n" + summary_words})
    system = prompts.SYSTEM + "\n\n" + text
    if org_context.strip():
        system = system + "\n\n" + org_context.strip()
    messages: List[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": [
            *lead,
            image_part(ov.to_data_url("PNG"), ov_detail),
            {"type": "text", "text": prompts.BEGIN},
        ]},
    ]
    scope = f"{task}-{item}" if item else task
    start, cad0 = time.time(), client.ledger.page_cad.get(page_key, 0.0)
    status, error, steps, nudged = "max_steps", "", 0, False
    _audit(audit, {"event": "start", "task": task, "item": item, "page": page.describe(),
                   "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    try:
        for steps in range(1, max_steps + 1):
            msg = client.complete(messages, tools=tools, page_key=page_key, cache_scope=scope)
            # content may be null only next to tool_calls: Azure refuses an empty assistant turn
            # stored as null on the next request ("expected a string, got null", CNT-09128)
            asst: Dict[str, Any] = {"role": "assistant",
                                    "content": msg["content"] or (None if msg["tool_calls"] else "")}
            if msg["tool_calls"]:
                asst["tool_calls"] = [{"id": c["id"], "type": "function",
                                       "function": {"name": c["name"], "arguments": c["arguments"]}}
                                      for c in msg["tool_calls"]]
            messages.append(asst)
            record = {"event": "step", "step": steps, "usage": msg["usage"],
                      "content": (msg["content"] or "")[:2000], "calls": []}
            images: List[Tuple[str, Image.Image]] = []
            for call in msg["tool_calls"]:
                try:
                    args = json.loads(call["arguments"] or "{}")
                except ValueError:
                    args = {}
                result, imgs = session.dispatch(call["name"], args)
                for label, img in imgs:
                    record.setdefault("images", []).append(session.save_image(img, label))
                images += imgs
                messages.append({"role": "tool", "tool_call_id": call["id"],
                                 "content": json.dumps(result, default=str)[:12000]})
                record["calls"].append({"name": call["name"], "args": args,
                                        "result": json.dumps(result, default=str)[:1500]})
            if images:
                parts: List[dict] = [{"type": "text", "text": "Images for: " + ", ".join(l for l, _ in images)}]
                for label, img in images:
                    parts.append({"type": "text", "text": label})
                    parts.append(image_part(Tile(image=img, region=[0, 0, 1, 1], dpi=None, scale=1)
                                            .to_data_url("PNG"), detail))
                messages.append({"role": "user", "content": parts})
            _audit(audit, record)
            if session.answer is not None:
                status = "submitted"
                break
            if not msg["tool_calls"]:
                parsed = parse_json_answer(msg["content"])
                if parsed is not None:
                    session.answer, status = parsed, "no_submit"
                    break
                if nudged:
                    status = "no_submit"
                    break
                nudged = True
                messages.append({"role": "user", "content": "Call a tool, or call submit with your answer."})
    except BudgetExceeded as exc:
        status, error = "budget", str(exc)
    except Exception as exc:  # network, content filter, bad request
        status, error = "error", f"{type(exc).__name__}: {exc}"[:500]
    cad = client.ledger.page_cad.get(page_key, 0.0) - cad0
    result = TaskResult(task=task, answer=session.answer, status=status, steps=steps, cad=round(cad, 5),
                        seconds=round(time.time() - start, 1),
                        marks=[m.__dict__ for m in session.marks.marks], error=error)
    if session.marks.marks:
        session.save_image(view_marks(page, session.marks, (0, 0, 1, 1), max_px=3000).image, "final_marks")
    _audit(audit, {"event": "end", **result.__dict__})
    return result


def read_full_page(client: VisionClient, page: Page, max_px: int = 2000) -> Tuple[Optional[dict], dict]:
    """One call, whole page as one image, JSON answer (the no-tools baseline)."""
    t = tile(page, (0, 0, 1, 1), max_px=max_px)
    page_key = f"{os.path.basename(page.path)}#{page.page_number}"
    msg = client.complete([
        {"role": "system", "content": "You read construction drawings. Answer with JSON only."},
        {"role": "user", "content": [{"type": "text", "text": prompts.FULL_PAGE},
                                     image_part(t.to_data_url("PNG"), client.detail)]},
    ], page_key=page_key, json_answer=True)
    return parse_json_answer(msg["content"]), msg["usage"]


def new_run_dir(root: str, name: str) -> str:
    path = os.path.join(root, time.strftime("%Y%m%d-%H%M%S") + f"_{name}_{uuid.uuid4().hex[:6]}")
    os.makedirs(path, exist_ok=True)
    return path
