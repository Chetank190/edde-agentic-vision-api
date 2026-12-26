"""Cost and tokens of the vision agent per sheet, by kind of document (no Azure except ``run``).

    python edde-vision/scripts/cost_study.py survey ROOT [ROOT ...] --out pool.csv
    python edde-vision/scripts/cost_study.py select --pool pool.csv [--pool more.csv] --per-group 30 --seed 11 --out-dir DIR
    python edde-vision/scripts/cost_study.py make-scans --jobs DIR/jobs_vector_text.csv --out-dir DIR
    python edde-vision/scripts/cost_study.py report RUN_DIR [RUN_DIR ...] --jobs DIR/jobs_all.csv --out DIR/cost_study.xlsx

``survey`` classifies page 1 of every PDF / TIFF / JPEG under the roots (duplicates by content dropped):

  scan_pdf        PDF page that is one big image, no text layer (< 30 words): a scanned drawing
  vector_text     CAD-exported PDF with a text layer, no big image
  vector_outline  CAD-exported PDF whose text is drawn as lines (< 30 words, vectors only)
  raster_file     TIFF / JPEG file
  scan_ocr        scanned page with an OCR text layer; hybrid = vectors over a big image; other = neither

``select`` picks ``--per-group`` sheets of each group, spread round-robin over source folders and
sheet sizes (seeded), keeps non-drawings out (letters, reports, specs, logos, test edge cases), and
asks baseline-cad-api which org each Unique ID belongs to (EDDE's detect-organization, read only),
because the org's sites / statuses / disciplines go into the prompt and so into the tokens.

``make-scans`` writes image-only copies of vector sheets (200 dpi grey, 0.4 degree skew, sensor
noise, JPEG q70): group ``scan_made``, the same drawings as their vector originals, so the cost of
"scanned" can be told from the cost of the drawing itself.

``report`` reads each sheet's ``audit.jsonl`` (every model call's tokens and CA$, escalate pass
included) and writes per model x group: total / mean / median / min / max / p90 of CA$ and of
input, cached, output, reasoning and total tokens, calls and seconds, with Document Intelligence's
flat per-page price for the same sheets next to it.
"""

from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION_ROOT)

EXTS = (".pdf", ".tif", ".tiff", ".jpg", ".jpeg")
SKIP_DIRS = ("resized_images", "__azure_upload", "node_modules", ".venv", "site-packages", "edde_jobs",
             "edde_api_test_out", os.sep + "runs" + os.sep, os.sep + "vedde" + os.sep)
# not drawings (letters, reports, specs, forms, logos) or test edge cases, by path word
NOT_DRAWING = re.compile(
    r"(agentic ai|[\\/]edge[\\/]|owner's information manual|requirements|sign ?in ?sheet|work permit|warranty|"
    r"attic ?stock|submittal|borehole|report|\brfp\b|spec\b|-spec-|scope|guideline|minutes|letter|logo|"
    r"isabelle|invoice|quote|proposal|transmittal|thumbnail|- copy[\\/])", re.I)
GROUPS = ("scan_pdf", "vector_text", "vector_outline", "raster_file", "scan_made")
GROUP_LABEL = {
    "scan_pdf": "Scanned PDF (image only, no text layer)",
    "vector_text": "Vector CAD PDF with a text layer",
    "vector_outline": "Vector CAD PDF, text drawn as lines (no text layer)",
    "raster_file": "Scanned TIFF / JPEG file",
    "scan_made": "Scanned copy made from a vector PDF (same drawings as vector_text)",
}
# folder -> org when the file name is not a Unique ID (checked against baseline-cad-api: Downsview Park is a
# cn_tower site; the 1124 set and the CocaCola batches are coca_cola's MEX drawings)
FOLDER_ORG = (("downsview", "cn_tower"), ("cn tower_orig", "cn_tower"), ("set-1124-mex", "coca_cola"),
              ("03-tif", "coca_cola"), ("new_drawings", "coca_cola"))
UID = re.compile(r"^([A-Za-z]{2,6})-\d{3,6}(?!\d)")  # BENZ-004355_1.00 is BENZ-004355


# -- survey ---------------------------------------------------------------------------------------
def size_class(w_in: float, h_in: float) -> str:
    long_side = max(w_in, h_in)
    for limit, name in ((14.5, "A (letter/legal)"), (19.5, "B (11x17)"), (28, "C (17x22)"), (39, "D (24x36)"),
                        (50, "E (36x48)")):
        if long_side <= limit:
            return name
    return "E+ (over 48 in)"


def _sha(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def survey_file(path: str) -> dict:
    import fitz
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    if not path.lower().endswith(".pdf"):
        with Image.open(path) as im:
            w, h = im.size
            dpi = im.info.get("dpi") or (200, 200)
            try:
                dx = float(dpi[0]) if float(dpi[0]) >= 50 else 200.0
                dy = float(dpi[1]) if float(dpi[1]) >= 50 else dx
            except (TypeError, ValueError, IndexError):
                dx = dy = 200.0
            return dict(kind="raster_file", words=0, drawings=0, img_cov=1.0, w_in=round(w / dx, 1),
                        h_in=round(h / dy, 1), pages=getattr(im, "n_frames", 1), px=f"{w}x{h}")
    doc = fitz.open(path)
    try:
        p = doc[0]
        r = p.rect
        words = len(p.get_text("words"))
        try:
            drawings = len(p.get_cdrawings())
        except Exception:  # noqa: BLE001
            drawings = len(p.get_drawings())
        area = max(r.width * r.height, 1.0)
        cov = 0.0
        for info in p.get_image_info():
            b = fitz.Rect(info["bbox"]) & r
            cov = max(cov, (b.width * b.height) / area)
        out = dict(words=words, drawings=drawings, img_cov=round(cov, 3), w_in=round(r.width / 72, 1),
                   h_in=round(r.height / 72, 1), pages=doc.page_count, px="")
    finally:
        doc.close()
    if cov >= 0.6 and drawings < 200:
        out["kind"] = "scan_ocr" if words >= 30 else "scan_pdf"
    elif cov >= 0.3:
        out["kind"] = "hybrid"
    elif words >= 30:
        out["kind"] = "vector_text"
    elif drawings >= 50:
        out["kind"] = "vector_outline"
    else:
        out["kind"] = "other"
    return out


SURVEY_COLS = ["path", "uid", "ext", "kind", "words", "drawings", "img_cov", "w_in", "h_in", "size_class", "pages",
               "px", "sha1_16"]


def cmd_survey(args) -> int:
    seen, rows = set(), []
    for root in args.roots:
        for dp, _dn, fns in os.walk(root):
            if any(s.lower() in (dp + os.sep).lower() for s in SKIP_DIRS):
                continue
            for fn in fns:
                if not fn.lower().endswith(EXTS):
                    continue
                path = os.path.abspath(os.path.join(dp, fn))
                try:
                    h = _sha(path)
                    if h in seen:
                        continue
                    seen.add(h)
                    info = survey_file(path)
                except Exception as exc:  # noqa: BLE001
                    print(f"skip {path}: {exc}", file=sys.stderr)
                    continue
                info.update(path=path, uid=os.path.splitext(fn)[0], ext=os.path.splitext(fn)[1].lower(),
                            size_class=size_class(info["w_in"], info["h_in"]), sha1_16=h)
                rows.append(info)
                if len(rows) % 200 == 0:
                    print(f"{len(rows)} files", file=sys.stderr, flush=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SURVEY_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} files -> {args.out}:", dict(Counter(r["kind"] for r in rows)))
    return 0


# -- select ---------------------------------------------------------------------------------------
def is_drawing(r: dict) -> bool:
    """Keep letters, reports, specs and logos out; a group's own floor on vectors / size."""
    if NOT_DRAWING.search(r["path"]):
        return False
    drawings, words = int(r["drawings"]), int(r["words"])
    small = r["size_class"].startswith("A ")
    kind = r["kind"]
    if kind == "vector_text":
        return drawings >= 300 and not (small and words > 900)  # a page of text with a border is a document
    if kind == "vector_outline":
        return drawings >= 500
    if kind == "scan_pdf":
        # a letter-size scan is a drawing only when its name is a Unique ID (a scanned letter is not)
        return not small or bool(UID.match(r["uid"]))
    if kind == "raster_file":
        return r["ext"] in (".tif", ".tiff") and min(float(r["w_in"]), float(r["h_in"])) >= 3
    return False


def source_key(path: str) -> str:
    """The folder a sheet came from, up to four levels below the company folder (spreads the pick)."""
    parts = re.split(r"[\\/]", os.path.dirname(path))
    try:
        i = [p.lower() for p in parts].index("baseline cad services")
    except ValueError:
        i = 0
    return "/".join(parts[i + 1: i + 5])


def round_robin(rows: list, n: int, rng: random.Random) -> list:
    """Up to ``n`` rows, one bucket (source, size) at a time, so no single folder fills a group."""
    buckets = defaultdict(list)
    for r in rows:
        buckets[(source_key(r["path"]), r["size_class"])].append(r)
    keys = sorted(buckets)
    rng.shuffle(keys)
    for k in keys:
        rng.shuffle(buckets[k])
    picked = []
    while len(picked) < n and any(buckets[k] for k in keys):
        for k in keys:
            if buckets[k] and len(picked) < n:
                picked.append(buckets[k].pop())
    return picked


def resolve_orgs(rows: list) -> None:
    """``org`` and ``org_source`` on every row: the Unique ID's org from baseline-cad-api (one call per
    prefix), else the folder rule, else none (the prompt then has no org block)."""
    by_prefix = defaultdict(list)
    for r in rows:
        m = UID.match(r["uid"])
        if m:
            by_prefix[m.group(1).upper()].append(r["uid"])
    prefix_org = {}
    if by_prefix:
        cwd = os.getcwd()
        os.chdir(VISION_ROOT)  # the engine reads config.ini from this folder
        try:
            from vision_engine.org_metadata_api import detect_organization

            for prefix, ids in sorted(by_prefix.items()):
                try:
                    d = detect_organization(ids[:50])
                    org = d.get("organization") if not d.get("ambiguous") else None
                except Exception as exc:  # noqa: BLE001
                    print(f"detect {prefix}: {exc}", file=sys.stderr)
                    org = None
                prefix_org[prefix] = org or ""
                print(f"org {prefix:6} -> {org or '(none)'}")
        finally:
            os.chdir(cwd)
    for r in rows:
        m = UID.match(r["uid"])
        org = prefix_org.get(m.group(1).upper(), "") if m else ""
        r["org_source"] = "detected" if org else ""
        if not org:
            low = r["path"].lower()
            for word, folder_org in FOLDER_ORG:
                if word in low:
                    org, r["org_source"] = folder_org, f"folder:{word}"
                    break
        r["org"] = org
        if not org:
            r["org_source"] = "none"


JOB_COLS = ["path", "uid", "org", "page", "group", "size_class", "source", "words", "drawings", "img_cov",
            "w_in", "h_in", "org_source", "original_uid"]


def _unique_uid(uid: str, used: set) -> str:
    base = re.sub(r"[^\w.\-]+", "_", uid).strip("_")[:60] or "sheet"
    out, n = base, 2
    while out.lower() in used:
        out, n = f"{base}~{n}", n + 1
    used.add(out.lower())
    return out


def write_jobs(path: str, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=JOB_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def cmd_select(args) -> int:
    pool, seen = [], set()
    for p in args.pool:
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r["sha1_16"] in seen:
                    continue
                seen.add(r["sha1_16"])
                r["kind"] = {"scan": "scan_pdf"}.get(r["kind"], r["kind"])
                r["size_class"] = size_class(float(r["w_in"]), float(r["h_in"]))
                pool.append(r)
    rng = random.Random(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    picked_all, used = [], set()
    for group in [g for g in args.groups.split(",") if g and g != "scan_made"]:
        cands = [r for r in pool if r["kind"] == group and is_drawing(r)]
        picked = round_robin(cands, args.per_group, rng)
        print(f"{group}: {len(picked)} of {len(cands)} drawings; sizes {dict(Counter(r['size_class'] for r in picked))}")
        for r in picked:
            r["group"], r["page"], r["source"] = group, 0, source_key(r["path"])
            r["original_uid"] = r["uid"]
            r["uid"] = _unique_uid(r["uid"], used)
        picked_all.extend(picked)
    resolve_orgs(picked_all)
    for group in sorted({r["group"] for r in picked_all}):
        write_jobs(os.path.join(args.out_dir, f"jobs_{group}.csv"), [r for r in picked_all if r["group"] == group])
    write_jobs(os.path.join(args.out_dir, "jobs_all.csv"), picked_all)
    print(f"{len(picked_all)} sheets -> {args.out_dir}; orgs {dict(Counter(r['org'] or '(none)' for r in picked_all))}")
    return 0


# -- make-scans -----------------------------------------------------------------------------------
def make_scan(src: str, dst: str, dpi: int = 200, seed: int = 0) -> tuple:
    """Image-only PDF of page 1 of ``src``: grey at ``dpi`` (long side capped at 10,000 px, as EDDE's
    renderer), 0.4 degree skew, light sensor noise, JPEG q70 at the page's own size in points."""
    import fitz
    import numpy as np
    from PIL import Image, ImageFilter

    Image.MAX_IMAGE_PIXELS = None
    doc = fitz.open(src)
    try:
        page = doc[0]
        rect = page.rect
        zoom = min(dpi / 72.0, 10000.0 / max(rect.width, rect.height))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False)
        img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    finally:
        doc.close()
    rng = np.random.default_rng(seed)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    img = img.rotate(0.4 if seed % 2 else -0.4, resample=Image.BICUBIC, expand=False, fillcolor=255)
    arr = np.asarray(img, dtype=np.int16)
    arr = arr - 18 + rng.normal(0, 9, arr.shape).astype(np.int16)  # paper tone + noise
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "L")
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=70)
    out = fitz.open()
    p = out.new_page(width=rect.width, height=rect.height)
    p.insert_image(p.rect, stream=buf.getvalue())
    out.save(dst, deflate=True)
    out.close()
    return img.size


def cmd_make_scans(args) -> int:
    with open(args.jobs, encoding="utf-8") as fh:
        src_rows = list(csv.DictReader(fh))[: args.n]
    scan_dir = os.path.join(args.out_dir, "made_scans")
    os.makedirs(scan_dir, exist_ok=True)
    rows = []
    for i, r in enumerate(src_rows):
        dst = os.path.join(scan_dir, f"{r['uid']}_scan.pdf")
        w, h = make_scan(r["path"], dst, dpi=args.dpi, seed=i)
        row = dict(r, path=dst, uid=f"{r['uid']}_scan", group="scan_made", words=0, drawings=0, img_cov=1.0,
                   source=f"made from {r['uid']} ({args.dpi} dpi)")
        rows.append(row)
        print(f"{row['uid']}: {w}x{h} px, {os.path.getsize(dst) / 1e6:.1f} MB")
    write_jobs(os.path.join(args.out_dir, "jobs_scan_made.csv"), rows)
    all_path = os.path.join(args.out_dir, "jobs_all.csv")
    if os.path.exists(all_path):
        with open(all_path, encoding="utf-8") as fh:
            old = [r for r in csv.DictReader(fh) if r.get("group") != "scan_made"]
        write_jobs(all_path, old + rows)
    print(f"{len(rows)} made scans -> {scan_dir}")
    return 0


# -- report ---------------------------------------------------------------------------------------
def _billed_cad(model: str, api: str, us: dict):
    """One call priced again from its tokens at what Azure bills for ``model`` on ``api`` (learning/21);
    None for a model without known rates."""
    import config

    rates, known = config.rates_for(model, use_env=False, api=api or "chat")
    if not known:
        return None
    prompt = us.get("prompt_tokens", 0) or 0
    cached = min(us.get("cached_tokens", 0) or 0, prompt)
    return (cached * rates.cached_input + (prompt - cached) * rates.uncached_input
            + (us.get("completion_tokens", 0) or 0) * rates.output) / 1e6


def sheet_usage(sheet_dir: str, model: str = "") -> dict:
    """Sum of every model call of one sheet (first pass and escalate), from its audit.jsonl files.

    ``model``: the run's ``vision_model`` (``gpt-5.6-luna+responses>gpt-5.6-terra``: the escalate pass is the
    second). With it, ``cad`` is each call priced again from its tokens at the billed rates and ``cad_logged``
    the CA$ the audit recorded; without it both are the logged CA$."""
    u = Counter()
    status = None
    first, _, second = (model or "").partition(">")
    first, second = first.split("+")[0].strip(), second.split("+")[0].strip()
    for path in glob.glob(os.path.join(sheet_dir, "**", "audit.jsonl"), recursive=True):
        escalate = os.path.relpath(path, sheet_dir).split(os.sep)[0] == "escalate"
        call_model = (second or first) if escalate else first
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "step" and ev.get("usage"):
                    us = ev["usage"]
                    u["calls"] += 1
                    u["input_tokens"] += us.get("prompt_tokens", 0) or 0
                    u["cached_tokens"] += us.get("cached_tokens", 0) or 0
                    u["output_tokens"] += us.get("completion_tokens", 0) or 0
                    u["reasoning_tokens"] += us.get("reasoning_tokens", 0) or 0
                    logged = us.get("cad", 0.0) or 0.0
                    billed = _billed_cad(call_model, us.get("api") or "chat", us) if call_model else None
                    u["cad_logged"] += logged
                    u["cad"] += logged if billed is None else billed
                    u["model_seconds"] += us.get("seconds", 0.0) or 0.0
                    u["retries"] += us.get("retries", 0) or 0
                    u["images"] += len(ev.get("images") or [])
                elif ev.get("event") == "end" and os.path.dirname(path) == sheet_dir:
                    status = ev.get("status")
    out = dict(u)
    out["uncached_input_tokens"] = u["input_tokens"] - u["cached_tokens"]
    out["total_tokens"] = u["input_tokens"] + u["output_tokens"]
    out["status"] = status
    return out


def _model_of(run_dir: str, raw) -> str:
    if raw is not None and "vision_model" in raw and raw["vision_model"].notna().any():
        return str(raw["vision_model"].dropna().iloc[0])
    return os.path.basename(run_dir)


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and v != v) or str(v).strip() == ""


def docintel_pages(rr) -> tuple:
    """``(pages, basis)``: the Document Intelligence page this sheet's Buildings pass paid for.
    A run from 2026-11-27 on records it (``classification_docintel = sent``: at most one per sheet); an
    older run only shows it when the text came back (``classification_text_source`` names docintel), and
    it sent that page again on every workbook rebuild: counted here once, as the fixed code sends it."""
    if rr is None:
        return 0, ""
    if "classification_docintel" in rr.index:
        return (1 if str(rr.get("classification_docintel")) == "sent" else 0), "counted"
    src = rr.get("classification_text_source")
    return (1 if not _blank(src) and "docintel" in str(src) else 0), "inferred"


def pass_page_cad(rr) -> float:
    """What one Buildings-pass page of this sheet cost: the model the run recorded (``classification_docintel_model``,
    since 2026-11-28), else EDDE's custom model, which every earlier run sent its pages to."""
    import config

    model = None if rr is None else rr.get("classification_docintel_model")
    return config.docintel_cad_per_page("custom" if _blank(model) else str(model))


def collect(run_dirs: list, jobs: dict, di_cad_per_page: float = 0.042):
    import pandas as pd

    rows = []
    for run_dir in run_dirs:
        raws = [p for p in glob.glob(os.path.join(run_dir, "*_vision_combined.xlsx"))]
        raw = pd.read_excel(raws[0]) if raws else None
        model = _model_of(run_dir, raw)
        by_uid = {}
        if raw is not None:
            for _, rr in raw.iterrows():
                by_uid[str(rr["Unique ID"])] = rr
        for sheet_dir in sorted(glob.glob(os.path.join(run_dir, "*_extract"))):
            uid = os.path.basename(sheet_dir)[: -len("_extract")]
            u = sheet_usage(sheet_dir, model)
            if not u.get("calls") and u.get("status") is None:
                continue
            job = jobs.get(uid, {})
            rr = by_uid.get(uid)
            disc = None
            if rr is not None:
                disc = rr.get("Discipline")
                disc = None if _blank(disc) else str(disc)
            di_pages, di_basis = docintel_pages(rr)
            rows.append(dict(
                model=model, run=os.path.basename(run_dir), uid=uid, group=job.get("group", "?"),
                org=job.get("org", ""), size_class=job.get("size_class", ""), source=job.get("source", ""),
                sheet_kind=None if rr is None else rr.get("vision_sheet_kind"),
                discipline=(disc or "None Assigned").split(";")[0].strip(),
                status=u.get("status") or (None if rr is None else rr.get("vision_status")),
                document_number=None if rr is None else rr.get("Document #"),
                **{k: u.get(k, 0) for k in ("calls", "images", "input_tokens", "cached_tokens", "uncached_input_tokens",
                                            "output_tokens", "reasoning_tokens", "total_tokens", "cad",
                                            "cad_logged", "model_seconds", "retries")},
                agent_seconds=None if rr is None else rr.get("vision_seconds"),
                docintel_pages=di_pages, docintel_basis=di_basis, docintel_cad=di_pages * pass_page_cad(rr),
                buildings=None if rr is None or _blank(rr.get("Buildings")) else str(rr.get("Buildings")),
                all_in_cad=u.get("cad", 0) + di_pages * pass_page_cad(rr),
                path=job.get("path", ""),
            ))
    return pd.DataFrame(rows)


METRICS = (("cad", "CA$"), ("input_tokens", "input tok"), ("cached_tokens", "cached tok"),
           ("uncached_input_tokens", "uncached tok"), ("output_tokens", "output tok"),
           ("reasoning_tokens", "reasoning tok"), ("total_tokens", "total tok"))


def stats_table(df, keys: list, di_cad_per_page: float):
    import pandas as pd

    out = []
    for key, g in df.groupby(keys, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(keys, key))
        row["sheets"] = len(g)
        row["not_submitted"] = int((g["status"] != "submitted").sum())
        cad = g["cad"]
        row["CA$ total"] = round(cad.sum(), 4)
        row["CA$ mean"] = round(cad.mean(), 5)
        row["CA$ median"] = round(cad.median(), 5)
        row["CA$ min"] = round(cad.min(), 5)
        row["CA$ max"] = round(cad.max(), 5)
        row["CA$ p90"] = round(cad.quantile(0.9), 5)
        row["min sheet"] = g.loc[cad.idxmin(), "uid"]
        row["max sheet"] = g.loc[cad.idxmax(), "uid"]
        for col, label in METRICS[1:]:
            v = g[col]
            row[f"{label} total"] = int(v.sum())
            row[f"{label} mean"] = round(v.mean())
            row[f"{label} min"] = int(v.min())
            row[f"{label} max"] = int(v.max())
        row["cache hit %"] = round(100 * g["cached_tokens"].sum() / max(g["input_tokens"].sum(), 1), 1)
        row["calls / sheet"] = round(g["calls"].mean(), 2)
        row["images / sheet"] = round(g["images"].mean(), 2)
        row["seconds / sheet (mean)"] = round(pd.to_numeric(g["agent_seconds"], errors="coerce").mean(), 1)
        row["seconds max"] = round(pd.to_numeric(g["agent_seconds"], errors="coerce").max(), 1)
        row["DocIntel CA$ (flat)"] = round(len(g) * di_cad_per_page, 4)
        row["vision / DocIntel"] = round(cad.sum() / max(len(g) * di_cad_per_page, 1e-9), 3)
        row["CA$ per 1,000 sheets"] = round(cad.mean() * 1000, 2)
        # vision's own Buildings pass on sheets with no text layer (Document Intelligence, one page each)
        if "docintel_pages" in g:
            allin = g["all_in_cad"]
            row["Buildings-pass pages"] = int(g["docintel_pages"].sum())
            # the pass runs only when Buildings were blank: a Building after it is the pass's (right or not)
            filled = g["buildings"].fillna("None Assigned").str.strip().ne("None Assigned")
            row["Buildings filled by the pass"] = int((filled & (g["docintel_pages"] > 0)).sum())
            row["Buildings-pass CA$"] = round(g["docintel_cad"].sum(), 4)
            row["all-in CA$ total"] = round(allin.sum(), 4)
            row["all-in CA$ mean"] = round(allin.mean(), 5)
            row["all-in CA$ min"] = round(allin.min(), 5)
            row["all-in CA$ max"] = round(allin.max(), 5)
        out.append(row)
    return pd.DataFrame(out)


def _md(df, cols: list) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [head, sep]
    for _, r in df[cols].iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def cmd_report(args) -> int:
    import pandas as pd

    jobs = {}
    for p in args.jobs:
        with open(p, encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                jobs[r["uid"]] = r
    di = args.docintel_cad_per_page
    df = collect(args.run_dirs, jobs, di)
    if df.empty:
        print("no sheets found in", args.run_dirs)
        return 2
    df["group_label"] = df["group"].map(GROUP_LABEL).fillna(df["group"])
    by_group = stats_table(df, ["model", "group"], di)
    overall = stats_table(df, ["model"], di)
    by_size = stats_table(df, ["model", "size_class"], di)
    by_disc = stats_table(df, ["model", "discipline"], di)
    by_group_size = stats_table(df, ["model", "group", "size_class"], di)
    # paired: the same drawing as vector PDF and as a made scan
    paired = None
    made = df[df["group"] == "scan_made"].copy()
    if not made.empty:
        made["original"] = made["uid"].str.replace(r"_scan$", "", regex=True)
        vec = df[df["group"] == "vector_text"][["model", "uid", "cad", "input_tokens", "output_tokens", "calls"]]
        paired = made.merge(vec, left_on=["model", "original"], right_on=["model", "uid"], suffixes=("_scan", "_vector"))
        paired = paired[["model", "original", "size_class", "cad_vector", "cad_scan", "input_tokens_vector",
                         "input_tokens_scan", "output_tokens_vector", "output_tokens_scan", "calls_vector", "calls_scan"]]
    assumptions = pd.DataFrame([
        ("vision rates", "config.MODEL_RATES, CAD per 1M tokens (Azure's CAD retail list, read 2026-11-28): terra "
                         "cached / input / output / cache write 0.2807 / 2.8075 / 16.845 / 3.5094, luna 0.0281 / 0.2807 / "
                         "1.6845 / 0.3509. Each call priced from its tokens as Azure bills it: uncached input at the input "
                         "rate on chat, at the cache-write rate on responses (bill by meter, learning/21); reasoning "
                         "tokens as output. cad_logged = the ledger's CA$ of the day"),
        ("Document Intelligence", f"custom extraction model, meter S0 Custom Pages, CA${di:.7f}/page (C$42.1125 per 1,000 "
                                  "on Azure's CAD list, as billed on 2026-11-27, learning/21; EDDE's pricing note rounds "
                                  "it to C$41.40). The high-resolution add-on (azure_high_resolution, which EDDE is "
                                  "switching on) adds C$8.4225 per 1,000: C$50.54 per 1,000 with it (note: C$49.70)"),
        ("pages", "one page per sheet (page 1): what EDDE sends for a drawing and for a multi-page Manual"),
        ("route", "run_extract default: always_agent (full pass, overview 1600 px, up to 10 tool steps)"),
        ("Buildings pass", "edde-vision sends a sheet with no text layer to Document Intelligence when its Buildings "
                           "stay blank (extract/classification.py, learning/22): one page, in the all-in columns, at the "
                           "price of the model the run recorded (Read C$2.1056 per 1,000 since 2026-11-28; earlier runs: "
                           "the custom model above). Runs before 2026-11-27 sent it again on every workbook rebuild; "
                           "counted here once"),
        ("not included", "local work (rendering, classification, cleaning) and the droplet; Azure only"),
    ], columns=["item", "value"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with pd.ExcelWriter(args.out) as xw:
        overall.to_excel(xw, sheet_name="overall", index=False)
        by_group.to_excel(xw, sheet_name="by_group", index=False)
        by_group_size.to_excel(xw, sheet_name="by_group_size", index=False)
        by_size.to_excel(xw, sheet_name="by_size", index=False)
        by_disc.to_excel(xw, sheet_name="by_discipline", index=False)
        if paired is not None and not paired.empty:
            paired.to_excel(xw, sheet_name="vector_vs_made_scan", index=False)
        df.to_excel(xw, sheet_name="per_sheet", index=False)
        assumptions.to_excel(xw, sheet_name="assumptions", index=False)
    cols = ["model", "group", "sheets", "not_submitted", "CA$ total", "CA$ mean", "CA$ min", "CA$ max",
            "input tok mean", "input tok min", "input tok max", "output tok mean", "total tok mean", "total tok min",
            "total tok max", "calls / sheet", "Buildings-pass pages", "all-in CA$ mean", "DocIntel CA$ (flat)"]
    print(_md(by_group, cols))
    print()
    print(_md(overall, ["model", "sheets", "CA$ total", "CA$ mean", "CA$ min", "CA$ max", "total tok total",
                        "total tok mean", "total tok min", "total tok max", "Buildings-pass pages",
                        "all-in CA$ total", "DocIntel CA$ (flat)"]))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"overall": overall.to_dict("records"), "by_group": by_group.to_dict("records"),
                       "by_size": by_size.to_dict("records"), "by_discipline": by_disc.to_dict("records"),
                       "by_group_size": by_group_size.to_dict("records"),
                       "paired": [] if paired is None else paired.to_dict("records"),
                       "per_sheet": df.to_dict("records"), "docintel_cad_per_page": di}, fh, default=str, indent=1)
    print("report:", args.out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey")
    s.add_argument("roots", nargs="+")
    s.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--pool", action="append", required=True)
    s.add_argument("--per-group", type=int, default=30)
    s.add_argument("--seed", type=int, default=11)
    s.add_argument("--groups", default="scan_pdf,vector_text,vector_outline,raster_file")
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("make-scans")
    s.add_argument("--jobs", required=True)
    s.add_argument("--n", type=int, default=30)
    s.add_argument("--dpi", type=int, default=200)
    s.add_argument("--out-dir", required=True)
    s = sub.add_parser("report")
    s.add_argument("run_dirs", nargs="+")
    s.add_argument("--jobs", action="append", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--json", default="")
    s.add_argument("--docintel-cad-per-page", type=float, default=None,
                   help="EDDE's flat price per page to compare with; default: config.DOCINTEL_CUSTOM_CAD_PER_PAGE "
                        "(C$42.1125 per 1,000, as billed)")
    args = ap.parse_args(argv)
    if getattr(args, "docintel_cad_per_page", 0) is None:
        import config

        args.docintel_cad_per_page = config.DOCINTEL_CUSTOM_CAD_PER_PAGE
    return {"survey": cmd_survey, "select": cmd_select, "make-scans": cmd_make_scans,
            "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
