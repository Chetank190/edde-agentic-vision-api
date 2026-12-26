"""Read drawings with the vision agent and write EDDE-shaped workbooks.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\run_extract.py
        [--uids UHN-000015,UHN-000026 | --files a.pdf b.pdf | --jobs-csv jobs.csv] [--org uhn] [--limit 6]
        [--name edde_vision] [--edde-xlsx PATH] [--max-steps 10]

Output, in ``edde-vision/runs/<run>/`` (LIVE: one agent task per sheet, billed in CAD):
- ``<name>_vision_combined.xlsx``            everything the agent read, with ``vision_*`` audit columns
- ``<name>_vision_combined_dataclean.xlsx``  EDDE's 30 cleaned Echo columns
- ``<name>_vision_vs_edde.xlsx``             vision vs EDDE's cleaned workbook (and the hand label)
- ``<uid>_extract/``                         the agent's audit.jsonl and every image it was shown

A sheet is one page (the label's ``page``, else page 0). The org (for EDDE's site / author /
status rules) comes from the label, else ``--org``; with no org only the evidence rule runs.
"""

import argparse
import os
import sys
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

from bench.labels import load_labels, resolve_file  # noqa: E402
from edde_root import relocate  # noqa: E402
from extract import workbooks as wb  # noqa: E402
from extract import classification as cls_mod  # noqa: E402
from extract import jobwide, revision_table  # noqa: E402
from extract.cascade import ESCALATE, org_prompt_block, plan_for, should_escalate  # noqa: E402
from extract.clean import (FOLDER_ORDER, clean_answer, document_number_from_ocr, folder_date_orders, summary_from_ocr,  # noqa: E402
                           load_org_context, org_date_orders)
from extract.echo_rules import project_cell  # noqa: E402
from extract.evidence import verify_extract  # noqa: E402
from extract.schema import CLEANED_COLUMNS  # noqa: E402
from extract.text_digest import digest, ocr_digest, summary_words  # noqa: E402
from page_source import open_page  # noqa: E402
from sheet_kind import classify_page  # noqa: E402

DEFAULT_UIDS = "UHN-000014,UHN-000015,UHN-000017,UHN-000025,UHN-000032,UHN-000090"
DEFAULT_XLSX = os.path.join(config.EDDE_REFERENCE_ROOT, "edde_api_test_out", "cli", "edde_api_test",
                            "edde_api_test_combined_dataclean.xlsx")


MANIFEST = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test", "manifest.csv")
SOURCE_PDFS = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test", "source_pdfs")


DOCINTEL_CACHE = "docintel_cache"  # in the run folder: the Buildings pass's text per file (no Azure on --reclean)


def delta(after: dict, before: dict) -> dict:
    return {k: after[k] - before.get(k, 0) for k in after}


def docintel_line() -> str:
    """The run's Document Intelligence pages and their price (not in the vision ledger)."""
    n = cls_mod.docintel_pages_sent()
    return (f"document intelligence ({config.DOCINTEL_MODEL} model): {n} page(s) sent, "
            f"CA${n * config.DOCINTEL_CAD_PER_PAGE:.4f} at CA${config.DOCINTEL_CAD_PER_PAGE}/page "
            "(Buildings pass, sheets with no text layer)")


def manifest_labels(manifest: str = MANIFEST, source_dir: str = SOURCE_PDFS) -> dict:
    """Every sheet of the DocNumber test set as a label, so ``--uids`` can re-run any of them (a sheet
    a full run lost to an error, say). Empty when the test set is not on this machine."""
    import csv

    if not os.path.exists(manifest):
        return {}
    out = {}
    with open(manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            path = os.path.join(source_dir, r["org"], r["file"])
            if os.path.exists(path):
                out[r["uid"]] = {"uid": r["uid"], "file": path, "page": 0, "org": r["org"], "role": r.get("role", "text_layer"),
                                 "fields": {"document_number": r["label_document_number"] or None,
                                            "title": r["label_title"] or None,
                                            "disciplines": r.get("label_disciplines") or None}}
    return out


def random_sample(n: int, seed: int, orgs: list, exclude: set, manifest: str = MANIFEST,
                  source_dir: str = SOURCE_PDFS) -> list:
    """``n`` labelled sheets from the DocNumber test set, spread over ``orgs``: about one in six
    a scan (the evidence rule must leave scans alone), the rest sheets with a text layer.
    Returns label dicts (uid, file, page, org, role, fields), reproducible for a seed."""
    import csv
    import random

    with open(manifest, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["org"] in orgs and r["uid"] not in exclude
                and os.path.exists(os.path.join(source_dir, r["org"], r["file"]))]
    for r in rows:
        r.setdefault("role", "text_layer")  # the hold-out manifest has no role column (all text layers)
    rng = random.Random(seed)
    scans = [r for r in rows if r["role"] != "text_layer"]
    texts = [r for r in rows if r["role"] == "text_layer"]
    n_scan = min(len(scans), max(1, n // 6)) if n > 1 else 0
    picked = rng.sample(scans, n_scan)
    by_org = {o: [r for r in texts if r["org"] == o] for o in orgs}
    for lst in by_org.values():
        rng.shuffle(lst)
    order = [o for o in orgs if by_org[o]]
    while len(picked) < n and any(by_org[o] for o in order):
        for o in order:
            if by_org[o] and len(picked) < n:
                picked.append(by_org[o].pop())
    picked.sort(key=lambda r: (r["org"], r["uid"]))
    return [{"uid": r["uid"], "file": os.path.join(source_dir, r["org"], r["file"]), "page": 0, "org": r["org"],
             "role": r["role"],
             "fields": {"document_number": r["label_document_number"] or None, "title": r["label_title"] or None,
                        "disciplines": r.get("label_disciplines") or None}}
            for r in picked]


def jobs_from_csv(path: str, default_org: str = "") -> list:
    """``(path, page, org, uid)`` jobs from a CSV with columns path, uid, org, page (org and page
    optional). The org may differ per row: each org's context is loaded once, as with labels.
    A Unique ID names the sheet's folder in the run, so a repeated one is refused."""
    import csv

    jobs, seen = [], set()
    with open(path, encoding="utf-8-sig") as fh:
        for n, r in enumerate(csv.DictReader(fh), 2):
            f = (r.get("path") or "").strip()
            uid = (r.get("uid") or "").strip() or os.path.splitext(os.path.basename(f))[0]
            if not f:
                raise ValueError(f"{path} line {n}: no path")
            if uid in seen:
                raise ValueError(f"{path} line {n}: Unique ID {uid!r} twice (each sheet needs its own)")
            seen.add(uid)
            org = (r.get("org") or "").strip() or default_org
            jobs.append((os.path.abspath(f), int((r.get("page") or "0").strip() or 0), org, uid))
    return jobs


def add_discipline_labels(all_labels: dict, manifest: str = MANIFEST) -> None:
    """Echo's own ``Disciplines`` of every manifest sheet, into the labels' fields."""
    import csv

    if not os.path.exists(manifest):
        return
    with open(manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            lab = all_labels.get(r["uid"])
            if lab is not None and r.get("label_disciplines"):
                lab.setdefault("fields", {}).setdefault("disciplines", r["label_disciplines"])


def read_of(page, path, page_no, org, uid, answer, status, error, steps, seconds, usage, text,
            sheet_kind=None, plan_label="", escalated=False) -> dict:
    """What one sheet's read is made of, with the page facts the workbooks need (the page itself
    is closed by the time the cleaning runs)."""
    from types import SimpleNamespace

    meta = SimpleNamespace(width=page.width, height=page.height, kind=page.kind, has_text=page.has_text)
    words = page.pdf_page.get_text("words") if page.kind == "pdf" and page.has_text else None
    table = revision_table.read(page.pdf_page) if page.kind == "pdf" and page.has_text else None
    kind_summary = sheet_kind.summary() if sheet_kind is not None and hasattr(sheet_kind, "summary") else (sheet_kind or {})
    return {"path": path, "page_no": page_no, "org": org, "uid": uid, "answer": answer, "status": status,
            "error": error, "steps": steps, "seconds": seconds, "usage": usage, "text": text, "meta": meta,
            "words": words, "revision_table": table, "evidence": verify_extract(answer, page, text),
            "sheet_kind": kind_summary, "plan_label": plan_label, "escalated": escalated}


def read_sheet(client, settings, path, page_no, org, uid, org_ctx, org_cls_one, sheet_dir, *,
               route="always_agent", max_steps=10, esc_client=None):
    """One sheet through the agent (LIVE): open the page, route it by kind, run ``extract_all`` and,
    when the plan asks, the escalate pass (on ``esc_client`` when given). Returns ``(read, result)``:
    the ``read_of`` dict (its ``usage`` is what this sheet added to the ledger) and the TaskResult kept."""
    from agent.loop import run_task

    before = client.ledger.summary()
    with open_page(path, page_no) as page:
        text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
        kind = classify_page(page)
        plan = plan_for(kind, route)
        # max_steps overrides the plan's step cap (both passes)
        steps_cap = max_steps if max_steps else plan.max_steps
        discs = []
        if org_cls_one is not None and getattr(org_cls_one, "taxonomy", None) is not None:
            discs = sorted(getattr(org_cls_one.taxonomy, "valid_disciplines", ()) or (), key=str.casefold)
        org_block = org_prompt_block(org_ctx, disciplines=discs)
        # a scan's OCR text as a hint (config.VISION_OCR_HINT, learning/35): the page the Buildings pass would send
        # anyway, through the same cache, so it is billed once
        ocr = ""
        words = ""
        if config.VISION_OCR_HINT and not page.has_text and int(page_no or 0) == 0:
            ocr = ocr_digest(cls_mod.docintel_text(path)[0])
        elif config.VISION_SUMMARY_WORDS and not page.has_text and int(page_no or 0) == 0:
            words = summary_words(cls_mod.docintel_text(path)[0])
        res = run_task(
            client, page, "extract_all", sheet_dir,
            max_steps=min(steps_cap, plan.max_steps) if route != "always_agent" else steps_cap,
            tile_max_px=settings.caps.tile_max_px,
            text_digest=digest(text, max_chars=plan.digest_chars) if page.has_text else "",
            overview_max_px=plan.overview_max_px,
            overview_detail=plan.overview_detail,
            org_context=org_block,
            ocr_text=ocr,
            summary_words=words,
        )
        escalated = False
        plan_label = plan.label + ("+ocr" if ocr else "") + ("+words" if words else "")
        if should_escalate(plan, res.answer, res.status, other_model=esc_client is not None,
                           text=text if page.has_text else ""):
            escalated = True
            res2 = run_task(
                esc_client or client, page, "extract_all", os.path.join(sheet_dir, "escalate"),
                max_steps=steps_cap,
                tile_max_px=settings.caps.tile_max_px,
                text_digest=digest(text, max_chars=ESCALATE.digest_chars) if page.has_text else "",
                overview_max_px=ESCALATE.overview_max_px,
                overview_detail=ESCALATE.overview_detail,
                org_context=org_block,
                ocr_text=ocr,
                summary_words=words,
            )
            # keep the escalate answer when it submitted; otherwise keep the first
            at = f"@{esc_client.settings.vision.deployment}" if esc_client else ""
            if res2.status in ("submitted", "no_submit") and res2.answer:
                res = res2
                plan_label = f"{plan_label}+{ESCALATE.label}{at}"
            else:
                plan_label = f"{plan_label}+escalate_failed{at}"
        usage = delta(client.ledger.summary(), before)
        read = read_of(page, path, page_no, org, uid, res.answer, res.status, res.error, res.steps,
                       res.seconds, usage, text, sheet_kind=kind, plan_label=plan_label, escalated=escalated)
    return read, res


def _folder_of(r) -> str:
    """The folder a read's file sits in (``rel`` on the server, ``path`` in a run), ``/``-separated."""
    where = str(r.get("rel") or r.get("path") or "").replace("\\", "/")
    return where.rsplit("/", 1)[0] if "/" in where else ""


def date_orders(reads) -> dict:
    """Per org (key ``org``), the date order learned from the reads' own unambiguous printed dates
    (``org_date_orders``); per folder of an org (key ``(org, folder)``), the order that folder's sheets agree on,
    two-digit years included (``folder_date_orders``). Only ``org``, ``answer`` and ``rel`` / ``path`` are used."""
    printed: dict = {}
    by_folder: dict = {}
    for r in reads:
        a = r["answer"] or {}
        dates = [a.get("issue_date_printed"), a.get("revision_date_printed")]
        printed.setdefault(r["org"], []).extend(dates)
        by_folder.setdefault((r["org"], _folder_of(r)), []).extend(dates)
    out = dict(org_date_orders(printed))
    out.update(folder_date_orders(by_folder))
    return out


def order_of(orders: dict, r) -> Optional[str]:
    """The date order for one read: its org's, else its folder's as ``folder:DMY`` (``clean.resolve_date`` uses
    that one only for dates that are day-or-month-first; learning/35)."""
    if orders.get(r["org"]):
        return orders[r["org"]]
    folder = orders.get((r["org"], _folder_of(r)))
    return FOLDER_ORDER + folder if folder else None


def ocr_for_unchecked_summary(cleaned, r) -> None:
    """A sheet with no usable text layer whose summary had nothing to check against (``proof`` vision_fields:
    the Buildings pass did not need its Read text) gets that text, one Read page cached as the pass's, and its
    summary is checked against it (``summary_from_ocr``). Only the summary: the Document #, Buildings and
    Disciplines are left as they are. ``config.SUMMARY_OCR`` (``EDDE_VISION_SUMMARY_OCR=0``) turns it off;
    ``EDDE_VISION_DOCINTEL=0`` / ``--no-docintel`` (no live Read) leave only what the cache already has."""
    ev = r.get("evidence") or {}
    if (not config.SUMMARY_OCR or not r.get("path") or not r.get("answer")
            or (ev.get("has_text") and not ev.get("text_incomplete"))
            or (cleaned.summary_check or {}).get("proof") != "vision_fields"):
        return
    ocr = cls_mod.docintel_page_text(r["path"])
    if ocr.strip():
        summary_from_ocr(cleaned, r["answer"], ocr)


def add_printed_rooms(cleaned, r) -> None:
    """A vector sheet's summary gets a sentence naming the rooms its tags print (``summary_claims.room_sentence``):
    read from the PDF's room-tag layers, so printed. A scan, a sheet without layers or without a summary: nothing.
    ``config.SUMMARY_ROOMS`` (``EDDE_VISION_SUMMARY_ROOMS=0``) turns it off."""
    path = r.get("path") or ""
    summary = cleaned.values.get("summary")
    if (not config.SUMMARY_ROOMS or not summary or not path.lower().endswith(".pdf")
            or not (r.get("evidence") or {}).get("has_text")):
        return
    import fitz

    from extract.summary_claims import room_sentence
    from model3d.rooms import printed_room_names
    try:
        with fitz.open(path) as doc:
            if not doc.get_ocgs():
                return
            names = printed_room_names(doc[int(r.get("page_no") or 0)])
    except Exception:  # noqa: BLE001 - a summary stays as it is
        return
    extra = room_sentence(names, summary)
    if extra:
        cleaned.values["summary"] = f"{summary.rstrip()} {extra}"
        cleaned.notes.append(f"summary: room names from the sheet's tags ({len(names)})")


def row_pair(r, org_ctx, order, run_id, model, engine=None, org_cls_one=None, job=None):
    """One read cleaned (with its org's date ``order``) and classified: ``(raw row, cleaned row, Cleaned)``.
    ``job``: the job folder's name, for Echo's Jobs column (the server entry gives it)."""
    cleaned = clean_answer(r["answer"], r["evidence"], r["text"], org_ctx, order, pdf_words=r.get("words"),
                           file_stem=os.path.splitext(os.path.basename(r["path"] or ""))[0],
                           revision_table=r.get("revision_table"))
    cls = None
    if engine is not None and engine.ready and r["answer"]:
        v = cleaned.values
        cls = cls_mod.classify_read(
            engine, org_cls_one, cleaned_values=v,
            project_text=project_cell(v.get("project_number"), v.get("project_name")), pdf_text=r["text"],
            has_text=bool(r["evidence"].get("has_text")), text_incomplete=bool(r["evidence"].get("text_incomplete")),
            path=r["path"])
        # a scan the Buildings pass sent to Read has OCR text: check its Document # and its summary against it
        # (no new call)
        if cls.get("classification_docintel") in ("sent", "cache"):
            ocr = cls_mod.docintel_page_text(r["path"])
            document_number_from_ocr(cleaned, ocr)
            summary_from_ocr(cleaned, r["answer"], ocr)
    # a scan the pass did not need to Read: its summary still gets the Read text to be checked against
    ocr_for_unchecked_summary(cleaned, r)
    add_printed_rooms(cleaned, r)
    raw = wb.raw_row(path=r["path"], page=r["meta"], answer=r["answer"], status=r["status"],
                     error=r["error"], steps=r["steps"], seconds=r["seconds"], usage=r["usage"],
                     evidence=r["evidence"], cleaned=cleaned, model=model, run_id=run_id,
                     org=r["org"], page_number=r["page_no"], cls=cls,
                     sheet_kind=r.get("sheet_kind"), plan_label=r.get("plan_label") or "",
                     escalated=bool(r.get("escalated")))
    clean = wb.cleaned_row(path=r["path"], page=r["meta"], cleaned=cleaned, page_number=r["page_no"], cls=cls,
                           job=job)
    return raw, clean, cleaned


def assemble(reads, orgs, run_id, model, engine=None, org_cls=None):
    """Clean every read and build the rows. The org's date order is learned from the run's own
    unambiguous dates first (``date_orders``), so the same function serves a live run and a
    re-clean of a finished one."""
    orders = date_orders(reads)
    raw_rows, clean_rows, cleaneds = [], [], []
    for r in reads:
        one_cls = org_cls[r["org"]] if engine is not None and engine.ready and r["answer"] else None
        raw, clean, cleaned = row_pair(r, orgs[r["org"]], order_of(orders, r), run_id, model, engine, one_cls)
        raw_rows.append(raw)
        clean_rows.append(clean)
        cleaneds.append(cleaned)
    jobwide.apply([job_row(_folder_of(r), c.values, r["evidence"], raw, clean)
                   for r, c, raw, clean in zip(reads, cleaneds, raw_rows, clean_rows)],
                  jobwide.org_project_names(orgs))
    return raw_rows, clean_rows, orders, cleaneds


def is_scan(evidence) -> bool:
    """No usable text layer: a scan, or text drawn as outlines (``text_incomplete``)."""
    ev = evidence or {}
    return not ev.get("has_text") or bool(ev.get("text_incomplete"))


def job_row(folder, values, evidence, raw, clean) -> "jobwide.JobRow":
    """One sheet for the job-wide checks (``extract/jobwide.py``)."""
    v = values or {}
    return jobwide.JobRow(folder=folder, number=v.get("project_number"), name=v.get("project_name"),
                          scan=is_scan(evidence), raw=raw, clean=clean)


def add_manifest_labels(all_labels: dict, manifest: str = MANIFEST) -> bool:
    """The Document # / title answer keys of EDDE_DocNumber_Test (beside edde-api) for sheets without a label
    file. False when that folder is not on this machine: a re-clean then scores only the labelled sheets."""
    import csv

    if not os.path.isfile(manifest):
        print(f"no {manifest}: re-clean without the EDDE_DocNumber_Test answer keys")
        return False
    with open(manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            all_labels.setdefault(r["uid"], {"uid": r["uid"], "fields": {
                "document_number": r["label_document_number"] or None, "title": r["label_title"] or None}})
    return True


def reclean(args, all_labels) -> int:
    """Rebuild the workbooks of a finished run from its stored answers: no Azure call, no cost.
    Use it after a change to the cleaning rules (the answers are the raw file's JSON column)."""
    import glob
    import json

    src = glob.glob(os.path.join(args.reclean, "*_vision_combined.xlsx"))
    if not src:
        print(f"no *_vision_combined.xlsx in {args.reclean}")
        return 2
    # the run's own Document Intelligence text, never a new call (a run from before 2026-11-27 has none kept:
    # its scans re-classify without that text)
    cls_mod.configure_docintel(os.path.join(args.reclean, DOCINTEL_CACHE), live=False)
    old = pd.read_excel(src[0], dtype=str)
    reads, orgs, org_cls = [], {}, {}
    engine = None if args.no_classify else cls_mod.load_engine()
    if engine is not None:
        print("classification engine:", engine.summary)
    for _, o in old.iterrows():
        org = o.get("vision_org") if isinstance(o.get("vision_org"), str) else ""
        if org not in orgs:
            orgs[org] = load_org_context(org)
            if engine is not None:
                org_cls[org] = cls_mod.load_org_classify(org, engine)
                print("org classification:", org_cls[org].summary)
        answer = json.loads(o["vision_answer_json"]) if isinstance(o.get("vision_answer_json"), str) else None
        path, page_no = relocate(o["Image Path"]), int(float(o.get("Page") or 0))
        usage = {"cad": float(o.get("vision_cad") or 0), "input_tokens": float(o.get("vision_prompt_tokens") or 0),
                 "cached_tokens": float(o.get("vision_cached_tokens") or 0),
                 "output_tokens": float(o.get("vision_completion_tokens") or 0)}
        with open_page(path, page_no) as page:
            text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
            reads.append(read_of(page, path, page_no, org, o["Unique ID"], answer, o.get("vision_status"),
                                 o.get("vision_error"), int(float(o.get("vision_steps") or 0)),
                                 float(o.get("vision_seconds") or 0), usage, text))
    run_id = str(old["vision_run_id"].iloc[0]) + "+reclean"
    raw_rows, clean_rows, orders, _ = assemble(reads, orgs, run_id, str(old["vision_model"].iloc[0]), engine, org_cls)
    out_dir = args.reclean.rstrip("\\/") + "_reclean"
    os.makedirs(out_dir, exist_ok=True)
    add_discipline_labels(all_labels)
    paths, raw, clean, cmp = write_all(out_dir, args.name, raw_rows, clean_rows,
                                       args.edde_xlsx, all_labels,
                                       {"note": "reclean: no new Azure calls"},
                                       [o.summary for o in orgs.values()] + [o.summary for o in org_cls.values()])
    print("org date orders learned:", orders)
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


def write_all(run_dir, name, raw_rows, clean_rows, edde_path, labels, ledger_summary, org_summaries):
    raw = wb.frame(raw_rows, wb.RAW_COLUMNS)
    clean = wb.frame(clean_rows, CLEANED_COLUMNS).sort_values("Unique ID", kind="stable")  # EDDE sorts by Unique ID
    paths = {
        "raw": os.path.join(run_dir, f"{name}_vision_combined.xlsx"),
        "clean": os.path.join(run_dir, f"{name}_vision_combined_dataclean.xlsx"),
        "compare": os.path.join(run_dir, f"{name}_vision_vs_edde.xlsx"),
    }
    raw.to_excel(paths["raw"], index=False)
    clean.to_excel(paths["clean"], index=False)
    edde = pd.read_excel(edde_path, dtype=str) if edde_path and os.path.exists(edde_path) else None
    cmp = wb.compare_frame(clean, edde, labels)
    org_of = {r["Unique ID"]: r.get("vision_org") for r in raw_rows}
    with pd.ExcelWriter(paths["compare"]) as xw:
        wb.label_summary(cmp, org_of).to_excel(xw, sheet_name="vs_labels", index=False)
        wb.agreement_summary(cmp).to_excel(xw, sheet_name="agreement", index=False)
        cmp.to_excel(xw, sheet_name="compare", index=False)
        raw[["Unique ID", "vision_org", "Summary", "vision_summary_status", "vision_summary_unsupported",
             "Key Details", "vision_key_details_unprinted"]].merge(
            clean[["Unique ID", "Summary"]].rename(columns={"Summary": "Summary (cleaned)"}),
            on="Unique ID", how="left").to_excel(xw, sheet_name="summaries", index=False)
        pd.DataFrame([{**ledger_summary}]).to_excel(xw, sheet_name="ledger", index=False)
        pd.DataFrame(org_summaries).to_excel(xw, sheet_name="org_context", index=False)
    return paths, raw, clean, cmp


def build_3d_for_run(jobs, run_dir: str, config_ini: Optional[str] = None, force: bool = False):
    """2D -> 3D for a run's drawings when config.ini says ``[MODEL3D] enabled = 1``, or ``force``
    (``--model3d``) (model3d/pipeline.py): after the workbooks, into ``<run>/3d`` (or ``output_dir``).
    Each drawing is named by its path below the folder all of them share, so two sheets of one name in
    two jobs stay apart. Returns its summary, None when off."""
    from model3d import pipeline as model3d
    settings = model3d.read_settings(config_ini or os.path.join(config.VISION_ROOT, "config.ini"))
    if force:
        settings.enabled = True
    if not settings.enabled:
        return None
    paths = list(dict.fromkeys(os.path.abspath(path) for path, _page, _org, _uid in jobs))
    root = os.path.commonpath([os.path.dirname(p) for p in paths]) if paths else ""
    drawings = [(p, os.path.relpath(p, root).replace(os.sep, "/")) for p in paths]
    out = model3d.output_root(settings, os.path.join(run_dir, "3d"), os.path.basename(os.path.normpath(run_dir)))
    try:
        return model3d.build_drawings(drawings, out, settings)
    except Exception as exc:  # noqa: BLE001 - the workbooks are written; 3D never fails a run
        print(f"3D: stopped ({type(exc).__name__}: {exc}); the workbooks are complete")
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--uids", default="")
    ap.add_argument("--files", nargs="*", default=[])
    ap.add_argument("--jobs-csv", default="", metavar="CSV",
                    help="sheets to read, one row each: path, uid, org (may differ per row), page (default 0); "
                         "other columns are ignored (scripts/cost_study.py select writes one)")
    ap.add_argument("--org", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--name", default="edde_vision")
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="N random labelled sheets from EDDE_DocNumber_Test (uhn, mbs, cn_tower), seeded")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--exclude", default="", help="comma-separated Unique IDs the random sample must skip")
    ap.add_argument("--orgs", default="uhn,mbs,cn_tower")
    ap.add_argument("--manifest", default=MANIFEST, help="labelled sheets for --random / --uids")
    ap.add_argument("--source-dir", default=SOURCE_PDFS, help="their PDFs, as <dir>/<org>/<file>")
    ap.add_argument("--reclean", default="", metavar="RUN_DIR",
                    help="rebuild the workbooks of a finished run from its stored answers (no Azure, no cost)")
    ap.add_argument("--edde-xlsx", default=None, help="EDDE's cleaned workbook to compare with")
    ap.add_argument("--no-classify", action="store_true",
                    help="leave Disciplines / Buildings as None Assigned (skips the model and the org fetches)")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--model3d", action="store_true",
                    help="build 2D -> 3D models after the workbooks for this run, whatever config.ini [MODEL3D] says")
    # always_agent since 2026-11-20 (learning/17): the cheap first pass lost the revision columns
    # (167 sheets, luna: Revision Number 120-124 / Date 107-112 over three auto runs, 130 / 121 on
    # the full route; hold-out, terra: 27 / 17 -> 32 / 21, nothing lost) and saved no money
    ap.add_argument("--route", default="always_agent",
                    help="extract cascade: always_agent|auto|cheap_first (default always_agent)")
    ap.add_argument("--save-every", type=int, default=1, metavar="N",
                    help="rebuild the workbooks every N sheets (and at the end); 1 = after every sheet")
    ap.add_argument("--labels-dir", default=config.LABELS_DIR)
    ap.add_argument("--escalate-deployment", default="", metavar="NAME",
                    help="escalate pass on another deployment (luna first, gpt-5.6-terra after): every sheet whose "
                         "first pass leaves Document # or the title blank, scans included")
    ap.add_argument("--escalate-api", default="", help="chat|responses for that deployment (default: the first's)")
    ap.add_argument("--no-docintel", action="store_true",
                    help="never send a page to Document Intelligence (the Buildings pass on sheets with no text "
                         f"layer; CA${config.DOCINTEL_CAD_PER_PAGE} a page on the {config.DOCINTEL_MODEL} model)")
    args = ap.parse_args(argv)
    # a run's log is a file more often than a console: write each sheet's line when it happens (a
    # block-buffered log lagged ~50 sheets behind the run on 2026-11-19)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)

    all_labels = {l["uid"]: l for l in load_labels(args.labels_dir)}
    if args.reclean:
        add_manifest_labels(all_labels)
        return reclean(args, all_labels)

    settings = config.load_settings()
    if not settings.vision.configured:
        print("Azure vision deployment not configured (edde-vision/.env).")
        return 2

    jobs = []  # (path, page, org, uid)
    if args.random:
        sample = random_sample(args.random, args.seed, [o for o in args.orgs.split(",") if o],
                               exclude=set(DEFAULT_UIDS.split(",")) | {u for u in args.exclude.split(",") if u},
                               manifest=args.manifest, source_dir=args.source_dir)
        all_labels.update({l["uid"]: l for l in sample})
        for lab in sample:
            jobs.append((lab["file"], 0, args.org or lab["org"], lab["uid"]))
        print("random sample:", ", ".join(f"{l['uid']}({l['org']},{l['role']})" for l in sample))
    elif args.jobs_csv:
        jobs = jobs_from_csv(args.jobs_csv, default_org=args.org)
    elif args.files:
        for f in args.files:
            jobs.append((os.path.abspath(f), 0, args.org, os.path.splitext(os.path.basename(f))[0]))
    else:
        from_manifest = manifest_labels(args.manifest, args.source_dir)
        for uid in [u for u in (args.uids or DEFAULT_UIDS).split(",") if u]:
            lab = all_labels.get(uid) or from_manifest.get(uid)
            if lab is not None and uid not in all_labels:
                all_labels[uid] = lab
            if lab is None:
                print(f"skip {uid}: no label in {args.labels_dir}")
                continue
            jobs.append((resolve_file(lab), lab.get("page", 0), args.org or lab.get("org", ""), uid))
    if args.limit:
        jobs = jobs[: args.limit]
    if not jobs:
        print("Nothing to read.")
        return 2

    from agent.client import VisionClient
    from agent.loop import new_run_dir

    run_dir = new_run_dir(config.RUNS_DIR, "extract")
    run_id = os.path.basename(run_dir)
    # each file at most once, its text kept for --reclean (assemble() re-classifies every row on each save)
    cls_mod.configure_docintel(os.path.join(run_dir, DOCINTEL_CACHE), live=not args.no_docintel)
    client = VisionClient(settings, run_id=run_id)
    v = settings.vision
    # the vision_model column names the deployment, plus the API when it is not the default chat one
    model_label = v.deployment if v.api == "chat" else f"{v.deployment}+{v.api}"
    print(f"vision: deployment={v.deployment} model={v.model} api={v.api} "
          f"reasoning={v.reasoning_effort or 'default'} CAD/1M cached/uncached/output="
          f"{v.rates.cached_input}/{v.rates.uncached_input}/{v.rates.output}")
    # luna first, terra after: a second client on the same ledger (each call priced at its own model's rates)
    esc_client = None
    if args.escalate_deployment:
        esc_settings = config.with_deployment(settings, args.escalate_deployment, api=args.escalate_api)
        esc_client = VisionClient(esc_settings, ledger=client.ledger, run_id=run_id)
        e = esc_settings.vision
        esc_label = e.deployment if e.api == "chat" else f"{e.deployment}+{e.api}"
        model_label = f"{model_label}>{esc_label}"
        print(f"escalate: deployment={e.deployment} model={e.model} api={e.api} CAD/1M cached/uncached/output="
              f"{e.rates.cached_input}/{e.rates.uncached_input}/{e.rates.output}")
    orgs, reads, org_cls = {}, [], {}
    add_discipline_labels(all_labels)
    engine = None if args.no_classify else cls_mod.load_engine()
    if engine is not None:
        print("classification engine:", engine.summary)
    edde_path = args.edde_xlsx or (None if (args.random or args.jobs_csv) else DEFAULT_XLSX)
    for n, (path, page_no, org, uid) in enumerate(jobs, 1):
        if org not in orgs:
            orgs[org] = load_org_context(org)
            print("org context:", orgs[org].summary)
            if engine is not None:
                org_cls[org] = cls_mod.load_org_classify(org, engine)
                print("org classification:", org_cls[org].summary)
        read, res = read_sheet(client, settings, path, page_no, org, uid, orgs[org], org_cls.get(org),
                               os.path.join(run_dir, f"{uid}_extract"), route=args.route,
                               max_steps=args.max_steps, esc_client=esc_client)
        reads.append(read)
        # offline: rebuild the workbooks every --save-every sheets (default every sheet) and at the end, so a
        # stopped run keeps its rows. A rebuild cleans and writes every row so far: with 150+ sheets it takes
        # longer than the Azure call, so a full-set run uses --save-every 10 (each answer is in audit.jsonl)
        if args.save_every <= 1 or n % args.save_every == 0 or n == len(jobs):
            raw_rows, clean_rows, orders, cleaneds = assemble(reads, orgs, run_id, model_label,
                                                               engine, org_cls)
            paths, raw, clean, cmp = write_all(run_dir, args.name, raw_rows, clean_rows, edde_path, all_labels,
                                               {**client.ledger.summary(),
                                                "docintel_pages": cls_mod.docintel_pages_sent()},
                                               [o.summary for o in orgs.values()] + [o.summary for o in org_cls.values()])
            shown, shown_cleaned = clean_rows[-1], cleaneds[-1]
        else:
            _rows, one, _orders, one_cleaned = assemble(reads[-1:], orgs, run_id, model_label,
                                                       engine, org_cls)
            shown, shown_cleaned = one[-1], one_cleaned[-1]
        print(f"[{n}/{len(jobs)}] {uid}: {res.status} steps={res.steps} CA${reads[-1]['usage']['cad']:.4f} "
              f"doc#={shown['Document #']!r} disc={shown['Disciplines']!r} "
              f"bldg={shown['Buildings']!r} blanked={len(shown_cleaned.blanked)} "
              f"fixed={len(shown_cleaned.notes)} summary={shown_cleaned.summary_check.get('status')}")
    if orders:
        print("org date orders learned in this run:", orders)
    print("vision ledger:", client.ledger.summary())
    print(docintel_line())
    for k, v in paths.items():
        print(f"{k}: {v}")
    if not cmp.empty:
        ls = wb.label_summary(cmp, {r["Unique ID"]: r.get("vision_org") for r in raw_rows})
        if not ls.empty:
            print(ls.to_string(index=False))
        if args.edde_xlsx or not args.random:
            print(wb.agreement_summary(cmp).to_string(index=False))
    build_3d_for_run(jobs, run_dir, force=args.model3d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
