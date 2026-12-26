"""A terra read of the sheets of a server job where two luna reads disagree (learning/17's arbitration, on the work
folder of ``edde_server_entry``; learning/35).

    veede-api\\Scripts\\python.exe edde-vision\\extract\\job_arbitrate.py WORK_DIR OLDER_CLEAN.xlsx --config CONFIG_INI
        [--deployment gpt-5.6-terra] [--api ""] [--workers 3] [--dry-run]

WORK_DIR is a job's work folder (``EDDE_INPUT_DIR``), read to the end and its workbooks written. OLDER_CLEAN.xlsx is
the cleaned workbook of an earlier full read of the same sheets. A sheet is read again on ``--deployment`` when a
field group differs between the two cleaned rows (punctuation and letter case aside; a title by its wording; a project
by its number) or when its title is only the owner's / project's name (the TITLE box of a vendor form). That read's
fields replace the stored read's for those groups only: what both reads agree on stays. The merged read is appended
to ``reads.jsonl`` (the last read of a drawing wins) and the sheet's stored rows are removed, so the next run of
``edde_server_entry`` on WORK_DIR (nothing left to read: no Azure call) writes the workbooks again.

Why: on the 167 labelled sheets of learning/17, terra was right more often than luna on exactly the sheets where two
luna reads disagreed; SO-20260397's Honeywell sheets gave the hospital as the title in one read and CONTROL SYSTEM
No. n in the other.
"""

import argparse
import datetime as dt
import difflib
import json
import os
import re
import shutil
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional

VISION = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if VISION not in sys.path:
    sys.path.insert(0, VISION)

import config  # noqa: E402

# group -> the answer fields a terra read replaces (the revision fields come from one revision row: together)
FIELDS = {
    "document": ("document_number",),
    "title": ("title",),
    "issue_date": ("issue_date_printed", "issue_date_iso", "date_format_printed"),
    "revision": ("revision_number", "revision_date_printed", "revision_date_iso", "revision_name",
                 "revision_status"),
    "project": ("project_number", "project_name"),
    "site": ("site", "client"),
}
_EMPTY = ("NONE ASSIGNED", "0000-00-00")


def key(value) -> str:
    """Letters and digits only, upper case; the cleaned file's blanks as ``""``."""
    s = "" if value is None or (isinstance(value, float) and value != value) else str(value).upper()
    for e in _EMPTY:
        s = s.replace(e, "")
    return re.sub(r"[^A-Z0-9]", "", s)


def _project_number(cell) -> str:
    return key(str(cell or "").split(" - ", 1)[0])


def title_differs(a, b, ratio: float = 0.8) -> bool:
    """One title blank and the other not, or the wording differs (``argmt.`` vs ``armgt.`` does not)."""
    ta, tb = str(a or "").strip().upper(), str(b or "").strip().upper()
    if not key(ta) or not key(tb):
        return bool(key(ta)) != bool(key(tb))
    return difflib.SequenceMatcher(None, ta, tb).ratio() < ratio


def title_is_owner(answer: dict) -> bool:
    """The title is the project's / client's / site's name (or most of it), not the sheet's own heading."""
    t = key((answer or {}).get("title"))
    if not t:
        return False
    owners = {key(answer.get(f)) for f in ("project_name", "client", "site")} - {""}
    return any(t == o or (o.startswith(t) and len(t) >= 0.6 * len(o)) for o in owners)


def disputed_groups(row_a: dict, row_b: dict, answer_b: Optional[dict] = None) -> List[str]:
    """The groups of one sheet a third read should settle, from two cleaned rows (and the base read's answer)."""
    out = []
    if key(row_a.get("Document #")) != key(row_b.get("Document #")):
        out.append("document")
    if title_differs(row_a.get("Description"), row_b.get("Description")) or title_is_owner(answer_b or {}):
        out.append("title")
    if key(row_a.get("Creation Date")) != key(row_b.get("Creation Date")):
        out.append("issue_date")
    if any(key(row_a.get(c)) != key(row_b.get(c)) for c in ("Revision Number", "Revision Date")):
        out.append("revision")
    if _project_number(row_a.get("Project")) != _project_number(row_b.get("Project")):
        out.append("project")
    if key(row_a.get("Site")) != key(row_b.get("Site")):
        out.append("site")
    return out


def _blank(value) -> bool:
    return value is None or not str(value).strip() or str(value).strip().upper() in ("NONE", "NULL", "N/A")


def merge(base: dict, other: Optional[dict], groups) -> dict:
    """``base`` with ``other``'s fields for ``groups``; ``base`` alone when ``other`` is missing. A group the third read
    left blank keeps the base's values: not reading a value is no proof the value is wrong (SO-20260397 GEN-07463: both
    luna reads gave the mark R, terra's revision row came back empty and took it away)."""
    out = dict(base or {})
    if other:
        for g in groups:
            if all(_blank(other.get(f)) for f in FIELDS[g]) and not all(_blank(out.get(f)) for f in FIELDS[g]):
                continue
            for f in FIELDS[g]:
                out[f] = other.get(f)
    return out


def remerge(work_dir: str, base_reads: str) -> int:
    """Merge the stored third reads again (``merge`` as it is now) onto the base reads in ``base_reads`` (the
    ``reads.jsonl`` from before the arbiter run): no Azure call. Returns the number of reads appended."""
    import edde_server_entry as ese

    state = ese.State(work_dir)
    base: Dict[str, dict] = {}
    with open(base_reads, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("rel") and rec.get("answer") is not None:
                base[rec["rel"]] = rec
    n = 0
    for rel, rec in state.reads().items():
        arb = rec.get("arbiter")
        if not arb or rel not in base:
            continue
        answer = merge(base[rel]["answer"], arb.get("answer"), arb.get("groups") or [])
        if answer != rec["answer"]:
            new = dict(rec, answer=answer, read_at=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
            state.add_read(new)
            try:
                os.remove(os.path.join(state.root, "rows", ese._key(rel) + ".json"))
            except FileNotFoundError:
                pass
            n += 1
    return n


def add_usage(*parts: dict) -> dict:
    keys = {k for p in parts for k in (p or {})}
    return {k: round(sum(float((p or {}).get(k) or 0) for p in parts), 6) for k in keys}


def picks(older_clean: str, work_dir: str, records: Dict[str, dict]) -> Dict[str, List[str]]:
    """``{rel: groups}`` for the sheets of WORK_DIR that need a third read."""
    import pandas as pd

    job = os.path.basename(os.path.normpath(work_dir))
    a = {r["Unique ID"]: r for r in pd.read_excel(older_clean, dtype=str).to_dict("records")}
    b = {r["Unique ID"]: r for r in
         pd.read_excel(os.path.join(work_dir, f"{job}_combined_dataclean.xlsx"), dtype=str).to_dict("records")}
    out = {}
    for rel, rec in records.items():
        uid = rec.get("uid")
        if uid in a and uid in b:
            groups = disputed_groups(a[uid], b[uid], rec.get("answer"))
            if groups:
                out[rel] = groups
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work_dir")
    ap.add_argument("older_clean")
    ap.add_argument("--config", required=True, help="the job's config.ini (EDDE_CONFIG_INI)")
    ap.add_argument("--deployment", default="gpt-5.6-terra")
    ap.add_argument("--api", default="", help="chat|responses; empty = the .env API")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="list the sheets and groups; no Azure call")
    ap.add_argument("--remerge", metavar="BASE_READS",
                    help="merge the stored third reads again onto this reads.jsonl (from before the arbiter run); "
                         "no Azure call")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if args.remerge:
        print(f"reads merged again: {remerge(args.work_dir, args.remerge)}")
        return 0

    import edde_server_entry as ese

    state = ese.State(args.work_dir)
    records = state.reads()
    todo = picks(args.older_clean, args.work_dir, records)
    per_group: Dict[str, int] = {}
    for gs in todo.values():
        for g in gs:
            per_group[g] = per_group.get(g, 0) + 1
    print(f"sheets: {len(records)}; to read again: {len(todo)}; per group: {per_group}")
    if args.dry_run:
        for rel, gs in todo.items():
            print(f"  {records[rel]['uid']}: {', '.join(gs)}")
        return 0

    from agent.client import VisionClient
    from agent.loop import run_task
    from extract import classification as cls_mod
    from extract.cascade import ESCALATE, org_prompt_block
    from extract.clean import load_org_context
    from extract.run_extract import delta
    from extract.text_digest import digest
    from page_source import open_page

    settings = config.with_deployment(config.load_settings(), args.deployment, api=args.api)
    run_id = "arbiter-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    org = ese.read_run_config(args.config)["org"]
    engine = cls_mod.load_engine(os.path.abspath(args.config))
    org_ctx = load_org_context(org, os.path.abspath(args.config))
    org_cls = cls_mod.load_org_classify(org, engine)
    discs = sorted(getattr(getattr(org_cls, "taxonomy", None), "valid_disciplines", ()) or (), key=str.casefold)
    org_block = org_prompt_block(org_ctx, disciplines=discs)
    local = threading.local()
    v = settings.vision
    label = f"{v.deployment}" + ("" if v.api == "chat" else f"+{v.api}")
    print(f"read again on: {label}, {args.workers} at a time")

    def read_one(rel: str):
        if not hasattr(local, "client"):
            local.client = VisionClient(settings, run_id=run_id)
        client = local.client
        rec = records[rel]
        path = os.path.join(args.work_dir, *rel.split("/"))
        sheet_dir = os.path.join(state.sheet_dir(rel), "arbiter")
        before = client.ledger.summary()
        try:
            with open_page(path, rec["page_no"]) as page:
                text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
                res = run_task(client, page, "extract_all", sheet_dir, max_steps=args.max_steps,
                               tile_max_px=settings.caps.tile_max_px,
                               text_digest=digest(text, max_chars=ESCALATE.digest_chars) if page.has_text else "",
                               overview_max_px=ESCALATE.overview_max_px, overview_detail=ESCALATE.overview_detail,
                               org_context=org_block)
        finally:
            shutil.rmtree(os.path.join(sheet_dir, "images"), ignore_errors=True)
        return rel, res, delta(client.ledger.summary(), before)

    total, replaced, failed = {}, {}, 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(read_one, rel) for rel in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            try:
                rel, res, usage = fut.result()
            except Exception as exc:  # noqa: BLE001 - one sheet never stops the rest
                failed += 1
                print(f"[{n}/{len(todo)}] error: {type(exc).__name__}: {exc}")
                continue
            total = add_usage(total, usage)
            rec, groups = records[rel], todo[rel]
            if res.status not in ("submitted", "no_submit") or not res.answer:
                failed += 1
                print(f"[{n}/{len(todo)}] {rec['uid']}: read failed ({res.status}) CA${float(usage.get('cad') or 0):.4f}")
                continue
            new = dict(rec)
            new.update({
                "answer": merge(rec["answer"], res.answer, groups),
                "usage": add_usage(rec.get("usage") or {}, usage),
                "plan_label": f"{rec.get('plan_label') or ''}+arbiter@{v.deployment}:{'+'.join(groups)}",
                "escalated": True, "run_id": run_id,
                "arbiter": {"groups": groups, "deployment": v.deployment, "answer": res.answer},
                "read_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            })
            state.add_read(new)
            try:
                os.remove(os.path.join(state.root, "rows", ese._key(rel) + ".json"))
            except FileNotFoundError:
                pass
            for g in groups:
                replaced[g] = replaced.get(g, 0) + 1
            changed = [f for g in groups for f in FIELDS[g] if (rec["answer"] or {}).get(f) != res.answer.get(f)]
            print(f"[{n}/{len(todo)}] {rec['uid']}: {'+'.join(groups)} CA${float(usage.get('cad') or 0):.4f} "
                  f"changed: {', '.join(changed) or 'nothing'}")
    print(f"groups replaced: {replaced}; failed: {failed}")
    print(f"ledger of the new reads: {total}")
    print("now run edde_server_entry on the work folder to write the workbooks again (no Azure call)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
