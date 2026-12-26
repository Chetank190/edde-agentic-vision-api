"""Two cheap reads, a third model where they disagree (learning/17).

    veede-api\\Scripts\\python.exe edde-vision\\extract\\arbitrate.py RUN_A RUN_B --deployment gpt-5.6-terra [--api chat] [--dry-run]

RUN_A and RUN_B are finished extract runs of the same sheets (luna on chat and luna on responses,
say). Their cleaned values are compared, field group by field group; a sheet where any group
differs is read again on ``--deployment`` (the escalate plan of ``extract/cascade.py``), and that
read's values replace RUN_B's for the groups that differed only. Everything else is RUN_B's answer.
The result is a run folder like any other (``runs/<time>_arbitrate_<id>``: raw and cleaned
workbooks, one ``<uid>_extract/audit.jsonl`` per re-read sheet), so ``score_echo.py`` and
``compare_runs.py`` read it as they read a live run. Each row's cost is A's + B's + the re-read's.

Why: on the 167 labelled sheets, the two luna runs of 2026-11-19 disagreed on Document # on 4
sheets, Project on 32, Creation Date on 37, Revision Number / Date / Status on 28 / 32 / 15, and
terra was right more often than luna on exactly those sheets (offline estimate +3 Document #, +3
Project, +6 Creation Date, +2..3 each revision column). A blank Document # or title, the cascade's
own trigger, fires on 2 sheets.
"""

import argparse
import glob
import json
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

from edde_root import relocate  # noqa: E402

# cleaned column -> the group of answer fields it is made from. The revision columns come from one
# revision row, so they move together: never Number from one reader and Date from another.
GROUPS = {
    "document": ("Document #",),
    "title": ("Description",),
    "project": ("Project",),
    "issue_date": ("Creation Date",),
    "revision": ("Revision Number", "Revision Date", "Revision Status"),
}
GROUP_FIELDS = {
    "document": ("document_number",),
    "title": ("title",),
    "project": ("project_number", "project_name"),
    "issue_date": ("issue_date_printed", "issue_date_iso", "date_format_printed"),
    "revision": ("revision_number", "revision_date_printed", "revision_date_iso", "revision_name",
                 "revision_status"),
}


def norm(value) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().upper()


def disagreeing_groups(row_a: dict, row_b: dict, groups: Iterable[str] = GROUPS) -> Set[str]:
    """The field groups whose cleaned values differ between two reads of one sheet."""
    return {g for g in groups if any(norm(row_a.get(c)) != norm(row_b.get(c)) for c in GROUPS[g])}


def merge_answer(base: Optional[dict], other: Optional[dict], groups: Iterable[str]) -> dict:
    """``base`` with ``other``'s fields for ``groups``; ``base`` alone when ``other`` is missing."""
    out = dict(base or {})
    if not other:
        return out
    for g in groups:
        for f in GROUP_FIELDS[g]:
            out[f] = other.get(f)
    return out


def _one(pattern: str) -> str:
    found = [p for p in glob.glob(pattern) if not os.path.basename(p).startswith("~$")]
    if len(found) != 1:
        raise SystemExit(f"expected one file for {pattern}, found {len(found)}")
    return found[0]


def load_run(run_dir: str):
    """(raw rows by Unique ID, cleaned rows by Unique ID) of a finished extract run."""
    raw = pd.read_excel(_one(os.path.join(run_dir, "*_vision_combined.xlsx")), dtype=str)
    clean = pd.read_excel(_one(os.path.join(run_dir, "*_vision_combined_dataclean.xlsx")), dtype=str)
    return ({r["Unique ID"]: r for r in raw.to_dict("records")},
            {r["Unique ID"]: r for r in clean.to_dict("records")})


def _num(row: dict, col: str) -> float:
    try:
        return float(row.get(col) or 0)
    except (TypeError, ValueError):
        return 0.0


def stored_usage(row: dict) -> dict:
    return {"cad": _num(row, "vision_cad"), "input_tokens": _num(row, "vision_prompt_tokens"),
            "cached_tokens": _num(row, "vision_cached_tokens"), "output_tokens": _num(row, "vision_completion_tokens"),
            "calls": _num(row, "vision_steps")}


def add_usage(*parts: dict) -> dict:
    keys = {k for p in parts for k in p}
    return {k: round(sum(float(p.get(k) or 0) for p in parts), 6) for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_a")
    ap.add_argument("run_b", help="the base: its answer is kept wherever the two runs agree")
    ap.add_argument("--deployment", default="gpt-5.6-terra")
    ap.add_argument("--api", default="chat", help="chat|responses for --deployment")
    ap.add_argument("--groups", default=",".join(GROUPS), help=f"field groups to compare: {','.join(GROUPS)}")
    ap.add_argument("--max-steps", type=int, default=10)
    ap.add_argument("--name", default="arbitrate")
    ap.add_argument("--dry-run", action="store_true", help="list the disagreements; no Azure call")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise SystemExit(f"unknown groups {unknown}; known: {list(GROUPS)}")

    raw_a, clean_a = load_run(args.run_a)
    raw_b, clean_b = load_run(args.run_b)
    uids = [u for u in raw_b if u in raw_a and u in clean_a and u in clean_b]
    todo = {u: disagreeing_groups(clean_a[u], clean_b[u], groups) for u in uids}
    todo = {u: g for u, g in todo.items() if g}
    per_group = {g: sum(g in gs for gs in todo.values()) for g in groups}
    print(f"sheets in both runs: {len(uids)}; to re-read: {len(todo)}; per group: {per_group}")
    if args.dry_run:
        for u, gs in todo.items():
            print(f"  {u}: {', '.join(sorted(gs))}")
        return 0

    from agent.client import VisionClient
    from agent.loop import new_run_dir, run_task
    from bench.labels import load_labels
    from extract import classification as cls_mod
    from extract.cascade import ESCALATE, org_prompt_block
    from extract.clean import load_org_context
    from extract.run_extract import (DOCINTEL_CACHE, MANIFEST, add_discipline_labels, assemble, delta,
                                     docintel_line, manifest_labels, read_of, write_all)
    from extract.text_digest import digest
    from page_source import open_page

    settings = config.with_deployment(config.load_settings(), args.deployment, api=args.api)
    run_dir = new_run_dir(config.RUNS_DIR, "arbitrate")
    run_id = os.path.basename(run_dir)
    # assemble() classifies every sheet again: a scan's Document Intelligence page is sent once, its text kept
    cls_mod.configure_docintel(os.path.join(run_dir, DOCINTEL_CACHE), live=True)
    client = VisionClient(settings, run_id=run_id)
    v = settings.vision
    print(f"re-read: deployment={v.deployment} api={v.api} reasoning={v.reasoning_effort or 'default'}")
    model_label = f"{_first(raw_a, 'vision_model')}|{_first(raw_b, 'vision_model')}>{v.deployment}" \
                  + ("" if v.api == "chat" else f"+{v.api}")

    engine = cls_mod.load_engine()
    orgs: Dict[str, object] = {}
    org_cls: Dict[str, object] = {}
    reads: List[dict] = []
    replaced = {g: 0 for g in groups}
    for n, uid in enumerate(uids, 1):
        ra, rb = raw_a[uid], raw_b[uid]
        org = rb.get("vision_org") if isinstance(rb.get("vision_org"), str) else ""
        if org not in orgs:
            orgs[org] = load_org_context(org)
            org_cls[org] = cls_mod.load_org_classify(org, engine)
        answer = json.loads(rb["vision_answer_json"]) if isinstance(rb.get("vision_answer_json"), str) else None
        path, page_no = relocate(rb["Image Path"]), int(float(rb.get("Page") or 0))
        usage = add_usage(stored_usage(ra), stored_usage(rb))
        status, error, plan_label = rb.get("vision_status"), rb.get("vision_error"), "kept"
        with open_page(path, page_no) as page:
            text = page.pdf_page.get_text("text") if page.kind == "pdf" else ""
            if uid in todo:
                oc = org_cls.get(org)
                discs = sorted(getattr(getattr(oc, "taxonomy", None), "valid_disciplines", ()) or (), key=str.casefold)
                before = client.ledger.summary()
                res = run_task(client, page, "extract_all", os.path.join(run_dir, f"{uid}_extract"),
                               max_steps=args.max_steps, tile_max_px=settings.caps.tile_max_px,
                               text_digest=digest(text, max_chars=ESCALATE.digest_chars) if page.has_text else "",
                               overview_max_px=ESCALATE.overview_max_px,
                               overview_detail=ESCALATE.overview_detail,
                               org_context=org_prompt_block(orgs[org], disciplines=discs))
                usage = add_usage(usage, delta(client.ledger.summary(), before))
                if res.status in ("submitted", "no_submit") and res.answer:
                    answer = merge_answer(answer, res.answer, todo[uid])
                    for g in todo[uid]:
                        replaced[g] += 1
                    plan_label = "re-read:" + "+".join(sorted(todo[uid]))
                else:
                    plan_label = f"re-read failed ({res.status})"
                print(f"[{n}/{len(uids)}] {uid}: {plan_label} CA${res.cad:.4f}")
            reads.append(read_of(page, path, page_no, org, uid, answer, status, error,
                                 int(usage.get("calls") or 0), _num(rb, "vision_seconds"), usage, text,
                                 plan_label=plan_label, escalated=uid in todo))
    raw_rows, clean_rows, _orders, _ = assemble(reads, orgs, run_id, model_label, engine, org_cls)
    all_labels = {**manifest_labels(), **{l["uid"]: l for l in load_labels(config.LABELS_DIR)}}
    add_discipline_labels(all_labels, MANIFEST)
    paths, *_ = write_all(run_dir, args.name, raw_rows, clean_rows, None, all_labels, client.ledger.summary(),
                          [o.summary for o in orgs.values()] + [o.summary for o in org_cls.values()])
    total = sum(float(r["usage"].get("cad") or 0) for r in reads)
    print(f"groups replaced: {replaced}")
    print(f"re-read ledger: {client.ledger.summary()}")
    print(docintel_line())
    print(f"CA$ all three passes: {total:.2f}")
    for k, p in paths.items():
        print(f"{k}: {p}")
    return 0


def _first(rows: Dict[str, dict], col: str) -> str:
    for r in rows.values():
        if isinstance(r.get(col), str) and r[col]:
            return r[col]
    return "?"


if __name__ == "__main__":
    sys.exit(main())
