"""An audit of what the summary check lets through (2026-12-22, learning/45): an LLM judge reads a sample of kept
summaries beside the text the sheet prints and lists every claim that text does not support.

    vedde-agentic\\Scripts\\python.exe scripts\\summary_audit.py TABLE --files "runs/SO-*/work/**/*.*"
        --ocr-cache "runs/SO-*/work/*/.edde_vision/docintel_cache" [--n 50] [--seed 45] [--out runs\\<date>-summary-audit]

TABLE: a .csv or .xlsx with ``Unique ID`` and ``Summary`` (``review/2026-12-22/data/summary_before_after.csv``:
``Summary now``, its ``result`` column picks the summaries that were checked and kept). The sheet's printed
text: its text layer (a PDF with one), else the Read text in an OCR cache (no new Read call). The judge is the
run's first deployment (luna; ``--deployment`` for another), one call a sheet, charged to the ledger as every
call is; ``EDDE_VISION_MAX_CAD_TOTAL`` caps it.

It rewrites nothing: its findings are for a person to read, and what holds up goes into the claim-word lists
(``extract/summary_claims.py``). Research behind it: claim-by-claim checking of a summary against its source
(Factored Verification, arXiv 2310.10627; chain-of-verification, arXiv 2309.11495); used as an audit, not inline,
because our word check is cheaper and was found precise (learning/44), and an entailment model is trained on
prose, not on a sheet's labels.

Writes ``audit.xlsx`` (Read me, Findings, By kind, Cost) and ``audit.jsonl`` (one judge answer a line).
"""
import argparse
import collections
import glob
import json
import os
import random
import sys
import time

VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (VISION_ROOT, os.path.join(VISION_ROOT, "lib")):
    if p not in sys.path:
        sys.path.insert(0, p)

KINDS = ("word", "relation", "count", "status", "place", "other")
JUDGE = """You audit the one- or two-sentence summary of a construction drawing. You get the text the drawing
prints (its text layer or OCR, so spelling may be off) and the summary. List every claim in the summary that the
printed text does not support.

Supported: a word the text prints, in any form (plural, past tense, an abbreviation: WR = washroom, ELEC =
electrical, MECH = mechanical, RCP = reflected ceiling plan). Not claims, never list them: the kind of drawing
(plan, layout, details, schedule, section, elevation, diagram, drawing, sheet), the project, site, client or
building names (they come from the drawing register), and words like "showing", "including", "with".

For each unsupported claim give the summary's words, its kind and why:
- word: a room, system, trade, material, equipment or scope the text does not print
- relation: how things relate that the text does not say (serving, connecting, feeding, for, between)
- count: a number of things the text does not print
- status: new, existing, demolished, removed, proposed, future that the text does not say
- place: a level, wing, area or location the text does not print
- other
Return JSON only: {"unsupported": [{"words": "...", "kind": "word|relation|count|status|place|other",
"why": "..."}]}. An empty list when every claim is supported."""


def load_table(path: str, summary_col: str, result_col: str, keep: set) -> list:
    import pandas as pd
    t = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_excel(path)
    rows = []
    for _, r in t.iterrows():
        s = r.get(summary_col)
        if not isinstance(s, str) or not s.strip():
            continue
        if result_col in t.columns and keep and str(r.get(result_col)) not in keep:
            continue
        rows.append({"uid": str(r["Unique ID"]), "summary": s.strip(),
                     "result": str(r.get(result_col, "")), "job": str(r.get("job", ""))})
    return rows


def printed_text(path: str, caches: list, min_words: int = 20) -> tuple:
    """(text, source): the PDF's text layer, else the Read text in one of ``caches``; ("", "none")."""
    import fitz
    from extract import classification as cls_mod
    if path.lower().endswith(".pdf"):
        try:
            with fitz.open(path) as doc:
                text = doc[0].get_text()
            if len(text.split()) >= min_words:
                return text, "text layer"
        except Exception:  # noqa: BLE001
            pass
    for cache in caches:
        cls_mod.configure_docintel(cache, live=False)
        text, how = cls_mod.docintel_text(path)
        if text.strip():
            return text, "ocr"
    return "", "none"


def parse_answer(content: str) -> list:
    """The judge's findings, kinds outside ``KINDS`` read as "other"; [] for an answer that is not the JSON asked."""
    try:
        data = json.loads(content or "{}")
    except ValueError:
        s, e = (content or "").find("{"), (content or "").rfind("}")
        try:
            data = json.loads(content[s:e + 1]) if s >= 0 < e else {}
        except ValueError:
            return []
    out = []
    for f in (data.get("unsupported") or []) if isinstance(data, dict) else []:
        if isinstance(f, dict) and str(f.get("words", "")).strip():
            kind = str(f.get("kind", "other")).strip().lower()
            out.append({"words": str(f["words"]).strip(), "kind": kind if kind in KINDS else "other",
                        "why": str(f.get("why", "")).strip()})
    return out


def judge(client, summary: str, text: str, max_chars: int = 8000) -> tuple:
    msgs = [{"role": "system", "content": JUDGE},
            {"role": "user", "content": f"Printed text:\n{text[:max_chars]}\n\nSummary:\n{summary}"}]
    out = client.complete(msgs, page_key="summary-audit", json_answer=True)
    return parse_answer(out.get("content") or ""), out.get("usage", {}).get("cad", 0.0)


def write_book(path: str, findings: list, audited: list, cost: float, settings: dict) -> None:
    import openpyxl
    from openpyxl.styles import Alignment, Font
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Read me"
    for row in [("What", "An LLM judge read each kept summary beside the sheet's printed text and listed what that "
                         "text does not support (scripts/summary_audit.py, learning/45). Nothing was rewritten."),
                ("Sample", f"{len(audited)} summaries, seed {settings['seed']}, from {settings['table']}"),
                ("Judge", f"{settings['deployment']}, one call a sheet; CA${cost:.4f} in all"),
                ("Read it as", "Leads to check, not verdicts: a judge also flags what is printed. A finding that holds "
                               "up on the drawing is a word or pattern the claim check misses.")]:
        ws.append(list(row))
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 14, 120
    f = wb.create_sheet("Findings")
    f.append(["Unique ID", "Evidence", "Summary", "Words", "Kind", "Why (judge)"])
    for x in findings:
        f.append([x["uid"], x["source"], x["summary"], x["words"], x["kind"], x["why"]])
    for col, w in zip("ABCDEF", (14, 11, 80, 28, 10, 60)):
        f.column_dimensions[col].width = w
    for row in f.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    k = wb.create_sheet("By kind")
    k.append(["Kind", "Findings", "Summaries with one"])
    by = collections.Counter(x["kind"] for x in findings)
    rows_by = collections.defaultdict(set)
    for x in findings:
        rows_by[x["kind"]].add(x["uid"])
    for kind in KINDS:
        k.append([kind, by.get(kind, 0), len(rows_by.get(kind, ()))])
    k.append(["all", len(findings), len({x["uid"] for x in findings})])
    k.append(["audited", len(audited), None])
    for ws_ in (f, k):
        for c in ws_[1]:
            c.font = Font(bold=True)
    wb.save(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("table")
    ap.add_argument("--summary-col", default="Summary now")
    ap.add_argument("--result-col", default="result")
    ap.add_argument("--keep", default="grounded,partly_dropped", help="results to sample from (comma-separated)")
    ap.add_argument("--files", required=True, help="glob of the drawings (by Unique ID file name)")
    ap.add_argument("--ocr-cache", default="", help="glob of Read caches (docintel_cache folders)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=45)
    ap.add_argument("--deployment", default="")
    ap.add_argument("--out", default=os.path.join(VISION_ROOT, "runs", time.strftime("%Y%m%d") + "-summary-audit"))
    args = ap.parse_args(argv)
    import config
    from agent.client import VisionClient
    settings = config.load_settings()
    if args.deployment:
        settings = config.with_deployment(settings, args.deployment)
    client = VisionClient(settings, run_id="summary-audit")
    files = {}
    for p in glob.glob(args.files, recursive=True):
        if p.lower().endswith((".pdf", ".tif", ".tiff", ".png", ".jpg")):
            files.setdefault(os.path.splitext(os.path.basename(p))[0], p)
    caches = sorted(glob.glob(args.ocr_cache, recursive=True)) if args.ocr_cache else []
    rows = [r for r in load_table(args.table, args.summary_col, args.result_col,
                                  set(x for x in args.keep.split(",") if x)) if r["uid"] in files]
    random.seed(args.seed)
    sample = random.sample(rows, min(args.n, len(rows)))
    os.makedirs(args.out, exist_ok=True)
    findings, audited, cost = [], [], 0.0
    with open(os.path.join(args.out, "audit.jsonl"), "w", encoding="utf-8") as log:
        for r in sample:
            text, source = printed_text(files[r["uid"]], caches)
            if not text:
                continue
            found, cad = judge(client, r["summary"], text)
            cost += cad
            audited.append(r)
            log.write(json.dumps({**r, "source": source, "unsupported": found, "cad": cad}) + "\n")
            findings += [{**r, "source": source, **f} for f in found]
    write_book(os.path.join(args.out, "audit.xlsx"), findings, audited, cost,
               {"seed": args.seed, "table": args.table, "deployment": settings.vision.deployment})
    by = collections.Counter(f["kind"] for f in findings)
    print(f"audited {len(audited)} summaries: {len(findings)} findings in {len({f['uid'] for f in findings})} "
          f"of them {dict(by)}; CA${cost:.4f} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
