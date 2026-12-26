"""The Buildings pass on Azure's Read model instead of EDDE's custom model: measured before any switch (learning/21).

The pass (extract/classification.classify_read) sends a sheet with no text layer whose Buildings stayed blank to
Document Intelligence once and classifies it again with the page's OCR text. It only needs that text, which
the Read model (prebuilt-read, C$2.1056 per 1,000 pages on Azure's CAD list) gives for a twentieth of the
custom model (C$42.1125). This bench sends the pages a finished run sent to the pass to prebuilt-read (LIVE:
one Read page each), stores the text where ``run_extract --reclean`` looks for the pass's text, and
re-cleans a copy of the run with it: the Buildings each text gives, sheet by sheet.

  read_pass_bench.py fetch   --study runs/cost_study_20261127/cost_study.json --model luna --out runs/read_pass_20261128
  read_pass_bench.py reclean --out runs/read_pass_20261128
  read_pass_bench.py compare --out runs/read_pass_20261128
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION_ROOT)
from edde_root import relocate  # noqa: E402

READ_MODEL = "prebuilt-read"
READ_CAD_PER_PAGE = 2.1056 / 1000  # S0 Read Pages, 0-1M pages a month, Azure's CAD list (C$0.8422 above 1M)
CACHE = "docintel_cache"  # run_extract.DOCINTEL_CACHE


def _raw_book(run_dir: str) -> str:
    hits = glob.glob(os.path.join(run_dir, "*_vision_combined.xlsx"))
    if not hits:
        raise FileNotFoundError(f"no *_vision_combined.xlsx in {run_dir}")
    return hits[0]


def pass_sheets(study_json: str, model: str) -> list:
    """``[(run, uid)]``: the sheets of ``model`` the study counts one Buildings-pass page for."""
    with open(study_json, encoding="utf-8") as fh:
        rows = json.load(fh)["per_sheet"]
    return [(r["run"], r["uid"]) for r in rows
            if model in str(r["model"]) and int(float(r.get("docintel_pages") or 0)) == 1]


def read_text(path: str) -> str:
    """One prebuilt-read call (LIVE, one billed Read page): the page's text, prepared as the pass prepares it."""
    import azure_analyze
    import azure_upload
    import config

    creds = config.docintel_credentials()
    with tempfile.TemporaryDirectory() as work:
        limit = azure_upload.configure("S0", 0)
        up = azure_upload.prepare_upload(path, limit, out_stem=os.path.join(work, "p"),
                                         pdf_path=path if path.lower().endswith(".pdf") else None)
        result = azure_analyze.analyze_document(creds["ENDPOINT"], creds["API_KEY"], READ_MODEL, up.path)
    return str(getattr(result, "content", "") or "")


def cmd_fetch(args) -> int:
    import pandas as pd

    from extract import classification as cls_mod

    sheets = pass_sheets(args.study, args.model)
    print(f"{len(sheets)} pass sheets of {args.model}")
    os.makedirs(args.out, exist_ok=True)
    log = []
    runs_root = os.path.join(VISION_ROOT, "runs")
    for run in sorted({r for r, _ in sheets}):
        src = os.path.join(runs_root, run)
        dst = os.path.join(args.out, run)
        os.makedirs(dst, exist_ok=True)
        book = _raw_book(src)
        shutil.copy2(book, os.path.join(dst, os.path.basename(book)))
        raw = pd.read_excel(book, dtype=str)
        cls_mod.configure_docintel(os.path.join(dst, CACHE), live=False)
        for uid in [u for r, u in sheets if r == run]:
            path = relocate(raw.loc[raw["Unique ID"] == uid, "Image Path"].iloc[0])
            cache = cls_mod._docintel_cached_file(path)
            if os.path.isfile(cache):
                log.append(dict(run=run, uid=uid, path=path, status="kept", seconds=0.0,
                                chars=os.path.getsize(cache)))
                continue
            t0 = time.time()
            try:
                text, status = read_text(path), "sent"
            except Exception as exc:  # noqa: BLE001 - one failed page must not stop the bench
                text, status = "", f"failed: {type(exc).__name__}: {exc}"[:200]
            if status == "sent":
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                with open(cache, "w", encoding="utf-8") as fh:
                    fh.write(text)
            log.append(dict(run=run, uid=uid, path=path, status=status, seconds=round(time.time() - t0, 2),
                            chars=len(text)))
            print(f"  {run} {uid}: {status}, {len(text)} chars")
    pd.DataFrame(log).to_csv(os.path.join(args.out, "read_calls.csv"), index=False)
    sent = sum(1 for r in log if r["status"] == "sent")
    print(f"Read pages sent: {sent}, CA${sent * READ_CAD_PER_PAGE:.4f} at CA${READ_CAD_PER_PAGE}/page")
    return 0


def cmd_reclean(args) -> int:
    py = sys.executable
    for run_dir in sorted(d for d in glob.glob(os.path.join(args.out, "*_extract_*")) if not d.endswith("_reclean")):
        print("reclean", run_dir)
        r = subprocess.run([py, os.path.join(VISION_ROOT, "extract", "run_extract.py"), "--reclean", run_dir,
                            "--name", "read_pass"], cwd=VISION_ROOT, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-2000:], r.stderr[-2000:])
            return r.returncode
    return 0


def _words(text: str) -> set:
    return {w for w in re.findall(r"[A-Za-z0-9]{3,}", text.upper())}


def cmd_compare(args) -> int:
    import pandas as pd

    from extract import classification as cls_mod

    calls = pd.read_csv(os.path.join(args.out, "read_calls.csv"))
    rows = []
    for run, g in calls.groupby("run"):
        orig = pd.read_excel(_raw_book(os.path.join(VISION_ROOT, "runs", run)), dtype=str).set_index("Unique ID")
        new = pd.read_excel(_raw_book(os.path.join(args.out, run + "_reclean")), dtype=str).set_index("Unique ID")
        for _, c in g.iterrows():
            o, n = orig.loc[c["uid"]], new.loc[c["uid"]]
            custom = read = ""
            cls_mod.configure_docintel(os.path.join(VISION_ROOT, "runs", run, CACHE), live=False)
            f = cls_mod._docintel_cache_file(c["path"])
            if os.path.isfile(f):
                custom = open(f, encoding="utf-8").read()
            cls_mod.configure_docintel(os.path.join(args.out, run, CACHE), live=False)
            f = cls_mod._docintel_cache_file(c["path"])
            if os.path.isfile(f):
                read = open(f, encoding="utf-8").read()
            a, b = _words(custom), _words(read)
            rows.append(dict(
                run=run, uid=c["uid"], read_status=c["status"],
                buildings_custom=o.get("Buildings"), buildings_read=n.get("Buildings"),
                source_custom=o.get("classification_text_source"), source_read=n.get("classification_text_source"),
                custom_text_kept=bool(custom), custom_words=len(a), read_words=len(b),
                word_overlap=round(len(a & b) / max(len(a | b), 1), 3) if custom else None,
            ))
    df = pd.DataFrame(rows)

    def filled(v) -> bool:
        return isinstance(v, str) and v.strip() not in ("", "None Assigned")

    def verdict(r) -> str:
        fc, fr = filled(r["buildings_custom"]), filled(r["buildings_read"])
        if fc and fr:
            return "same" if r["buildings_custom"] == r["buildings_read"] else "different"
        return "custom only" if fc else ("read only" if fr else "both blank")

    df["verdict"] = df.apply(verdict, axis=1)
    out = os.path.join(args.out, "read_pass_compare.xlsx")
    df.to_excel(out, index=False)
    print(df["verdict"].value_counts().to_string())
    kept = df[df["custom_text_kept"]]
    if len(kept):
        print(f"word overlap Read vs custom (sheets with the custom text kept: {len(kept)}): "
              f"mean {kept['word_overlap'].mean():.3f}, min {kept['word_overlap'].min():.3f}; "
              f"words custom {kept['custom_words'].mean():.0f}, read {kept['read_words'].mean():.0f}")
    print("->", out)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("fetch")
    s.add_argument("--study", required=True)
    s.add_argument("--model", default="luna")
    s.add_argument("--out", required=True)
    for name in ("reclean", "compare"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"fetch": cmd_fetch, "reclean": cmd_reclean, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
