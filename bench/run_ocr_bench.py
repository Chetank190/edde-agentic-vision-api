"""OCR bench: compare readers per field against the labels.

    veede-api\\Scripts\\python.exe edde-vision\\bench\\run_ocr_bench.py
        [--readers edde_xlsx,vision_page,vision_agent] [--uids UHN-000015,UHN-000026]
        [--edde-xlsx PATH ...] [--max-sheets 10]

Readers:
- ``edde_xlsx``   EDDE's cleaned output already produced (no Azure call, CA$0). Default file:
                  edde_api_test_out/cli/edde_api_test/edde_api_test_combined_dataclean.xlsx.
- ``docintel``    LIVE: Document Intelligence custom model as EDDE calls it (azure_analyze,
                  high resolution per config.ini), raw fields before EDDE's corrections.
                  Priced at --docintel-cad-per-page (custom extraction + add-on).
- ``vision_page`` LIVE: one vision call with the whole sheet as one image.
- ``vision_agent``LIVE: the tool loop (tiles + PDF text) on the title_block task.
Output: edde-vision/runs/<run>/report.xlsx (rows + summary) and the agent audit logs.
"""

import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

from bench.labels import is_right, load_labels, resolve_file, token_f1  # noqa: E402
from bench.report import print_table, summarize_fields, write_report  # noqa: E402
from page_source import open_page  # noqa: E402

FIELDS = ("document_number", "title", "revision_number", "revision_date")
DEFAULT_XLSX = [os.path.join(config.EDDE_REFERENCE_ROOT, "edde_api_test_out", "cli", "edde_api_test",
                             "edde_api_test_combined_dataclean.xlsx")]
EDDE_COLUMNS = {"document_number": "Document #", "title": "Description",
                "revision_number": "Revision Number", "revision_date": "Revision Date"}
DOCINTEL_FIELDS = {"document_number": "document_id", "title": "description",
                   "revision_number": "revision_number", "revision_date": "revision_date"}


def edde_rows(paths):
    """``{uid: {field: value}}`` from EDDE cleaned workbooks, keyed by the source file stem."""
    out = {}
    for path in paths:
        df = pd.read_excel(path, dtype=str)
        for _, r in df.iterrows():
            src = r.get("Available Files") or r.get("Unique ID")
            if not isinstance(src, str):
                continue
            uid = os.path.splitext(os.path.basename(src))[0]
            out[uid] = {f: (None if pd.isna(r.get(c)) else r.get(c)) for f, c in EDDE_COLUMNS.items()}
    return out


class DocIntelReader:
    def __init__(self, cad_per_page: float):
        import configparser

        import azure_analyze
        import azure_upload

        self.azure_analyze, self.azure_upload = azure_analyze, azure_upload
        self.creds = config.docintel_credentials()
        cfg = configparser.ConfigParser()
        cfg.read(os.path.join(config.VISION_ROOT, "config.ini"))
        pipe = cfg["PIPELINE_SETTINGS"] if "PIPELINE_SETTINGS" in cfg else {}
        self.limit = azure_upload.configure(pipe.get("azure_tier", azure_upload.DEFAULT_TIER),
                                            float(pipe.get("azure_max_upload_mb", 0) or 0))
        self.high_res = str(pipe.get("azure_high_resolution", "off")).strip().lower() != "off"
        self.cad_per_page = cad_per_page

    def read(self, path):
        with tempfile.TemporaryDirectory() as work:
            up = self.azure_upload.prepare_upload(path, self.limit, out_stem=os.path.join(work, "p"),
                                                  pdf_path=path if path.lower().endswith(".pdf") else None)
            features = [self.azure_analyze.HIGH_RESOLUTION] if self.high_res else None
            result = self.azure_analyze.analyze_document(self.creds["ENDPOINT"], self.creds["API_KEY"],
                                                         self.creds["CUSTOM_MODEL_ID"], up.path,
                                                         features=features)
        legacy = self.azure_analyze.to_legacy_result(result)
        fields = legacy.documents[0].fields if legacy.documents else {}
        out = {}
        for f, name in DOCINTEL_FIELDS.items():
            fld = fields.get(name)
            val = None if fld is None else (fld.content or fld.value)
            out[f] = None if val in (None, "", "None") else str(val)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--readers", default="edde_xlsx,vision_page,vision_agent")
    ap.add_argument("--uids", default="")
    ap.add_argument("--edde-xlsx", nargs="*", default=DEFAULT_XLSX)
    ap.add_argument("--max-sheets", type=int, default=50)
    ap.add_argument("--docintel-cad-per-page", type=float, default=0.05)  # ~US$0.036
    ap.add_argument("--labels-dir", default=config.LABELS_DIR)
    args = ap.parse_args(argv)

    settings = config.load_settings()
    readers = [r.strip() for r in args.readers.split(",") if r.strip()]
    live_vision = [r for r in readers if r.startswith("vision_")]
    if live_vision and not settings.vision.configured:
        print(f"Skipping {live_vision}: Azure vision deployment not configured (edde-vision/.env).")
        readers = [r for r in readers if not r.startswith("vision_")]
    labels = load_labels(args.labels_dir, [u for u in args.uids.split(",") if u] or None)[: args.max_sheets]
    if not labels:
        print("No labels: run bench/make_labels.py first.")
        return 2

    from agent.loop import new_run_dir, read_full_page, run_task
    from agent.verify import verify_answer

    run_dir = new_run_dir(config.RUNS_DIR, "ocr")
    client = None
    if any(r.startswith("vision_") for r in readers):
        from agent.client import VisionClient

        client = VisionClient(settings, run_id=os.path.basename(run_dir))
    edde = edde_rows(args.edde_xlsx) if "edde_xlsx" in readers else {}
    docintel = DocIntelReader(args.docintel_cad_per_page) if "docintel" in readers else None

    rows = []
    for n, lab in enumerate(labels, 1):
        path = resolve_file(lab)
        uid = lab["uid"]
        gold = lab.get("fields", {})
        for reader in readers:
            t0 = time.time()
            cad, status, err, verify = 0.0, "", "", {}
            pred = {}
            try:
                if reader == "edde_xlsx":
                    pred = edde.get(uid) or {}
                    status = "found" if pred else "missing"
                elif reader == "docintel":
                    pred = docintel.read(path)
                    cad, status = docintel.cad_per_page, "ok"
                elif reader == "vision_page":
                    with open_page(path, lab.get("page", 0)) as page:
                        ans, usage = read_full_page(client, page, max_px=settings.caps.tile_max_px)
                        pred, cad, status = ans or {}, usage["cad"], "ok" if ans else "no_json"
                        verify = verify_answer(pred, page)
                elif reader == "vision_agent":
                    with open_page(path, lab.get("page", 0)) as page:
                        res = run_task(client, page, "title_block", os.path.join(run_dir, f"{uid}_agent"),
                                       max_steps=settings.caps.max_steps_per_task,
                                       tile_max_px=settings.caps.tile_max_px)
                        pred, cad, status, err = res.answer or {}, res.cad, res.status, res.error
                        verify = verify_answer(pred, page)
            except Exception as exc:
                status, err = "error", f"{type(exc).__name__}: {exc}"[:300]
            secs = round(time.time() - t0, 1)
            for f in FIELDS:
                rows.append({
                    "uid": uid, "reader": reader, "field": f, "gold": gold.get(f), "pred": pred.get(f),
                    "right": is_right(f, pred.get(f), gold.get(f)),
                    "title_f1": round(token_f1(pred.get(f), gold.get(f)), 3) if f == "title" else None,
                    "evidence": verify.get(f), "status": status, "error": err,
                    "cad": cad, "seconds": secs,
                })
        print(f"[{n}/{len(labels)}] {uid}: " + ", ".join(
            f"{r['reader']}:{'Y' if r['right'] else 'n' if r['right'] is False else '-'}"
            for r in rows if r["uid"] == uid and r["field"] == "document_number"))

    summary = summarize_fields(rows)
    out = write_report(os.path.join(run_dir, "report.xlsx"), {"summary": summary, "rows": pd.DataFrame(rows)})
    print_table(summary)
    if client is not None:
        print("vision ledger:", client.ledger.summary())
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
