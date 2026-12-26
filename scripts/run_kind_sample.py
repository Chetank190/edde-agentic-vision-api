"""Stratified extract sample across sheet kinds (searchable / scan / vector).

Picks labelled sheets from EDDE_DocNumber_Test (and optional edde_api_test Scans),
classifies each page, then runs ``extract/run_extract.py`` on the chosen UIDs.

    veede-api\\Scripts\\python.exe edde-vision\\scripts\\run_kind_sample.py
        [--per-kind 4] [--seed 7] [--route auto] [--dry-run] [--name kinds]
        [--orgs uhn,mbs,cn_tower] [--score]

``--dry-run`` only prints the sample and kinds (no Azure). ``--score`` runs
``extract/score_echo.py`` on the finished run when Echo training jsonl is present.
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import subprocess
import sys

VISION_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VISION_ROOT)

import config  # noqa: E402

from sheet_kind import classify_path  # noqa: E402

MANIFEST = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test", "manifest.csv")
SOURCE = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test", "source_pdfs")
PYTHON = sys.executable


def load_manifest(manifest: str, source_dir: str, orgs: list) -> list:
    rows = []
    with open(manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["org"] not in orgs:
                continue
            path = os.path.join(source_dir, r["org"], r["file"])
            if not os.path.exists(path):
                continue
            r = dict(r)
            r.setdefault("role", "text_layer")
            r["path"] = path
            rows.append(r)
    return rows


def classify_rows(rows: list) -> list:
    out = []
    for r in rows:
        try:
            k = classify_path(r["path"])
        except Exception as exc:  # noqa: BLE001
            print(f"skip {r['uid']}: classify failed ({exc})")
            continue
        out.append({**r, "sheet_kind": k.kind, "route": k.route, "vector_plan": k.vector_plan,
                    "has_vectors": k.has_vectors, "word_count": k.word_count})
    return out


def stratified(rows: list, per_kind: int, seed: int) -> list:
    """Up to ``per_kind`` sheets for searchable and scan; prefer vector_plan within searchable."""
    rng = random.Random(seed)
    by = {"searchable": [], "scan": [], "raster": []}
    for r in rows:
        by.setdefault(r["sheet_kind"], []).append(r)
    picked = []
    for kind, bucket in by.items():
        if not bucket or per_kind <= 0:
            continue
        # searchable: put vector_plan first so 3D-capable sheets appear in the extract sample too
        if kind == "searchable":
            vec = [r for r in bucket if r.get("vector_plan")]
            non = [r for r in bucket if not r.get("vector_plan")]
            rng.shuffle(vec)
            rng.shuffle(non)
            ordered = vec + non
        else:
            ordered = list(bucket)
            rng.shuffle(ordered)
        picked.extend(ordered[:per_kind])
    picked.sort(key=lambda r: (r["sheet_kind"], r["org"], r["uid"]))
    return picked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--per-kind", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--route", default="always_agent")  # run_extract's default since 2026-11-20 (learning/17)
    ap.add_argument("--name", default="kind_sample")
    ap.add_argument("--orgs", default="uhn,mbs,cn_tower")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--source-dir", default=SOURCE)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score", action="store_true",
                    help="after extract, run score_echo.py on the newest matching run")
    ap.add_argument("--save-every", type=int, default=2)
    args = ap.parse_args(argv)

    if not os.path.exists(args.manifest):
        print(f"manifest missing: {args.manifest}")
        return 2
    orgs = [o for o in args.orgs.split(",") if o]
    rows = classify_rows(load_manifest(args.manifest, args.source_dir, orgs))
    # also fold in edde_api_test Scans if present (known scans)
    scans_dir = os.path.join(config.EDDE_REFERENCE_ROOT, "edde_api_test", "Scans")  # EDDE's test drawings
    if os.path.isdir(scans_dir):
        for name in os.listdir(scans_dir):
            if not name.lower().endswith(".pdf"):
                continue
            uid = os.path.splitext(name)[0]
            if any(r["uid"] == uid for r in rows):
                continue
            path = os.path.join(scans_dir, name)
            try:
                k = classify_path(path)
            except Exception:
                continue
            rows.append({"uid": uid, "org": "uhn", "file": name, "role": "scan", "path": path,
                         "sheet_kind": k.kind, "route": k.route, "vector_plan": k.vector_plan,
                         "has_vectors": k.has_vectors, "word_count": k.word_count,
                         "label_document_number": "", "label_title": ""})

    counts = {}
    for r in rows:
        counts[r["sheet_kind"]] = counts.get(r["sheet_kind"], 0) + 1
    print("classified pool:", counts, f"(n={len(rows)})")

    sample = stratified(rows, args.per_kind, args.seed)
    print(f"sample ({len(sample)} sheets, seed={args.seed}, per_kind={args.per_kind}):")
    for r in sample:
        print(f"  {r['uid']:12} org={r['org']:8} kind={r['sheet_kind']:11} "
              f"route={r['route']:12} vectors={int(r['has_vectors'])} words={r['word_count']}")

    if args.dry_run:
        return 0

    settings = config.load_settings()
    if not settings.vision.configured:
        print("Azure vision not configured (edde-vision/.env); use --dry-run or fill .env")
        return 2

    uids = ",".join(r["uid"] for r in sample)
    # write a tiny sidecar so run_extract --uids can resolve files not in bench/labels
    # by using the same manifest/source-dir flags
    cmd = [
        PYTHON, os.path.join(VISION_ROOT, "extract", "run_extract.py"),
        "--uids", uids,
        "--manifest", args.manifest,
        "--source-dir", args.source_dir,
        "--route", args.route,
        "--name", args.name,
        "--save-every", str(args.save_every),
    ]
    print("running:", " ".join(cmd))
    rc = subprocess.call(cmd, cwd=VISION_ROOT)
    if rc != 0:
        return rc

    if args.score:
        # newest run dir matching extract
        runs = os.path.join(VISION_ROOT, "runs")
        candidates = sorted(
            (d for d in os.listdir(runs) if "_extract_" in d),
            reverse=True,
        )
        if not candidates:
            print("no extract run folder to score")
            return 0
        run_dir = os.path.join(runs, candidates[0])
        score = [
            PYTHON, os.path.join(VISION_ROOT, "extract", "score_echo.py"), run_dir,
        ]
        print("scoring:", " ".join(score))
        subprocess.call(score, cwd=VISION_ROOT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
