"""Build label JSONs from EDDE_DocNumber_Test/manifest.csv (Echo's own Document # and title).

    veede-api\\Scripts\\python.exe edde-vision\\bench\\make_labels.py [--dir edde_api_test]
        [--manifest ../EDDE_DocNumber_Test/manifest.csv] [--overwrite]

Every PDF under ``--dir`` whose Unique ID (file stem) is in the manifest gets a label that
points at that PDF. Existing labels are kept (symbols / dimensions added by hand survive)
unless ``--overwrite``.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from bench.labels import save_label  # noqa: E402

DEFAULT_MANIFEST = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test", "manifest.csv")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=os.path.join(config.EDDE_REFERENCE_ROOT, "edde_api_test"))
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST)
    ap.add_argument("--labels-dir", default=config.LABELS_DIR)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    with open(args.manifest, encoding="utf-8") as fh:
        rows = {r["uid"]: r for r in csv.DictReader(fh)}
    made = kept = 0
    for root, _dirs, names in os.walk(args.dir):
        for name in sorted(names):
            if not name.lower().endswith(".pdf"):
                continue
            uid = os.path.splitext(name)[0]
            row = rows.get(uid)
            if row is None:
                continue
            target = os.path.join(args.labels_dir, f"{uid}.json")
            if os.path.exists(target) and not args.overwrite:
                kept += 1
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, config.EDDE_REFERENCE_ROOT)
            save_label({
                "uid": uid,
                "file": rel.replace("\\", "/") if not rel.startswith("..") else path,
                "page": 0,
                "org": row.get("org"),
                "role": row.get("role"),
                "fields": {"document_number": row.get("label_document_number") or None,
                           "title": row.get("label_title") or None},
                "disciplines": row.get("label_disciplines"),
                "source": os.path.basename(args.manifest),
            }, args.labels_dir)
            made += 1
    print(f"labels written: {made}, kept: {kept} -> {args.labels_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
