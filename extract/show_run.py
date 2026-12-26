"""Print a run sheet by sheet: label vs vision Document # / title, the summary and what was blanked.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\show_run.py <run_dir> [--uids A,B] [--width 230]
"""

import argparse
import csv
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from extract.run_extract import MANIFEST  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--uids", default="")
    ap.add_argument("--width", type=int, default=230)
    args = ap.parse_args(argv)
    raw = pd.read_excel(glob.glob(os.path.join(args.run_dir, "*_vision_combined.xlsx"))[0], dtype=str)
    clean = pd.read_excel(glob.glob(os.path.join(args.run_dir, "*_dataclean.xlsx"))[0], dtype=str).set_index("Unique ID")
    with open(MANIFEST, encoding="utf-8") as fh:
        man = {r["uid"]: r for r in csv.DictReader(fh)}
    want = {u for u in args.uids.split(",") if u}

    def cut(v):
        v = "" if v is None or (isinstance(v, float) and v != v) else str(v)
        return v if len(v) <= args.width else v[: args.width] + "..."

    for _, r in raw.iterrows():
        uid = r["Unique ID"]
        if want and uid not in want:
            continue
        m = man.get(uid, {})
        c = clean.loc[uid] if uid in clean.index else None
        print(f"===== {uid} ({r.get('vision_org')}, text layer: {r.get('vision_has_text_layer')}, "
              f"steps {r.get('vision_steps')}, CA${r.get('vision_cad')})")
        print(f"  Document #  label: {m.get('label_document_number')!r:24} vision(raw): {cut(r['Document #'])!r:24} "
              f"cleaned: {cut(None if c is None else c['Document #'])!r}")
        print(f"  Title       label: {cut(m.get('label_title'))!r}\n              vision: {cut(r['Description'])!r}")
        for col in ("Site", "Project ID", "Project Name", "Authors", "Revision Number", "Revision Name",
                    "Revision Status", "Creation Date (as printed)", "Creation Date"):
            print(f"  {col:27}{cut(r[col])}")
        print(f"  Project (cleaned): {cut(None if c is None else c['Project'])}")
        print(f"  Summary (raw)    : {cut(r['Summary'])}")
        print(f"  Summary (cleaned): {cut(None if c is None else c['Summary'])}   [{r.get('vision_summary_status')}"
              f"{'; unsupported: ' + cut(r.get('vision_summary_unsupported')) if isinstance(r.get('vision_summary_unsupported'), str) else ''}]")
        print(f"  Key details      : {cut(r.get('Key Details'))}")
        for col in ("vision_blanked_in_cleaned", "vision_corrections", "Notes (vision)"):
            if isinstance(r.get(col), str):
                print(f"  {col}: {cut(r[col])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
