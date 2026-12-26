"""Print Disciplines / Buildings per sheet against Echo's labels, from a finished run.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\show_classification.py <run_dir> [--misses]
"""

import argparse
import glob
import os

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--misses", action="store_true", help="only sheets whose discipline differs from the label")
    args = ap.parse_args()
    cmp_path = glob.glob(os.path.join(args.run_dir, "*_vision_vs_edde.xlsx"))[0]
    raw = pd.read_excel(glob.glob(os.path.join(args.run_dir, "*_vision_combined.xlsx"))[0], dtype=str)
    cmp = pd.read_excel(cmp_path, sheet_name="compare", dtype=str)
    labels = pd.read_excel(cmp_path, sheet_name="vs_labels")
    print(labels[labels["field"].str.startswith("Disciplines")].to_string(index=False))
    prim = cmp[cmp["field"] == "Disciplines (primary in label)"].set_index("Unique ID")
    info = raw.set_index("Unique ID")
    print()
    for uid, r in prim.iterrows():
        ok = str(r["vision_right"]).lower() == "true"
        if args.misses and ok:
            continue
        i = info.loc[uid]
        print(f"{'ok  ' if ok else 'MISS'} {uid:<14} {str(i.get('vision_org')):<9} src={str(i.get('discipline_source')):<26}"
              f" top={str(i.get('discipline_conf_top_pct'))[:5]:<6} text={i.get('classification_text_source')}\n"
              f"       label : {r['label']}\n       vision: {r['vision']}\n"
              f"       bldg  : {i.get('Buildings')} (review={i.get('building_needs_review')}, "
              f"{i.get('building_source')}, ev={i.get('building_evidence')})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
