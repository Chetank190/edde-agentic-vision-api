"""Print a vision run next to EDDE's cleaned row, sheet by sheet.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\show_diff.py RUN_DIR [--edde-xlsx PATH] [--raw]
"""

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

from extract.run_extract import DEFAULT_XLSX  # noqa: E402

COLS = ["Description", "Document #", "Creation Date", "Document Type", "Project", "Authors", "Site",
        "Building Address", "Revision Number", "Revision Date", "Revision Name", "Revision Status", "Size"]


def one(path_glob):
    hits = glob.glob(path_glob)
    return hits[0] if hits else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir")
    ap.add_argument("--edde-xlsx", default=DEFAULT_XLSX)
    ap.add_argument("--raw", action="store_true", help="also print what the cleaned file blanked or fixed")
    ap.add_argument("--width", type=int, default=70)
    args = ap.parse_args(argv)
    clean = pd.read_excel(one(os.path.join(args.run_dir, "*_vision_combined_dataclean.xlsx")), dtype=str)
    raw = pd.read_excel(one(os.path.join(args.run_dir, "*_vision_combined.xlsx")), dtype=str).set_index("Unique ID")
    edde = pd.read_excel(args.edde_xlsx, dtype=str).set_index("Unique ID") if os.path.exists(args.edde_xlsx) else None
    w = args.width
    for _, r in clean.iterrows():
        u = r["Unique ID"]
        print(f"===== {u}  ({raw.loc[u, 'vision_status']}, CA${raw.loc[u, 'vision_cad']}, text layer: {raw.loc[u, 'vision_has_text_layer']})")
        for k in COLS:
            e = "-" if edde is None or u not in edde.index else str(edde.loc[u].get(k))[:w].replace("\n", " / ")
            print(f"  {k:17}| vision: {str(r[k])[:w].replace(chr(10), ' / '):{w}} | edde: {e}")
        print(f"  {'Summary':17}| {str(r['Summary'])[:200]}")
        if args.raw:
            for col in ("vision_blanked_in_cleaned", "vision_corrections", "Notes (vision)"):
                if isinstance(raw.loc[u, col], str):
                    print(f"  {col}: {raw.loc[u, col]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
