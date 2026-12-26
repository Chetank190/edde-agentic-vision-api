"""Which sheets of a run print one of the org's building names, and did the engine write it?

    veede-api\\Scripts\\python.exe edde-vision\\extract\\check_buildings.py <run_dir>

A cross-check of the evidence-first Building matcher with no label needed: for every sheet, search the
PDF's own text for each depth-0 location name of the org (whole words, normalised) and compare with
the ``Buildings`` EDDE's matcher wrote. Names printed but not written, and names written but not
printed, are listed.
"""

import argparse
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402,F401
import pandas as pd  # noqa: E402

from edde_root import relocate  # noqa: E402
from page_source import open_page  # noqa: E402


def norm(s: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip() + " "


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    args = ap.parse_args()
    from vision_engine import org_locations_fetch

    raw = pd.read_excel(glob.glob(os.path.join(args.run_dir, "*_vision_combined.xlsx"))[0], dtype=str)
    names: dict = {}
    for org in raw["vision_org"].dropna().unique():
        by_site = org_locations_fetch.get_org_locations(org)
        sites = {norm(s) for s in by_site}
        generic = re.compile(r"^\s*(level|floor|roof|site|off site|parking|foundation|basement|ground|"
                             r"electrical room|mechanical room)\b")
        # a name the matcher treats as a placeholder (a level, "Site", the site's own name) is not
        # building evidence, so it must not count as "printed but not written"
        names[org] = sorted({n["value"] for nodes in by_site.values() for n in nodes if n.get("depth") == 0
                             and norm(n["value"]) not in sites and not generic.match(norm(n["value"]))},
                            key=len, reverse=True)
    printed_not_written = written_not_printed = agree_hit = 0
    for _, r in raw.iterrows():
        org, path = r["vision_org"], relocate(r["Image Path"])
        if not isinstance(org, str) or not path.lower().endswith(".pdf") or not os.path.exists(path):
            continue
        with open_page(path, int(float(r.get("Page") or 0))) as page:
            text = norm(page.pdf_page.get_text("text"))
        printed = [n for n in names[org] if len(norm(n)) > 5 and norm(n) in text]
        written = str(r["Buildings"]) if isinstance(r["Buildings"], str) else ""
        wrote_names = [n for n in names[org] if n and n in written.split(";")]
        miss = [n for n in printed if n not in wrote_names]
        extra = [n for n in wrote_names if n not in printed]
        if wrote_names and not extra:
            agree_hit += 1
        if miss:
            printed_not_written += 1
            print(f"PRINTED NOT WRITTEN {r['Unique ID']} ({org}): {miss[:4]} | wrote {written!r} "
                  f"review={r.get('building_needs_review')} reason={r.get('building_fallback_reason')}")
        if extra:
            written_not_printed += 1
            print(f"WRITTEN NOT PRINTED {r['Unique ID']} ({org}): {extra} | evidence={r.get('building_evidence')}")
    print(f"sheets where every written building is printed: {agree_hit}; printed-not-written: "
          f"{printed_not_written}; written-not-printed: {written_not_printed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
