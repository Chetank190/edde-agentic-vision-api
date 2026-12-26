"""Two runs side by side on the sheets both read: every Echo column (right in A, right in B, sheets
gained and lost) and what each cost (CA$, tokens, model calls per sheet). No Azure, no cost.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\compare_runs.py RUN_A RUN_B [--out PATH]

RUN_A is the reference (the old prompt, say) and RUN_B the change. Pass a ``<run>_reclean`` folder to
score a run's re-cleaned rows; its cost columns are the live run's. The column rules are
``score_echo.py``'s, so the numbers match its summary on the same sheets.

Read a small difference with care. The model is not deterministic: two runs of the same code on
the same 167 sheets moved Revision Date by 6 sheets and swapped many author names
(learning/14 §5). A column that gains as many sheets as it loses has not changed.

Writes ``<RUN_B>/compare_vs_<RUN_A name>.xlsx``: ``summary`` (per column) and ``changed`` (every
sheet whose verdict differs: Echo's value, A's, B's).
"""

import argparse
import collections
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402

from extract.score_echo import (authors_counts, checks, cleaned_rows, load_labels, org_from_uid,  # noqa: E402
                                txt)

COST_COLUMNS = {"vision_cad": "CA$", "vision_prompt_tokens": "input tokens", "vision_cached_tokens": "cached tokens",
                "vision_completion_tokens": "output tokens", "vision_steps": "model calls"}


def load_run(run_dir: str):
    """(cleaned rows by Unique ID, raw frame keyed by Unique ID or None)."""
    hits = glob.glob(os.path.join(run_dir, "*_vision_combined_dataclean.xlsx"))
    if not hits:
        raise SystemExit(f"no *_vision_combined_dataclean.xlsx in {run_dir}")
    raw = glob.glob(os.path.join(run_dir, "*_vision_combined.xlsx"))
    frame = None
    if raw:
        frame = pd.read_excel(raw[0], dtype=str)
        frame["uid"] = [txt(u).upper() for u in frame["Unique ID"]]
    return cleaned_rows(hits[0]), frame


def _uid_key(u: str) -> str:
    """The cleaned file adds a dash some raw stems lack (``UHN000015`` -> ``UHN-000015``): compare
    without it."""
    return u.replace("-", "")


def cost_table(raw_a, raw_b, shared) -> list:
    rows = []
    keys = {_uid_key(u) for u in shared}
    for col, name in COST_COLUMNS.items():
        vals = []
        for raw in (raw_a, raw_b):
            if raw is None or col not in raw:
                vals.append(None)
                continue
            sel = raw[[_uid_key(u) in keys for u in raw["uid"]]]
            nums = pd.to_numeric(sel[col], errors="coerce").dropna()
            vals.append(round(float(nums.mean()), 5 if col == "vision_cad" else 1) if len(nums) else None)
        a, b = vals
        rows.append({"what": f"{name} per sheet", "A": a, "B": b,
                     "B vs A": f"{100 * (b - a) / a:+.0f}%" if a and b is not None else None})
    for label, raw in (("A", raw_a), ("B", raw_b)):
        if raw is not None and "vision_cad" in raw:
            sel = raw[[_uid_key(u) in keys for u in raw["uid"]]]
            rows.append({"what": f"{label}: CA$ on these sheets", label: round(float(pd.to_numeric(
                sel["vision_cad"], errors="coerce").fillna(0).sum()), 2)})
    return rows


def compare(rows_a: dict, rows_b: dict, labels: dict):
    """(per-column summary rows, changed-sheet rows) on the labelled sheets both runs have."""
    shared = sorted(set(rows_a) & set(rows_b) & set(labels))
    count = collections.defaultdict(collections.Counter)
    changed = []
    for u in shared:
        lab = labels[u]
        ca, cb = checks(lab, rows_a[u]), checks(lab, rows_b[u])
        for col in ca:
            truth, got_a, ok_a = ca[col]
            _t, got_b, ok_b = cb[col]
            if col == "Creation Date" and not txt(truth):
                continue
            c = count[col]
            c["n"] += 1
            c["A"] += bool(ok_a)
            c["B"] += bool(ok_b)
            if bool(ok_a) != bool(ok_b):
                c["gained" if ok_b else "lost"] += 1
                changed.append({"Unique ID": u, "column": col, "verdict": "gained" if ok_b else "lost",
                                "echo": txt(truth)[:120], "A": txt(got_a)[:120], "B": txt(got_b)[:120]})
        aa, ab = authors_counts(lab, rows_a[u]), authors_counts(lab, rows_b[u])
        c = count["Authors (exact list)"]
        c["n"] += 1
        c["A"] += aa["exact"]
        c["B"] += ab["exact"]
        if aa["exact"] != ab["exact"]:
            c["gained" if ab["exact"] else "lost"] += 1
            changed.append({"Unique ID": u, "column": "Authors (exact list)",
                            "verdict": "gained" if ab["exact"] else "lost",
                            "echo": "; ".join((lab.get("fields") or {}).get("Authors") or [])[:120],
                            "A": txt(rows_a[u].get("Authors"))[:120], "B": txt(rows_b[u].get("Authors"))[:120]})
    summary = [{"column": col, "sheets": c["n"], "A right": c["A"], "B right": c["B"], "B - A": c["B"] - c["A"],
                "gained": c["gained"], "lost": c["lost"]} for col, c in count.items()]
    return shared, summary, changed


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    rows_a, raw_a = load_run(args.run_a)
    rows_b, raw_b = load_run(args.run_b)
    uids = set(rows_a) | set(rows_b)
    # the org of each sheet: the raw files' vision_org (hold-out orgs such as honeywell are not in
    # score_echo's prefix table), plus the prefix table for a folder without a raw file
    orgs = {org_from_uid(u) for u in uids} - {""}
    for raw in (raw_a, raw_b):
        if raw is not None and "vision_org" in raw:
            orgs |= {txt(o) for o in raw["vision_org"] if txt(o)}
    labels = load_labels(sorted(orgs), uids)
    shared, summary, changed = compare(rows_a, rows_b, labels)
    costs = cost_table(raw_a, raw_b, shared)
    name_a = os.path.basename(args.run_a.rstrip("\\/"))
    out = args.out or os.path.join(args.run_b, f"compare_vs_{name_a}.xlsx")
    with pd.ExcelWriter(out) as xw:
        pd.DataFrame(summary).to_excel(xw, sheet_name="summary", index=False)
        pd.DataFrame(costs).to_excel(xw, sheet_name="cost", index=False)
        pd.DataFrame(changed).to_excel(xw, sheet_name="changed", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(f"A = {args.run_a}\nB = {args.run_b}\nlabelled sheets in both: {len(shared)}")
        print(pd.DataFrame(summary).to_string(index=False))
        print(pd.DataFrame(costs).fillna("").to_string(index=False))
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
