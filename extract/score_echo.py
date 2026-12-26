"""Score a vision run's cleaned workbook against Echo's own rows, every comparable column, next to
EDDE's cleaned workbook for the same sheets. No Azure, no cost.

    veede-api\\Scripts\\python.exe edde-vision\\extract\\score_echo.py edde-vision\\runs\\<run> [<re-run> ...] [--no-edde] [--misses]

Labels: Echo's accepted row per Unique ID (``discipline_classification/training_data/orgs/<org>.jsonl``):
Document #, title, disciplines / sub-disciplines, Site, project Number, Creation Date, Revision
Number / Date / Status, buildings, Size, Quality, Document Type, Authors. The column rules are those
of ``EDDE_DocNumber_Test/tools/score_overall.py``, so a vision number and an EDDE number mean the same
thing; one fix: Project number strips a trailing ``.00`` on both sides, not on Echo's only. EDDE's rows default to ``EDDE_DocNumber_Test/run_check_on/<org>/<org>_combined_dataclean.xlsx``
(EDDE run of 2026-11-04). Writes ``<run>/echo_score.xlsx`` (summary, per org, misses).
"""

import argparse
import collections
import difflib
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
import pandas as pd  # noqa: E402

TEST_SET = os.path.join(config.WORKSPACE_ROOT, "EDDE_DocNumber_Test")
LABELS = os.path.join(config.WORKSPACE_ROOT, "discipline_classification", "training_data", "orgs")
BLANK = {"", "none assigned", "nan", "none", "n/a", "null", "tbd", "0000-00-00", "00-00-0000", "nat"}
ORG_OF_PREFIX = {"UHN": "uhn", "PMH": "uhn", "TGH": "uhn", "TWH": "uhn", "BENZ": "mbs", "CNT": "cn_tower"}


def txt(v) -> str:
    return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()


def blank(v) -> bool:
    return txt(v).lower() in BLANK


def norm(v) -> str:
    return re.sub(r"[^A-Z0-9]", "", txt(v).upper().replace("&", "AND"))


def num(v) -> str:
    s = txt(v)
    return s[:-2] if s.endswith(".0") else (s[:-3] if s.endswith(".00") else s)


def load_labels(orgs, uids) -> dict:
    out = {}
    for org in orgs:
        path = os.path.join(LABELS, f"{org}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if '"unique_id"' not in line:
                    continue
                r = json.loads(line)
                u = str(r.get("unique_id", "")).upper()
                if u in uids:
                    out[u] = r
    return out


def checks(label: dict, c) -> dict:
    """``{column: (truth, got, right)}`` with ``score_overall.py``'s rules."""
    f = label.get("fields") or {}

    def one(k):
        return (f.get(k) or [""])[0]

    eds = [x.strip() for x in txt(c.get("Disciplines")).split(";") if x.strip()]
    bld = [x for x in label.get("buildings") or [] if ">" not in x]
    title, desc = txt(label.get("title")), txt(c.get("Description"))
    ratio = difflib.SequenceMatcher(None, norm(title), norm(desc)).ratio() if title and desc else 0.0
    proj = txt(c.get("Project")).split(" - ")[0]
    return {
        "Document #": (one("Document #"), c.get("Document #"),
                       (blank(one("Document #")) and blank(c.get("Document #"))) or norm(one("Document #")) == norm(c.get("Document #"))),
        "Description (close to title)": (title, desc, bool(ratio >= 0.8 or (norm(desc) and norm(desc) in norm(title)))),
        "Discipline": ("; ".join(label.get("disciplines") or []), txt(c.get("Disciplines")),
                       bool(eds) and eds[0] in (label.get("disciplines") or [])),
        "Sub-discipline (any match)": ("; ".join(label.get("sub_disciplines") or []), txt(c.get("Disciplines")),
                                       bool(set(eds[1:]) & set(label.get("sub_disciplines") or []))),
        "Site": (label.get("site"), c.get("Site"), norm(label.get("site")) == norm(c.get("Site"))),
        # num() on both sides: score_overall.py strips ".00" from Echo's value only, so a printed
        # "130700.00" equal to Echo's "130700.00" counted as wrong (10 MBS sheets, EDDE too)
        "Project number": (one("Number"), proj, norm(num(one("Number"))) == norm(num(proj))),
        "Creation Date": (one("Creation Date"), c.get("Creation Date"),
                          txt(one("Creation Date"))[:10] == txt(c.get("Creation Date"))[:10]),
        "Revision Number": (one("Revision Number"), c.get("Revision Number"),
                            (blank(one("Revision Number")) and blank(c.get("Revision Number")))
                            or norm(num(one("Revision Number"))) == norm(num(c.get("Revision Number")))),
        "Revision Date": (one("Revision Date"), c.get("Revision Date"),
                          (blank(one("Revision Date")) and blank(c.get("Revision Date")))
                          or txt(one("Revision Date"))[:10] == txt(c.get("Revision Date"))[:10]),
        "Revision Status": (one("Revision Status"), c.get("Revision Status"),
                            norm(one("Revision Status")) == norm(c.get("Revision Status"))),
        "Buildings (building)": (bld[0] if bld else "", txt(c.get("Buildings")).split(";")[0],
                                 (not bld and blank(c.get("Buildings")))
                                 or (bool(bld) and norm(bld[0]) == norm(txt(c.get("Buildings")).split(";")[0]))),
        "Size": (one("Size"), c.get("Size"), norm(one("Size")) == norm(c.get("Size"))),
        "Quality": (one("Quality"), c.get("Quality"), norm(one("Quality")) == norm(c.get("Quality"))),
        "Document Type": (one("Document Type"), c.get("Document Type"), norm(one("Document Type")) == norm(c.get("Document Type"))),
    }


def authors_counts(label: dict, c) -> collections.Counter:
    f = label.get("fields") or {}
    truth = {norm(a) for a in f.get("Authors") or [] if txt(a)}
    got = {norm(a) for a in txt(c.get("Authors")).split(";") if txt(a) and not blank(a)}
    return collections.Counter(truth=len(truth), written=len(got), right=len(truth & got), exact=int(truth == got), n=1)


def score_rows(rows, labels, org_of) -> tuple:
    """(scores per (org, column), author counters per org, misses) for cleaned rows keyed by Unique ID."""
    score = collections.defaultdict(collections.Counter)
    authors = collections.defaultdict(collections.Counter)
    misses = []
    for u, c in rows.items():
        lab = labels.get(u)
        if lab is None:
            continue
        org = org_of.get(u, "")
        for col, (truth, got, ok) in checks(lab, c).items():
            if col == "Creation Date" and blank(truth):
                continue
            for key in ((org, col), ("ALL", col)):
                score[key]["n"] += 1
                score[key]["right"] += bool(ok)
            if not ok:
                misses.append({"Unique ID": u, "org": org, "column": col, "echo": txt(truth)[:120], "got": txt(got)[:120]})
        a = authors_counts(lab, c)
        authors[org] += a
        authors["ALL"] += a
    return score, authors, misses


def cleaned_rows(path) -> dict:
    d = pd.read_excel(path, dtype=str)
    return {txt(r["Unique ID"]).upper(): r for _, r in d.drop_duplicates("Unique ID").iterrows()}


def org_from_uid(u: str) -> str:
    return ORG_OF_PREFIX.get(u.split("-")[0], "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run_dir", nargs="+", help="one run, or a run then re-runs of some of its sheets "
                                                "(a later folder replaces an earlier one's rows, per sheet)")
    ap.add_argument("--no-edde", action="store_true")
    ap.add_argument("--edde-root", default=os.path.join(TEST_SET, "run_check_on"),
                    help="EDDE's run: <root>/<org>/<org>_combined_dataclean.xlsx (hold-out: EDDE_DocNumber_Test/holdout/runs)")
    ap.add_argument("--misses", action="store_true", help="print every miss")
    args = ap.parse_args(argv)

    vision, org_of = {}, {}
    for run_dir in args.run_dir:
        hits = glob.glob(os.path.join(run_dir, "*_vision_combined_dataclean.xlsx"))
        if not hits:
            print(f"no *_vision_combined_dataclean.xlsx in {run_dir}")
            return 2
        vision.update(cleaned_rows(hits[0]))
        raw = glob.glob(os.path.join(run_dir, "*_vision_combined.xlsx"))
        if raw:
            r = pd.read_excel(raw[0], dtype=str)
            org_of.update({fix: txt(o) for fix, o in zip((txt(x).upper() for x in r["Unique ID"]), r["vision_org"])})
    # the raw file keys by the file stem; the cleaned file by the fixed Unique ID (dash added)
    for u in vision:
        org_of.setdefault(u, org_from_uid(u))
    orgs = sorted({o for o in org_of.values() if o})
    labels = load_labels(orgs, set(vision))
    edde = {}
    if not args.no_edde:
        for org in orgs:
            p = os.path.join(args.edde_root, org, f"{org}_combined_dataclean.xlsx")
            if os.path.exists(p):
                edde.update({u: c for u, c in cleaned_rows(p).items() if u in vision})
    v_score, v_auth, v_miss = score_rows(vision, labels, org_of)
    e_score, e_auth, e_miss = score_rows(edde, labels, org_of) if edde else ({}, {}, [])
    # EDDE on exactly the same sheets as vision, so the two columns compare
    rows = []
    columns = list(dict.fromkeys(col for _org, col in v_score))
    for org in ["ALL"] + orgs:
        for col in columns:
            s = v_score.get((org, col))
            if not s:
                continue
            e = e_score.get((org, col), {}) if edde else {}
            rows.append({"org": org, "column": col, "sheets": s["n"], "vision_right": s["right"],
                         "vision_pct": round(100 * s["right"] / s["n"], 1) if s["n"] else None,
                         "edde_sheets": e.get("n") if e else None, "edde_right": e.get("right") if e else None,
                         "edde_pct": round(100 * e["right"] / e["n"], 1) if e and e.get("n") else None})
    for org in ["ALL"] + orgs:
        a = v_auth.get(org)
        if not a:
            continue
        e = e_auth.get(org) if edde else None
        rows.append({"org": org, "column": "Authors (exact list)", "sheets": a["n"], "vision_right": a["exact"],
                     "vision_pct": round(100 * a["exact"] / a["n"], 1) if a["n"] else None,
                     "edde_sheets": e["n"] if e else None, "edde_right": e["exact"] if e else None,
                     "edde_pct": round(100 * e["exact"] / e["n"], 1) if e and e["n"] else None})
        rows.append({"org": org, "column": "Authors (firms found / Echo's)", "sheets": a["truth"], "vision_right": a["right"],
                     "vision_pct": round(100 * a["right"] / a["truth"], 1) if a["truth"] else None,
                     "edde_sheets": e["truth"] if e else None, "edde_right": e["right"] if e else None,
                     "edde_pct": round(100 * e["right"] / e["truth"], 1) if e and e["truth"] else None})
        rows.append({"org": org, "column": "Authors (written that are right)", "sheets": a["written"], "vision_right": a["right"],
                     "vision_pct": round(100 * a["right"] / a["written"], 1) if a["written"] else None,
                     "edde_sheets": e["written"] if e else None, "edde_right": e["right"] if e else None,
                     "edde_pct": round(100 * e["right"] / e["written"], 1) if e and e["written"] else None})
    table = pd.DataFrame(rows)
    misses = pd.DataFrame(v_miss)
    if edde and not misses.empty:
        e_by = {(m["Unique ID"], m["column"]): m["got"] for m in e_miss}
        misses["edde"] = [e_by[(u, c)] if (u, c) in e_by else ("(right)" if u in edde else "(no EDDE row)")
                          for u, c in zip(misses["Unique ID"], misses["column"])]
    out = os.path.join(args.run_dir[0], "echo_score.xlsx")
    with pd.ExcelWriter(out) as xw:
        table.to_excel(xw, sheet_name="summary", index=False)
        misses.to_excel(xw, sheet_name="vision_misses", index=False)
        pd.DataFrame(e_miss).to_excel(xw, sheet_name="edde_misses", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(table[table["org"] == "ALL"].to_string(index=False))
        if args.misses and not misses.empty:
            print(misses.to_string(index=False))
    print(f"labelled sheets: {len(labels)} of {len(vision)}; EDDE rows on the same sheets: {len(edde)}")
    print("->", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
