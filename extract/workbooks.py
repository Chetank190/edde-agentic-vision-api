"""The two workbooks, and the comparison with EDDE.

``raw_row``    one row of ``<name>_vision_combined.xlsx``: everything the agent read, as read,
               with the ``vision_*`` audit columns (evidence per field, cost, steps, what the
               cleaned file changed or blanked).
``cleaned_row`` one row of ``<name>_vision_combined_dataclean.xlsx``: EDDE's 30 cleaned columns.
               Disciplines and Buildings come from EDDE's own engines (``extract/classification.py``,
               run on the cleaned vision values); Quality is the agent's legibility grade (image_quality);
               Density is not filled from vision.
"""

import json
import os
import re
from typing import Dict, Iterable, List, Optional

import pandas as pd

from extract.classification import CLASSIFICATION_COLUMNS, disciplines_right
from extract.clean import Cleaned
from extract.evidence import authors_list
from extract.echo_rules import fix_unique_id, pdf_name, project_cell
from extract.schema import (ADMIN_STATUS, CLEANED_COLUMNS, EVIDENCE_FIELDS, NO, NO_DATE, NONE_ASSIGNED,
                            NONE_ASSIGNED_WHEN_BLANK, RASTER_DEFAULT_DPI, blank, job_cell, quality,
                            size_letter, text_or_none, unique_id)

ARCHITECT_COLUMNS = ("Architect 1", "Architect 2", "Architect 3", "Architect 4")

# CAD files delivered beside the drawings: listed with their drawing in Available Files / HC Loc or Orig File Name
COMPANION_EXTENSIONS = (".dwg",)
_ID_STEM = re.compile(r"(.*[-_])(\d+)")
_RANGE_STEM = re.compile(r"(.*[-_])(\d+)-(\d+)")
FILE_COLUMNS = ("Available Files", "HC Loc or Orig File Name")


def companion_files(drawing_name: str, folder_names: Iterable[str]) -> List[str]:
    """The CAD files in a drawing's folder that are its own: the same name (``GEN-07245.dwg`` for
    ``GEN-07245.pdf``), or a range name whose numbers cover it (``GEN-07280-07282.dwg`` for GEN-07280, 07281 and
    07282, same prefix and digit count). Cortnee's rule on SO-20260396 (QC, 2026-12-03): it gives her DWG list on
    128 of 129 rows. The same-name file first, then the ranges."""
    stem = os.path.splitext(os.path.basename(str(drawing_name)))[0].upper()
    own = _ID_STEM.fullmatch(stem)
    exact, ranged = [], []
    for name in folder_names or []:
        base, ext = os.path.splitext(os.path.basename(str(name)))
        if ext.lower() not in COMPANION_EXTENSIONS:
            continue
        base = base.upper()
        if base == stem:
            exact.append(name)
            continue
        m = _RANGE_STEM.fullmatch(base)
        if (m and own and m.group(1) == own.group(1) and len(m.group(2)) == len(m.group(3)) == len(own.group(2))
                and int(m.group(2)) <= int(own.group(2)) <= int(m.group(3))):
            ranged.append(name)
    return sorted(exact) + sorted(ranged)


def with_companions(row: dict, companions: List[str], columns=FILE_COLUMNS) -> dict:
    """A copy of ``row`` whose file columns list the drawing's companion files after it: ``A.pdf;A.dwg``."""
    if not companions:
        return row
    out = dict(row)
    for col in columns:
        if col in out and out[col]:
            have = [p for p in str(out[col]).split(";") if p.strip()]
            out[col] = ";".join(have + [c for c in companions if c not in have])
    return out

RAW_COLUMNS = (
    ["Image Path", "Page", "Unique ID", "Available Files", "Size", "Quality", "Document Type", "Document #",
     "Description", "Creation Date (as printed)", "Creation Date", "Project ID", "Project Name",
     "Client", "Site", "Building Address", "Authors", *ARCHITECT_COLUMNS, "Revision Number",
     "Revision Date (as printed)", "Revision Date", "Revision Name", "Revision Status", "Scale",
     "Drawn By", "Checked By", "Discipline (as printed)", "Date Format (as printed)", "Summary",
     "Key Details", "Notes (vision)"]
    + CLASSIFICATION_COLUMNS
    + ["vision_status", "vision_error", "vision_steps", "vision_seconds", "vision_cad",
       "vision_prompt_tokens", "vision_cached_tokens", "vision_completion_tokens", "vision_model",
       "vision_run_id", "vision_has_text_layer", "vision_text_incomplete",
       "vision_sheet_kind", "vision_route", "vision_plan_label", "vision_escalated",
       "vision_has_vectors", "vision_vector_plan"]
    + [f"vision_evidence_{f}" for f in EVIDENCE_FIELDS]
    + ["vision_summary_status", "vision_summary_proof", "vision_summary_unsupported", "vision_key_details_unprinted",
       "vision_unsure_fields",
       "vision_authors_unverified"]
    + ["vision_evidence_claimed", "vision_authors_evidence", "vision_blanked_in_cleaned",
       "vision_corrections", "vision_org", "vision_answer_json"]
)


def _joined(names) -> Optional[str]:
    return ";".join(names) if names else None


def _architects(names: List[str]) -> Dict[str, Optional[str]]:
    """EDDE's layout: one per column, the last column takes the overflow, ';'-joined."""
    out: Dict[str, Optional[str]] = {}
    for i, col in enumerate(ARCHITECT_COLUMNS):
        if i == len(ARCHITECT_COLUMNS) - 1:
            out[col] = _joined(names[i:])
        else:
            out[col] = names[i] if i < len(names) else None
    return out


# Larger than ANSI B (11 x 17 in): a drawing sheet. On the 167 labelled sheets the agent called 16
# text-heavy C/D/E sheets (general notes, specifications printed on a drawing sheet) "manual";
# Echo files every one of them as a Drawing.
DRAWING_SHEET_MIN_LONG_IN = 17.5


def doc_type(vision_type: Optional[str], width: float, height: float, kind: str,
             document_number: Optional[str] = None) -> str:
    """EDDE's rule: a sheet no bigger than letter / A4 is a Manual, unless vision reads it as a drawing with a sheet
    number: a drawing printed small (SO-20260391 VH-32672, E301 on letter paper; on the stored labelled sheets all 8
    such pages are Echo Drawings or Project Drawings, none a Manual, learning/34). A sheet bigger than 11 x 17 in is a
    Drawing, whatever is printed on it. In between, what vision says. A raster is measured as a 300 DPI scan."""
    if width and height:
        dpi = 72.0 if kind == "pdf" else RASTER_DEFAULT_DPI
        w_in, h_in = sorted((width / dpi, height / dpi))
        if kind == "pdf" and w_in <= 8.5 and h_in <= 11.7:
            drawn = (vision_type or "").lower() == "drawing" and not blank(document_number)
            return "Drawing" if drawn else "Manual"
        if h_in > DRAWING_SHEET_MIN_LONG_IN:
            return "Drawing"
    return "Manual" if (vision_type or "").lower() == "manual" else "Drawing"


def raw_row(*, path: str, page, answer: Optional[dict], status: str, error: str, steps: int, seconds: float,
            usage: Dict[str, float], evidence: Dict[str, object], cleaned: Cleaned, model: str, run_id: str,
            org: str, page_number: int = 0, cls: Optional[dict] = None,
            sheet_kind: Optional[dict] = None, plan_label: str = "", escalated: bool = False) -> dict:
    a = answer or {}
    authors = authors_list(a)
    row: Dict[str, object] = {c: None for c in RAW_COLUMNS}
    row.update({
        "Image Path": os.path.abspath(path), "Page": page_number, "Unique ID": unique_id(path),
        "Available Files": os.path.basename(path), "Size": size_letter(page.width, page.height, page.kind),
        "Quality": quality(a.get("image_quality")),
        "Document Type": (text_or_none(a.get("document_type")) or "").capitalize() or None,
        "Document #": text_or_none(a.get("document_number")), "Description": text_or_none(a.get("title")),
        "Creation Date (as printed)": text_or_none(a.get("issue_date_printed")),
        "Creation Date": text_or_none(a.get("issue_date_iso")),
        "Project ID": text_or_none(a.get("project_number")), "Project Name": text_or_none(a.get("project_name")),
        "Client": text_or_none(a.get("client")), "Site": text_or_none(a.get("site")),
        "Building Address": text_or_none(a.get("building_address")), "Authors": _joined(authors),
        **_architects(authors),
        "Revision Number": text_or_none(a.get("revision_number")),
        "Revision Date (as printed)": text_or_none(a.get("revision_date_printed")),
        "Revision Date": text_or_none(a.get("revision_date_iso")),
        "Revision Name": text_or_none(a.get("revision_name")),
        "Revision Status": text_or_none(a.get("revision_status")), "Scale": text_or_none(a.get("scale")),
        "Drawn By": text_or_none(a.get("drawn_by")), "Checked By": text_or_none(a.get("checked_by")),
        "Discipline (as printed)": text_or_none(a.get("discipline_printed")),
        "Date Format (as printed)": text_or_none(a.get("date_format_printed")),
        "Summary": text_or_none(a.get("summary")), "Notes (vision)": text_or_none(a.get("notes")),
        "Key Details": _joined([str(x) for x in (a.get("key_details") or []) if text_or_none(x)])
        if isinstance(a.get("key_details"), list) else None,
        "vision_summary_status": cleaned.summary_check.get("status"),
        "vision_summary_proof": cleaned.summary_check.get("proof"),
        "vision_summary_unsupported": "; ".join(cleaned.summary_check.get("unsupported") or []) or None,
        "vision_key_details_unprinted": "; ".join(b.split(": ", 1)[1] for b in cleaned.blanked
                                                  if b.startswith("key_details:")) or None,
        # the fields the model says it could not read with confidence (prompt, learning/35): where QC looks first
        "vision_unsure_fields": _joined([str(x) for x in (a.get("unsure_fields") or []) if text_or_none(x)])
        if isinstance(a.get("unsure_fields"), list) else None,
        # firms kept as read from the image beside an org author: the job's other sheets must show them too (jobwide)
        "vision_authors_unverified": "; ".join(cleaned.unverified_authors) or None,
        "vision_status": status, "vision_error": error or None, "vision_steps": steps, "vision_seconds": seconds,
        "vision_cad": round(usage.get("cad", 0.0), 5),
        "vision_prompt_tokens": usage.get("input_tokens", 0), "vision_cached_tokens": usage.get("cached_tokens", 0),
        "vision_completion_tokens": usage.get("output_tokens", 0), "vision_model": model, "vision_run_id": run_id,
        "vision_has_text_layer": bool(evidence.get("has_text")),
        "vision_text_incomplete": bool(evidence.get("text_incomplete")),
        "vision_sheet_kind": (sheet_kind or {}).get("kind"),
        "vision_route": (sheet_kind or {}).get("route"),
        "vision_plan_label": plan_label or None,
        "vision_escalated": bool(escalated),
        "vision_has_vectors": bool((sheet_kind or {}).get("has_vectors")),
        "vision_vector_plan": bool((sheet_kind or {}).get("vector_plan")),
        "vision_evidence_claimed": json.dumps(a.get("evidence"), ensure_ascii=False) if a.get("evidence") else None,
        "vision_authors_evidence": json.dumps(evidence.get("authors_each") or {}, ensure_ascii=False) or None,
        "vision_blanked_in_cleaned": "; ".join(cleaned.blanked) or None,
        "vision_corrections": "; ".join(cleaned.notes) or None,
        "vision_org": org or None,
        "vision_answer_json": json.dumps(a, ensure_ascii=False) if a else None,
    })
    for f in EVIDENCE_FIELDS:
        row[f"vision_evidence_{f}"] = evidence.get(f)
    for c in CLASSIFICATION_COLUMNS:
        if cls and cls.get(c) not in (None, ""):
            row[c] = cls[c]
    return row


def cleaned_row(*, path: str, page, cleaned: Cleaned, page_number: int = 0, cls: Optional[dict] = None,
                job: Optional[str] = None) -> dict:
    """``job``: the job folder's name (the server entry's input folder), for Echo's Jobs column (``job_cell``)."""
    v = cleaned.values
    uid = fix_unique_id(unique_id(path))
    name = pdf_name(uid)  # EDDE: Available Files and HC Loc or Orig File Name are "<Unique ID>.pdf"
    row: Dict[str, object] = {c: None for c in CLEANED_COLUMNS}
    row.update({
        "Unique ID": uid, "Description": v.get("title"), "Available Files": name,
        "Document #": v.get("document_number"), "Creation Date": v.get("issue_date_iso") or NO_DATE,
        "Document Type": doc_type(v.get("document_type"), page.width, page.height, page.kind, v.get("document_number")),
        "Project": project_cell(v.get("project_number"), v.get("project_name")),
        "Buildings": (cls or {}).get("buildings_cell") or NONE_ASSIGNED,
        "Disciplines": (cls or {}).get("disciplines_cell") or NONE_ASSIGNED,
        "Authors": _joined(v.get("authors")) or NONE_ASSIGNED,
        "Publishing Status": "Published", "Admin Status": ADMIN_STATUS,
        "Site": v.get("site") or NONE_ASSIGNED, "Revision Number": v.get("revision_number"),
        "Revision Date": v.get("revision_date_iso") or NO_DATE, "Revision Name": v.get("revision_name"),
        "Revision Status": v.get("revision_status"), "Markup Revision Date": NO_DATE,
        "HC Loc or Orig File Name": name, "Size": size_letter(page.width, page.height, page.kind),
        "Quality": quality(v.get("image_quality")),
        "Image Path": os.path.abspath(path), "Building Address": v.get("building_address"),
        "Summary": v.get("summary"),
        # QC's fixed values (learning/34)
        "Markups": NO, "HC Available": NO, "Jobs": job_cell(job),
    })
    for c in NONE_ASSIGNED_WHEN_BLANK:
        if blank(row.get(c)):
            row[c] = NONE_ASSIGNED
    return row


def frame(rows: Iterable[dict], columns: List[str]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=columns)


# -- comparison with EDDE ------------------------------------------------------------------

COMPARE_FIELDS = [  # (cleaned column, how to compare)
    ("Document #", "id"), ("Description", "text"), ("Creation Date", "date"), ("Project", "text"),
    ("Authors", "list"), ("Site", "text"), ("Revision Number", "id"), ("Revision Date", "date"),
    ("Revision Name", "text"), ("Revision Status", "text"), ("Size", "id"), ("Document Type", "id"),
    ("Building Address", "text"), ("Disciplines", "list"), ("Buildings", "list"),
]
# scored against Echo's own Disciplines label: the discipline alone, and the whole cell
DISCIPLINE_SCORES = (("Disciplines (primary in label)", "any"), ("Disciplines (primary = label's first)", "first"),
                     ("Disciplines (cell holds the whole label)", "covers"), ("Disciplines (cell = label)", "exact"))


def _norm(value) -> str:
    import re

    if value is None or (isinstance(value, float) and value != value):
        return ""
    s = str(value).strip()
    return "" if s.lower() in {"none assigned", "none", "nan", NO_DATE.lower()} else re.sub(r"[^0-9A-Z]", "", s.upper())


def _norm_list(value) -> set:
    import re

    if value is None or (isinstance(value, float) and value != value):
        return set()
    return {re.sub(r"[^0-9A-Z]", "", p.upper()) for p in re.split(r"[;\n]", str(value))
            if p.strip() and p.strip().lower() != "none assigned"} - {""}


def agree(kind: str, edde, vision) -> str:
    """same | different | only_edde | only_vision | both_blank"""
    if kind == "list":
        a, b = _norm_list(edde), _norm_list(vision)
    else:
        a, b = _norm(edde), _norm(vision)
    if not a and not b:
        return "both_blank"
    if not a:
        return "only_vision"
    if not b:
        return "only_edde"
    return "same" if a == b else "different"


def compare_frame(vision_clean: pd.DataFrame, edde_clean: Optional[pd.DataFrame],
                  labels: Optional[Dict[str, dict]] = None) -> pd.DataFrame:
    """One row per sheet and field: EDDE cleaned value, vision cleaned value, whether they agree
    (and, where the sheet has a hand label, which of them is right)."""
    from bench.labels import is_right

    label_map = {"Document #": "document_number", "Description": "title"}
    edde_by = {}
    if edde_clean is not None and not edde_clean.empty:
        key = "Available Files" if "Available Files" in edde_clean.columns else "Unique ID"
        for _, r in edde_clean.iterrows():
            edde_by[os.path.splitext(os.path.basename(str(r[key])))[0]] = r
    rows = []
    for _, v in vision_clean.iterrows():
        uid = v["Unique ID"]
        e = edde_by.get(uid)
        gold = ((labels or {}).get(uid) or {}).get("fields", {})
        for col, kind in COMPARE_FIELDS:
            ev = None if e is None else e.get(col)
            ev = None if ev is not None and pd.isna(ev) else ev
            vv = v.get(col)
            vv = None if vv is not None and pd.isna(vv) else vv
            lab = gold.get(label_map.get(col, ""))
            rows.append({
                "Unique ID": uid, "field": col, "edde": ev, "vision": vv,
                "agreement": "no_edde_row" if e is None else agree(kind, ev, vv),
                "label": lab,
                "edde_right": None if lab is None or e is None else is_right(label_map[col], ev, lab),
                "vision_right": None if lab is None else is_right(label_map[col], vv, lab),
            })
        # Disciplines: Echo's label is "Discipline;Sub;Sub", so score the discipline and the cell
        dlab = gold.get("disciplines")
        dv = v.get("Disciplines")
        de = None if e is None else e.get("Disciplines")
        for name, how in DISCIPLINE_SCORES:
            got, got_e = disciplines_right(dv, dlab), disciplines_right(de, dlab)
            rows.append({"Unique ID": uid, "field": name, "edde": de, "vision": dv,
                         "agreement": "no_edde_row" if e is None else agree("list", de, dv), "label": dlab,
                         "edde_right": None if got_e is None or e is None else got_e[how],
                         "vision_right": None if got is None else got[how]})
    return pd.DataFrame(rows)


def label_summary(cmp: pd.DataFrame, org_of: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """Per field and org: sheets with a hand label, how many vision got right (and EDDE, when
    its row exists). The labels are Echo's own Document # and title."""
    if cmp.empty or "vision_right" not in cmp:
        return pd.DataFrame()
    t = cmp[cmp["vision_right"].notna()].copy()
    if t.empty:
        return pd.DataFrame()
    t["org"] = t["Unique ID"].map(org_of or {}).fillna("")
    t["vision_right"] = t["vision_right"].astype(bool)
    rows = []
    for (field, org), g in list(t.groupby(["field", "org"])) + [((f, "ALL"), g) for f, g in t.groupby("field")]:
        e = g["edde_right"].dropna()
        rows.append({"field": field, "org": org, "labelled": len(g), "vision_right": int(g["vision_right"].sum()),
                     "vision_pct": round(100 * g["vision_right"].mean(), 1),
                     "edde_labelled": len(e), "edde_right": int(e.astype(bool).sum()) if len(e) else None})
    return pd.DataFrame(rows)


def agreement_summary(cmp: pd.DataFrame) -> pd.DataFrame:
    if cmp.empty:
        return cmp
    t = cmp.pivot_table(index="field", columns="agreement", values="Unique ID", aggfunc="count", fill_value=0)
    return t.reset_index()
