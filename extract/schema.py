"""Columns and small converters for the vision workbooks.

Two files per run, shaped like EDDE's own:

- ``<name>_vision_combined.xlsx``            the raw file: everything the vision agent read,
  one row per drawing, with ``vision_*`` audit columns (the sibling of EDDE's ``_combined.xlsx``)
- ``<name>_vision_combined_dataclean.xlsx``  the cleaned Echo file: EDDE's cleaned columns (30: two dropped),
  in EDDE's order and formats (the sibling of ``_combined_dataclean.xlsx``)
"""

import datetime
import os
import re
from typing import Optional

# What the agent submits (agent/prompts.py EXTRACT_ALL).
ANSWER_TEXT_FIELDS = (
    "document_number", "title", "issue_date_printed", "issue_date_iso", "project_number",
    "project_name", "client", "site", "building_address", "revision_number",
    "revision_date_printed", "revision_date_iso", "revision_name", "revision_status", "scale",
    "drawn_by", "checked_by", "discipline_printed", "date_format_printed", "document_type", "summary",
    "notes", "image_quality",
)
# Echo's Quality values (an assessment of the image, not a printed value: no evidence check)
QUALITY_VALUES = {"good": "Good", "bad": "Bad", "worst": "Worst"}


def quality(value) -> Optional[str]:
    """``Good`` / ``Bad`` / ``Worst`` from what the agent said, else None."""
    return None if blank(value) else QUALITY_VALUES.get(str(value).strip().lower())
# Fields checked against the PDF's own text (the evidence rule). ``authors`` is a list: each
# name is checked on its own. Dates are checked by the text as printed, not the ISO form.
EVIDENCE_FIELDS = (
    "document_number", "title", "issue_date_printed", "project_number", "project_name", "client",
    "site", "building_address", "authors", "revision_number", "revision_date_printed",
    "revision_name", "revision_status", "scale", "drawn_by", "checked_by", "discipline_printed",
    "date_format_printed",
)

# EDDE's cleaned Echo columns, in EDDE's order (edde_api_test_combined_dataclean.xlsx), less two the user dropped
# on 2026-12-08 after a check of all 76 org databases on baseline-cad-api: "Available Revisions" (no org has the
# field) and "Hardcopy Location" (only torontozoo / torontozoo_old; "HC Loc or Orig File Name" is another field).
CLEANED_COLUMNS = [
    "Unique ID", "Description", "Available Files", "Document #", "Creation Date", "Document Type",
    "Project", "Buildings", "Disciplines", "Authors", "Publishing Status",
    "Site", "Revision Number", "Revision Date", "Revision Name", "Revision Status", "Markups",
    "Markup Revision Contents", "Markup Revision Type", "Markup Revision Date", "HC Available",
    "HC Loc or Orig File Name", "Quality", "Size", "Jobs", "Admin Status",
    "Image Path", "Building Address", "Density", "Summary",
]
ADMIN_STATUS = "Master"  # user, 2026-12-08: every org has the field and Master is its usual value (lhsc 8,683 docs)
# user, 2026-12-08 (learning/34): what both QC'd jobs (SO-20260396 toh, SO-20260391 lhsc; 175 rows) write on every row.
# Markups is "Yes" on a marked-up scan (5 of 175), which edde-vision cannot see yet: QC changes those.
NO = "No"  # Markups, HC Available
# ... and "None Assigned" for these when the sheet gives nothing (Revision Status stays blank: the 2026-11-28 rule)
NONE_ASSIGNED_WHEN_BLANK = ("Document #", "Revision Number", "Revision Name", "Markup Revision Contents",
                            "Markup Revision Type")
# Echo's Jobs: the job number, "SO-20260391" (257,536 of 373,658 stored values have this shape; more add a suffix,
# "SO-20260258 - Baseline Operation Drawings"). Written only from a job folder whose name starts so.
JOB_FOLDER = re.compile(r"^[A-Z]{2,3}-\d{6,8}(?!\d)")


def job_cell(folder: Optional[str]) -> Optional[str]:
    """The job folder's name for Echo's Jobs column when it starts with a job number, else None."""
    name = str(folder or "").strip()
    return name if JOB_FOLDER.match(name) else None


NO_DATE = "0000-00-00"  # EDDE's cleaned file writes this for a missing date
NONE_ASSIGNED = "None Assigned"

# Same table and rule as utils.match_standard_size (inches).
STANDARD_SIZES = {"A": (8.5, 11), "B": (11, 17), "C": (17, 22), "D": (22, 34), "E": (34, 44)}
RASTER_DEFAULT_DPI = 300.0


def blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:
        return True
    return str(value).strip().lower() in {"", "none", "null", "nan", "n/a", "none assigned"}


def text_or_none(value) -> Optional[str]:
    return None if blank(value) else re.sub(r"\s+", " ", str(value)).strip()


def iso_date(value) -> Optional[str]:
    """``YYYY-MM-DD`` for a real, non-future date, else None."""
    if blank(value):
        return None
    m = re.fullmatch(r"\s*(\d{4})-(\d{2})-(\d{2})\s*", str(value))
    if not m:
        return None
    try:
        d = datetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    return d.isoformat() if datetime.date(1900, 1, 1) <= d <= datetime.date.today() else None


def size_letter(width: float, height: float, kind: str = "pdf") -> Optional[str]:
    """ANSI letter of a sheet: PDF points at 72 per inch, a raster as a 300 DPI scan."""
    if not width or not height:
        return None
    dpi = 72.0 if kind == "pdf" else RASTER_DEFAULT_DPI
    w, h = width / dpi, height / dpi
    best, best_diff = None, float("inf")
    for name, (sw, sh) in STANDARD_SIZES.items():
        diff = min(abs(w - sw), abs(w - sh)) + min(abs(h - sw), abs(h - sh))
        if diff < best_diff:
            best, best_diff = name, diff
    return best


def unique_id(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]
