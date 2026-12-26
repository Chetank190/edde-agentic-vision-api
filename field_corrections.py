"""
Safety-net corrections of columns Azure extracted from the title block.

Every rule changes a value only when the evidence is decisive, and otherwise
leaves Azure's value alone. Each change is written to the ``field_corrections``
audit column (raw Excel + MongoDB; the cleaned Echo file drops it) with the
original value. Measured on 173 labelled drawings read by Azure model
bls-custom-drawing-20-08-2026 (UHN, MBS, CN Tower): Site 38 -> 165 correct,
two-digit dates about +21, Revision Number 110 -> 127; nothing that was correct
was changed. Authors from the org's own list: exact author lists 14 -> 94 of 173.
Revision Status (blank before): right on 122 of 173.

The rules (each with its own switch in ``[FIELD_CORRECTIONS]``):

- **Site** (``site_from_org_sites``) -> one of the org's own site names when
  the org has only one site, or exactly one site is named in Azure's Site
  text, or in the drawing's OCR text, or by its initials ("TGH").
- **Site** (``site_from_project_name``) -> when those found nothing: the one
  site of a known org project whose full name is printed on the drawing.
- **Revision Status** (``revision_status_from_org_list``) -> the org's own
  status named in Azure's Revision Field ("ISSUED FOR IFC" -> Construction);
  AS BUILT on the sheet fills a blank or, as a revision row, overrides; the
  latest numbered bulletin printed wins, in the org's most-used spelling. Never
  replaces an existing value.
- **Revision Field** (``revision_field_from_pdf_text``; cleaned file: Revision
  Name) -> for a PDF with a text layer, a line not printed there becomes the one
  printed phrase it misreads ("Bulletin DGB" -> "Bulletin 098", "SSUED FOR" ->
  "ISSUED FOR"). Needs no org.
- **Revision Number** (``revision_number_from_pdf_row``) -> when Azure left it
  blank: the mark of the PDF revision row that prints Azure's Revision Field and
  Revision Date. Needs no org. With ``revision_number_replace_from_row`` it also
  replaces a value that row contradicts (HA-0059: the BY column's "EH" -> "2";
  173 + 35 labelled drawings: 4 fixed, none made worse; "02" vs "2" is no change).
  With ``revision_number_from_ocr_row`` a page without PDF text (text drawn as
  lines, about 1 in 9 PDFs; scans) reads the row from Azure's own OCR words
  (``utils.add_ocr_revision_row_mark``); where both exist they gave the same mark
  on 10 of 10 drawings. Dates may name the month ("26-JUN-24").
- **Two-digit dates** (``two_digit_year_first_dates``) -> year-first
  ("23/05/31" = 2023-05-31) only when that is the only real, non-future reading
  and the drawing is evidently modern (embedded PDF text, or a year from 1990
  on is printed). EDDE otherwise reads it as 1931-05-23 or not at all.
- **Revision Number** (``revision_number_cleanup``) -> the latest of several
  glued revision numbers ("9 8" -> "9"); stray punctuation ("4." -> "4").
- **Authors** (``drop_author_initials``) -> drafter initials such as "S.M."
  are dropped from the architect columns.
- **Authors** (``authors_from_org_list``) -> the org's own author names
  (baseline-cad-api ``/authors``): Azure's values in the org's spelling, plus
  org authors printed on the drawing, scoped to the drawing's site; never the
  org's own name from the text alone.
- **Document #** (``document_number_drop_unprinted``) -> blank when the value
  has no digit and is printed nowhere: document_number_check did not find it
  in the PDF text, and Azure's OCR text does not contain it (CN Tower logo read
  as "IUNUIUS" / "TMP CUNUIUS": 11 of 11 wrong on 224 labelled drawings, none
  right lost). Done here, after classification, because the logo names the
  consultant and helps the discipline (blanked first, 2 of 11 got worse).
- **Document #** (``document_number_from_pdf_title_block``) -> when still blank:
  the sheet number printed in the PDF's own title block, beside a SHEET NO. /
  DWG NO. label, else the one "<number> - <title>" line in the largest type
  (pdf_title_block.py; rules ``pdf_sheet_label`` / ``pdf_title_line``).
- **Description** (``description_from_pdf_title_line``) -> when blank: that
  title line's title ("SK7 - INTERIOR ELEVATIONS" -> "INTERIOR ELEVATIONS").

The cleaned Echo file also leaves out review-flagged Building guesses
(``drop_review_flagged_buildings``, applied in ``utils_dataclean``).

Runs after discipline and Building classification, so their inputs are
unchanged. Nothing here raises into a pipeline run.
"""
from __future__ import annotations

import bisect
import configparser
import datetime
import difflib
import logging
import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from vision_engine import edde_authors, org_locations_fetch
from document_number_check import DOCUMENT_ID_COLUMN, NOT_FOUND as DOCUMENT_NOT_FOUND, printed_nowhere
from document_number_check import STATUS_COLUMN as DOCUMENT_CHECK_COLUMN
from pdf_title_block import TITLE_LINE_RULE, title_block_values

_logger = logging.getLogger(__name__)

SECTION = "FIELD_CORRECTIONS"
AUDIT_COLUMN = "field_corrections"
DEFAULT_SETTINGS: Dict[str, bool] = {
    "site_from_org_sites": True,
    "two_digit_year_first_dates": True,
    "revision_number_cleanup": True,
    "drop_author_initials": True,
    "authors_from_org_list": True,
    "revision_status_from_org_list": True,
    "site_from_project_name": True,
    # A blank Project Name <- the project title printed beside a PROJECT TITLE / PROJECT NAME:
    # / PROJECT: label in the OCR text (before the Site-text rule below).
    "project_name_from_printed_title": True,
    # A blank Project Name <- Azure's Site text when that is no org site (after the Site rules).
    "project_name_from_site": True,
    # Cleaned Echo file only (utils_dataclean.blank_review_flagged_buildings).
    "drop_review_flagged_buildings": True,
    # PDFs with a text layer only; need no org.
    "revision_field_from_pdf_text": True,
    "revision_number_from_pdf_row": True,
    # With revision_number_from_pdf_row: also replace a Revision Number the row contradicts.
    "revision_number_replace_from_row": True,
    # With revision_number_from_pdf_row: a page without PDF text uses Azure's OCR words.
    "revision_number_from_ocr_row": True,
    # Needs document_number_check's status (not_found_in_pdf_text) and the OCR text.
    "document_number_drop_unprinted": True,
    # Blank values only, from the PDF's own title block (pdf_title_block.py).
    "document_number_from_pdf_title_block": True,
    "description_from_pdf_title_line": True,
    # A numeric date read in the order of a format label ("DY MM YR", "MM/DD/YY", "YY/MM/DD")
    # printed near that date; the sheet's other dates keep EDDE's reading.
    "date_order_from_nearby_label": True,
}
REVISION_STATUS_COLUMN = "revision status"
REVISION_FIELD_COLUMN = "revision_field"
DESCRIPTION_COLUMN = "description"
# Echo field names read through baseline-cad-api /authors?field_name=...
REVISION_STATUS_FIELD = "Revision Status"
PROJECT_NAME_FIELD = "Name"
# Azure's date text, saved before EDDE converts it (utils.datetime_change).
RAW_DATE_COLUMNS = {
    "creation_date": "field_corrections_raw_creation_date",
    "revision_date": "field_corrections_raw_revision_date",
    "markup_revision_date": "field_corrections_raw_markup_revision_date",
}
ARCHITECT_COLUMNS = ("architect_1", "architect_2", "architect_3", "architect_4")
# The revision-row mark read from Azure's OCR words (utils.analyze_read); working
# column, dropped once the corrections have run.
OCR_ROW_MARK_COLUMN = "field_corrections_ocr_row_mark"
# The order ("DMY", "MDY", "YMD") of a format label printed near each date, read from
# Azure's OCR lines and the date field's own position (utils.add_ocr_date_orders); working
# columns, dropped once the corrections have run.
DATE_ORDER_COLUMNS = {
    "creation_date": "field_corrections_date_order_creation_date",
    "revision_date": "field_corrections_date_order_revision_date",
    "markup_revision_date": "field_corrections_date_order_markup_revision_date",
}

_BLANK = {"", "none assigned", "nan", "none", "null", "n/a"}
_PLACEHOLDER_SITES = {"", "tbd", "none assigned", "n/a", "unknown", "none"}
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_INITIALS = re.compile(r"^(?:[A-Z]\.\s?){1,3}$|^[A-Z]\.[A-Z]\.?$")
_TWO_DIGIT_TRIPLE = re.compile(r"(?<!\d)(\d{2})[-/. ](\d{2})[-/. ](\d{2})(?!\d)")
_FOUR_DIGIT_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_OLDEST_PLAUSIBLE = datetime.date(1950, 1, 1)
_MODERN_FROM_YEAR = 1990


@dataclass
class OrgAuthor:
    """One author of the org, all its stored spellings merged."""

    name: str  # the org's most-used spelling
    count: int  # documents listing it
    sites: Dict[str, int] = field(default_factory=dict)


@dataclass
class FieldCorrectionContext:
    settings: Dict[str, bool] = field(default_factory=lambda: dict(DEFAULT_SETTINGS))
    site_names: List[str] = field(default_factory=list)
    # author_core -> OrgAuthor, from baseline-cad-api /authors; empty = rule inactive
    authors: Dict[str, OrgAuthor] = field(default_factory=dict)
    # [{"name", "document_count", "sites"}] for Revision Status / project Name; empty = inactive
    revision_statuses: List[dict] = field(default_factory=list)
    projects: List[dict] = field(default_factory=list)
    # The org code; its own name is never added as an author from the OCR text.
    org_db: str = ""


def is_blank(value) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in _BLANK


# --- settings + context -----------------------------------------------------


def load_field_correction_settings(config_path) -> Dict[str, bool]:
    """The switches in ``DEFAULT_SETTINGS``; missing or unreadable values mean on."""
    settings = dict(DEFAULT_SETTINGS)
    parser = configparser.ConfigParser(interpolation=None)
    try:
        if not parser.read(Path(config_path), encoding="utf-8") or not parser.has_section(SECTION):
            return settings
    except (OSError, configparser.Error) as exc:
        _logger.warning("config.ini unreadable for [%s] (%s); corrections on", SECTION, exc)
        return settings
    for key in settings:
        raw = str(parser.get(SECTION, key, fallback="")).strip().lower()
        if raw in _FALSE:
            settings[key] = False
        elif raw and raw not in _TRUE:
            _logger.warning("[%s] %s = %r is not 0/1; left on", SECTION, key, raw)
    return settings


def prepare_field_corrections(org_db: str, config_path) -> FieldCorrectionContext:
    """Settings plus the org's site names (from baseline-cad-api). Never raises."""
    settings = load_field_correction_settings(config_path)
    names: List[str] = []
    if str(org_db or "").strip() and (settings["site_from_org_sites"] or settings["site_from_project_name"]):
        try:
            names = [
                str(name)
                for name in (org_locations_fetch.get_org_locations(org_db) or {})
                if str(name).strip().lower() not in _PLACEHOLDER_SITES
            ]
        except Exception as exc:  # noqa: BLE001 - corrections must never stop a run
            _logger.warning("Org sites unavailable for %r (%s); Site left as extracted", org_db, exc)
    authors: Dict[str, OrgAuthor] = {}
    if str(org_db or "").strip() and settings["authors_from_org_list"]:
        try:
            authors = build_author_index(edde_authors.get_org_authors(org_db))
        except Exception as exc:  # noqa: BLE001
            _logger.warning("Org authors unavailable for %r (%s); Authors left as extracted", org_db, exc)
    statuses: List[dict] = []
    projects: List[dict] = []
    for switch, field_name, target in (
        ("revision_status_from_org_list", REVISION_STATUS_FIELD, statuses),
        ("site_from_project_name", PROJECT_NAME_FIELD, projects),
    ):
        if str(org_db or "").strip() and settings[switch]:
            try:
                target.extend(edde_authors.get_org_field_values(org_db, field_name))
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Org %s list unavailable for %r (%s); rule off for this run", field_name, org_db, exc)
    _logger.info(
        "Field corrections | %s | org_db=%r org_sites=%d org_authors=%d org_statuses=%d org_projects=%d",
        " ".join(f"{k}={int(v)}" for k, v in settings.items()),
        org_db,
        len(names),
        len(authors),
        len(statuses),
        len(projects),
    )
    return FieldCorrectionContext(
        settings=settings, site_names=names, authors=authors,
        revision_statuses=statuses, projects=projects, org_db=str(org_db or "").strip(),
    )


# --- Site -------------------------------------------------------------------


def _initials(name: str) -> str:
    words = [w for w in re.findall(r"[A-Za-z]+", name) if w.lower() not in {"of", "the", "and"}]
    return "".join(w[0] for w in words).upper()


# A project name printed on the drawing names its site when Echo has that
# project at exactly one site. Measured: 14 of 14 right on the drawings the
# other Site rules could not place (173 labelled drawings, each left out of
# its own org list).
PROJECT_MIN_DOCUMENTS = 2
PROJECT_MIN_CHARS = 10


def site_from_project(ocr_text, site_names, projects) -> Optional[str]:
    """The one org site of the known projects printed in ``ocr_text``, or None."""
    sites = [s for s in site_names or [] if str(s).strip().lower() not in _PLACEHOLDER_SITES]
    if not sites or not projects:
        return None
    site_keys = {_author_text(s) for s in sites}
    text = f" {_author_text(ocr_text)} "
    found = set()
    for project in projects:
        key = _author_text(project.get("name"))
        if (
            int(project.get("document_count") or 0) < PROJECT_MIN_DOCUMENTS
            or len(key) < PROJECT_MIN_CHARS
            or len(key.split()) < 2
            or key in site_keys
            or f" {key} " not in text
        ):
            continue
        where = {s for s, n in (project.get("sites") or {}).items() if n and s in sites}
        if len(where) == 1:
            found |= where
    return found.pop() if len(found) == 1 else None


def correct_site(value, ocr_text, site_names, projects=None, name_rules=True) -> Tuple[object, str]:
    """(value, rule): rule is "" when Azure's value stands.

    ``name_rules`` (site_from_org_sites) runs the site-name rules; ``projects``
    (site_from_project_name) adds the printed-project rule, used only when the
    name rules found nothing.
    """
    if not name_rules:
        site = site_from_project(ocr_text, site_names, projects)
        current = "" if is_blank(value) else str(value).strip()
        return (site, "project_named_in_ocr") if site and site != current else (value, "")
    from vision_engine.edde_building import _norm, canonical_site, findable_in_text

    sites = [s for s in site_names or [] if str(s).strip().lower() not in _PLACEHOLDER_SITES]
    if not sites:
        return value, ""
    current = "" if is_blank(value) else str(value).strip()
    if len(sites) == 1:
        return (value, "") if current == sites[0] else (sites[0], "single_site")
    if current in sites:
        return value, ""
    if current:
        canon = canonical_site(current, sites)
        if canon in sites:
            return canon, "named_in_site"
    padded = f" {_norm(ocr_text or '')} "
    named = {s for s in sites if findable_in_text(s) and f" {_norm(s)} " in padded}
    if len(named) == 1:
        return named.pop(), "named_in_ocr"
    if current:
        tokens = {t for t in re.findall(r"\b[A-Za-z]{3,5}\b", current) if t.isupper()}
        matches = [s for s in sites if len(_initials(s)) >= 3 and _initials(s) in tokens]
        if len(matches) == 1:
            return matches[0], "initials_in_site"
    site = site_from_project(ocr_text, sites, projects)
    if site:
        return site, "project_named_in_ocr"
    return value, ""


# --- Project Name from a Site that is no org site -----------------------------
#
# Azure's custom model leaves Project Name blank (10 of 10 drawings, NOORIENT-1121) and
# often reads the title block's project line into Site ("BLOCK 19 DEVELOPMENT PHASE 1
# CN PLAZA/GARAGE", "ALTERATIONS TO NURSERY ELIZ.WING."). EDDE's cleaning then writes
# Project as "<Project ID> - <Project Name>".


# A Site text naming a firm is no project (jan3360: "grado arquitectura", the architect).
_FIRM_WORDS = frozenset({
    "ARCHITECTS", "ARCHITECT", "ARCHITECTURE", "ARCHITECTES", "ARQUITECTURA", "ARQUITECTOS", "ARQUITECTO",
    "ENGINEERS", "INGENIEROS", "CONSULTANTS", "CONSULTING", "ASSOCIATES", "ASOCIADOS",
    "INC", "LTD", "LIMITED", "LLP", "LLC", "CORP", "CORPORATION",
})


# A Site text that is only an issue stamp is no project either (HS-0072, 2026-11-23: Site
# "PRELIMINARY" became Echo Project "None Assigned - PRELIMINARY"). Only the whole text counts:
# "PRELIMINARY DESIGN HOLY ANGELS PLAYGROUND" is still a project.
_STATUS_STAMP = re.compile(
    r"(?:PRELIMINARY|DRAFT|FINAL|SUPERSEDED|VOID|AS[\s-]?BUILTS?|RECORD\s+DRAWINGS?"
    r"|(?:NOT\s+)?(?:ISSUED\s+)?FOR\s+(?:REVIEW|PERMIT|TENDER|CONSTRUCTION|COORDINATION|PRICING|BID|"
    r"INFORMATION|APPROVAL|DISCUSSION))(?:\s+ONLY)?",
    re.I,
)


def project_name_from_site(site, project_name, site_names) -> Tuple[object, str]:
    """(project_name, rule): the Site text, as one line, when it is no org site, names no
    firm, is no issue stamp and the Project Name is blank; rule is "" when Project Name
    stands. Needs the org's sites: without them a site can't be told from a project."""
    sites = {str(s).strip().lower() for s in site_names or [] if str(s).strip().lower() not in _PLACEHOLDER_SITES}
    if not sites or not is_blank(project_name) or is_blank(site):
        return project_name, ""
    text = " ".join(str(site).split())
    if text.count('"') % 2:  # a stray quote from the OCR ('"INGENIERIA Y DETALLE')
        text = text.replace('"', "")
    text = text.strip(" \"',;:")
    if text.lower() in _PLACEHOLDER_SITES or text.lower() in sites:
        return project_name, ""
    if any(word in _FIRM_WORDS for word in re.findall(r"[A-Z]+", text.upper())):
        return project_name, ""
    if _STATUS_STAMP.fullmatch(text):
        return project_name, ""
    return text, "site_not_an_org_site"


# --- Project Name printed beside a project label ------------------------------
#
# Title blocks print the project beside a label: "Project Title: SINK REPLACEMENT 14TH
# FLOOR …" (UHN-000019, whose Site read "Cancer Centre UHN"), "PROJECT: 1800 ALTA VISTA"
# (CBS-03670, Site blank). On the server's 145 drawings (2026-11-22) these labels gave 24
# names; a bare "PROJECT" is general-notes prose, "Project Name and Address" a heading, and
# Spanish "PROYECTO:" the designer's initials (MEX-04115 "L.C.M.C."), so those are not used.

_PROJECT_LABEL = re.compile(
    r"(?<![A-Za-z])(?:PROJECT\s+TITLE\s*:?|PROJECT\s+NAME\s*:(?!\s*AND\b)|PROJECT\s*:)\s*", re.I
)
# The title block's next label ends the name.
_PROJECT_NAME_END = re.compile(
    r"(?<![A-Za-z])(?:SHEET|DRAWING|DWG|SCALE|DATE|DRAWN|CHECKED|REV(?:ISION)?|CLIENT|OWNER|ARCHITECT|"
    r"ENGINEER|JOB|NO\.|NUMBER|PROJECT|TITLE|ISSUED|SEAL|STAMP|CONSULTANT|FILE\s+NAME|IRC\s*#|W\.O\.)(?![A-Za-z])",
    re.I,
)
# "TGH CHANGE ROOM 200 ELIZABETH STREET TORONTO, ON": the address after the name.
_STREET_ADDRESS = re.compile(
    r"\s+\d{1,5}\s+(?:[A-Za-z.'-]+\s+){1,3}(?:STREET|ST|AVENUE|AVE|ROAD|RD|BLVD|BOULEVARD|DRIVE|DR|WAY|LANE)\b.*$",
    re.I,
)
# A dimension or an "@" spacing is a drawing note, not a project ("500mmø TRIPLE BIRCH").
_DIMENSION = re.compile(r"\d\s*(?:MM|CM|M|FT|IN)(?![A-Za-z])|\d['\"]|@", re.I)
PROJECT_NAME_MAX_WORDS = 12


def printed_project_name(ocr_text, project_id="") -> Optional[str]:
    """The first project name printed beside a PROJECT TITLE / PROJECT NAME: / PROJECT:
    label in the OCR text, up to the title block's next label, without a street address;
    None when there is none. A value that starts with the Project ID, starts with a list
    number ("1. REVIEW"), holds a dimension, or has fewer than two words is not a name."""
    text = str(ocr_text or "")
    pid = "" if is_blank(project_id) else str(project_id).strip().upper()
    for match in _PROJECT_LABEL.finditer(text):
        rest = text[match.end(): match.end() + 240]
        end = _PROJECT_NAME_END.search(rest)
        value = _STREET_ADDRESS.sub("", " ".join((rest[: end.start()] if end else rest).split()))
        words = value.split()
        for at in range(2, len(words)):
            head = " ".join(words[:at])
            if re.fullmatch(r"[a-z]{2,}", words[at]) and head == head.upper():
                words = words[:at]  # a lower-case word ends an upper-case title (a logo follows)
                break
        value = " ".join(words[:PROJECT_NAME_MAX_WORDS]).strip(" :.,;-\"'")
        if pid and value.upper().startswith(pid):
            continue
        if _DIMENSION.search(value) or re.match(r"\d+[.)]\s", value):
            continue
        if len([word for word in value.split() if sum(c.isalpha() for c in word) >= 2]) < 2:
            continue
        return value
    return None


# --- Revision Status from the org's own status list ---------------------------
#
# EDDE never filled Revision Status. Azure's Revision Field holds the issue stamp
# ("ISSUED FOR CONSTRUCTION", "AS-BUILT"); mapped onto the org's own values it was
# right on 117 of 173 labelled drawings, 86% of fills. A value is written only
# when the status is named in Azure's Revision Field or printed on the sheet.

_STATUS_SYNONYMS = (
    ("RECORD DRAWINGS", "AS BUILT"), ("RECORD DRAWING", "AS BUILT"),
    ("AS BUILTS", "AS BUILT"), ("ASBUILT", "AS BUILT"), ("IFC", "CONSTRUCTION"),
)
# When a stamp names several stages, the later one is the drawing's status.
_STATUS_LIFECYCLE = ("REVIEW", "PERMIT", "TENDER", "CONSTRUCTION", "AS BUILT")
_BULLETIN = re.compile(r"BULLETIN (\d{1,4})")
_BULLETIN_PRINTED = re.compile(r" BULLETIN (\d{1,4})(?= )")
STATUS_MIN_DOCUMENTS = 5
# A numbered bulletin is a specific identifier, so one Echo drawing is enough (MBS
# "Bulletin 098" is on 3). The same number in several spellings ("Bulletin 030" on
# 178 drawings, "Bulletin 30" on 10) is written in the org's most-used one.
BULLETIN_MIN_DOCUMENTS = 1
STATUS_MIN_CHARS = 4
# "THESE BASELINE OPERATION DRAWINGS HAVE NOT BEEN DEEMED AS-BUILT" says the
# opposite of a stamp (held-out TLDSB drawing, label "Plans"). Only these words
# may sit between NOT and AS BUILT, so "DO NOT PRINT TO OTHER SCALE  AS-BUILT"
# (a UHN title block followed by the real stamp) still counts.
_NEGATED_AS_BUILT = re.compile(r" NOT (?:(?:BEEN|BE|DEEMED|CONSIDERED|AN|A|YET|TO|ISSUED|FOR) ){0,4}AS BUILT(?= )")
# General notes say "SUBMIT AS-BUILT DRAWINGS" on sheets that are not as-builts, so
# an AS BUILT anywhere on the sheet only fills a blank; it overrides the status Azure's
# Revision Field named only as a revision row ("AS-BUILT 1 2025-10-08"). Measured on
# 173 test + 35 held-out drawings: right 138 -> 141 of 207, same number filled.
_AS_BUILT_REVISION_ROW = re.compile(r" AS BUILT (?=\d)")


def _status_text(value) -> str:
    text = f" {_author_text(value)} "
    for old, new in _STATUS_SYNONYMS:
        text = text.replace(f" {old} ", f" {new} ")
    return _NEGATED_AS_BUILT.sub(" NOT", text)


def correct_revision_status(current, revision_field, ocr_text, statuses) -> Tuple[object, str]:
    """(value, rule) from the org's status list; never replaces an existing value."""
    if not is_blank(current):
        return current, ""
    best: Dict[str, Tuple[str, int]] = {}
    for entry in statuses or []:
        key = _author_text((entry or {}).get("name"))
        count = int((entry or {}).get("document_count") or 0)
        need = BULLETIN_MIN_DOCUMENTS if _BULLETIN.fullmatch(key) else STATUS_MIN_DOCUMENTS
        if count >= need and len(key) >= STATUS_MIN_CHARS and (key not in best or count > best[key][1]):
            best[key] = (str(entry["name"]).strip(), count)
    if not best:
        return current, ""
    field_text = _status_text(revision_field)
    sheet = _status_text(ocr_text)
    value, rule = current, ""
    hits = [key for key in best if f" {key} " in field_text]
    if hits:
        key = max(hits, key=lambda k: (_STATUS_LIFECYCLE.index(k) if k in _STATUS_LIFECYCLE else -1, len(k)))
        value, rule = best[key][0], "named_in_revision_field"
    if "AS BUILT" in best and value != best["AS BUILT"][0]:
        if (is_blank(value) and " AS BUILT " in sheet) or _AS_BUILT_REVISION_ROW.search(sheet):
            value, rule = best["AS BUILT"][0], "as_built_on_sheet"
    bulletins: Dict[int, str] = {}
    for key in best:
        match = _BULLETIN.fullmatch(key)
        if match:
            number = int(match.group(1))
            if number not in bulletins or best[key][1] > best[bulletins[number]][1]:
                bulletins[number] = key
    if bulletins:
        printed = [int(n) for n in _BULLETIN_PRINTED.findall(field_text + sheet) if int(n) in bulletins]
        if printed and best[bulletins[max(printed)]][0] != value:
            value, rule = best[bulletins[max(printed)]][0], "latest_bulletin"
    return value, rule


# --- Revision Field + Revision Number from the PDF's own text ------------------
#
# Azure misreads small or rotated revision tables: "Bulletin DGB" for the printed
# "Bulletin 098" (MBS AC147), "SSUED FOR CONSTRUCTION" with the first letter cut
# off. For a PDF with a text layer, a Revision Field line that is not printed is
# replaced by the one printed phrase on a single line that it misreads. Digits only
# ever come from a look-alike letter (D -> 0, G -> 9, B -> 8 ...), so another
# bulletin number is never picked. Measured on 173 test + 35 held-out + 6 joy
# drawings: 12 lines repaired, each to the printed text; nothing else changed.
#
# Revision Number, when Azure left it blank, is the mark at the start of the PDF
# revision row that prints both Azure's Revision Field and Azure's Revision Date
# (row "2  10-08-2015  Bulletin 098"). Same sets: 14 filled, all right; where Azure
# had the number right the row agreed 36 of 36 times.

_LOOKALIKE_LETTERS = {"0": "ODQU", "1": "ILT|!J", "2": "Z", "4": "A", "5": "S", "6": "GB", "7": "T", "8": "B", "9": "GQ"}
_LOOKALIKE = frozenset(
    pair for digit, letters in _LOOKALIKE_LETTERS.items() for letter in letters
    for pair in ((digit, letter), (letter, digit))
)
# A one-letter misread is trusted only in a word at least this long ("AB-BUILT").
_MISREAD_MIN_CHARS = 6
# A cut-off start of the first word: at most this many letters ("SSUED" -> "ISSUED").
_CUT_MAX_CHARS = 2
_REV_MARK = re.compile(r"[A-Za-z0-9]{1,3}")
_DATE_TOKEN = re.compile(r"(\d{1,4})[-/.](\d{1,2})[-/.](\d{2,4})")
# Day, month name, year in one token: "26-JUN-24", "18-Jun-2024", "26JUN24" (Blue Imp).
_MONTH_DATE_TOKEN = re.compile(r"(\d{1,2})[-/.]?([A-Za-z]{3,9})[-/.]?(\d{2}|\d{4})")
_MONTH_NAMES = ("JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
                "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER")
# Words share a revision row when their centres are within this share of the field's height.
_ROW_BAND = 0.6
# Azure OCR words share a row when they overlap the field's height by at least this share
# of the smaller height: a mark centred on a two-line cell (HA-0059) is on the row, the
# next row is not. Measured on 101 drawings with OCR boxes: same rows as _ROW_BAND.
_ROW_OVERLAP = 0.5


def _lookalike(azure: str, printed: str) -> bool:
    return len(azure) == len(printed) and all(
        a == p or (a, p) in _LOOKALIKE for a, p in zip(azure, printed))


def _digits(text: str) -> str:
    return "".join(ch for ch in text if ch.isdigit())


def _token_misread(azure: str, printed: str, first: bool, several: bool) -> bool:
    """Azure's token is the printed one read wrongly (both upper case)."""
    if azure == printed or _lookalike(azure, printed):
        return True
    cut = len(printed) - len(azure)
    if (first and several and len(azure) >= 3 and 1 <= cut <= _CUT_MAX_CHARS
            and printed.endswith(azure) and printed[:cut].isalpha()):
        return True
    return (len(printed) >= _MISREAD_MIN_CHARS and _digits(azure) == _digits(printed)
            and any(ch.isalpha() for ch in printed) and _one_edit_apart(azure, printed))


def _printed_matches(line: str, page_text: str) -> List[str]:
    """Printed one-line phrases that ``line`` misreads, distinct, as printed."""
    want = line.upper().split()
    several = len(want) > 1
    found: Dict[str, str] = {}
    for text_line in page_text.splitlines():
        tokens = text_line.split()
        for start in range(len(tokens) - len(want) + 1):
            window = tokens[start:start + len(want)]
            upper = [t.upper() for t in window]
            if upper == want or (several and not any(a == p for a, p in zip(want, upper))):
                continue
            if all(_token_misread(a, p, i == 0, several) for i, (a, p) in enumerate(zip(want, upper))):
                found.setdefault(" ".join(upper), " ".join(window))
    return list(found.values())


def printed_revision_field(value, page_text: Optional[str]) -> Tuple[object, str]:
    """(value, rule): each Revision Field line not printed in the PDF text, repaired
    to the one printed phrase it misreads; otherwise Azure's value unchanged."""
    from document_number_check import phrase_in_text

    if is_blank(value) or page_text is None:
        return value, ""
    lines, changed = [], False
    for line in str(value).splitlines():
        line = line.strip()
        if not line:
            continue
        if not phrase_in_text(line, page_text):
            matches = _printed_matches(line, page_text)
            if len(matches) == 1:
                line, changed = matches[0], True
        lines.append(line)
    return ("\n".join(lines), "repaired_from_pdf_text") if changed else (value, "")


def _month_number(name: str) -> Optional[int]:
    """1-12 for a month name or its abbreviation ("JUN", "Sept", "JUNE"); else None."""
    name = name.upper()
    for number, full in enumerate(_MONTH_NAMES, start=1):
        if full.startswith(name) or (name == "SEPT" and number == 9):
            return number
    return None


def _date_readings(token: str) -> set:
    text = str(token).strip(".,;:()")
    match = _DATE_TOKEN.fullmatch(text)
    if match:
        a, b, c = (int(x) for x in match.groups())
        readings = ((c, a, b), (c, b, a), (a, b, c))
    else:
        named = _MONTH_DATE_TOKEN.fullmatch(text)
        month = _month_number(named.group(2)) if named else None
        if month is None:
            return set()
        readings = ((int(named.group(3)), month, int(named.group(1))),)
    out = set()
    for year, month, day in readings:
        if year < 100:
            year += 2000 if year < 50 else 1900
        try:
            out.add(datetime.date(year, month, day))
        except ValueError:
            pass
    return out


def azure_revision_dates(value) -> set:
    """Azure's Revision Date (MM/DD/YYYY as EDDE converts it, Azure's own text, or a
    date value); empty when blank."""
    if isinstance(value, datetime.datetime):
        return set() if pd.isna(value) else {value.date()}
    if isinstance(value, datetime.date):
        return {value}
    if is_blank(value):
        return set()
    text = str(value).strip().split()[0]
    try:
        return {datetime.datetime.strptime(text, "%m/%d/%Y").date()}
    except ValueError:
        return _date_readings(text)


def _reading_order(words, hit):
    """(start, end) of a word along its row, or None when the direction is unclear."""
    x0, y0 = min(w[0] for w in hit), min(w[1] for w in hit)
    x1, y1 = max(w[2] for w in hit), max(w[3] for w in hit)
    if x1 - x0 >= y1 - y0:
        if len(hit) > 1 and hit[-1][0] < hit[0][0]:
            return None
        return lambda w: (w[0], w[2])
    same_line = [w for w in words if w[5:7] == hit[0][5:7]] if len(hit) == 1 else list(hit)
    if len(same_line) < 2:
        return None
    first, last = min(same_line, key=lambda w: w[7]), max(same_line, key=lambda w: w[7])
    if last[1] < first[1]:  # read bottom to top
        return lambda w: (-w[3], -w[1])
    return lambda w: (w[1], w[3])


def _overlapping(words, low, high, horizontal):
    """Words overlapping [low, high] across the row by >= _ROW_OVERLAP of the smaller extent."""
    row = []
    for w in words:
        w_low, w_high = (w[1], w[3]) if horizontal else (w[0], w[2])
        overlap = min(high, w_high) - max(low, w_low)
        if overlap > 0 and overlap >= _ROW_OVERLAP * min(high - low, w_high - w_low):
            row.append(w)
    return row


def _row_mark(words, hit, dates, ocr: bool = False) -> Optional[str]:
    x0, y0 = min(w[0] for w in hit), min(w[1] for w in hit)
    x1, y1 = max(w[2] for w in hit), max(w[3] for w in hit)
    order = _reading_order(words, hit)
    if order is None:
        return None
    horizontal = x1 - x0 >= y1 - y0
    if ocr:
        row = _overlapping(words, y0, y1, True) if horizontal else _overlapping(words, x0, x1, False)
    elif horizontal:
        centre, half = (y0 + y1) / 2, (y1 - y0) * _ROW_BAND
        row = [w for w in words if abs((w[1] + w[3]) / 2 - centre) <= half]
    else:
        centre, half = (x0 + x1) / 2, (x1 - x0) * _ROW_BAND
        row = [w for w in words if abs((w[0] + w[2]) / 2 - centre) <= half]
    on_date = [w for w in row if _date_readings(w[4]) & dates]
    if not on_date:
        return None
    span = [*hit, *on_date]
    start = min(order(w)[0] for w in span)
    length = max(order(w)[1] for w in span) - start
    before = [
        w for w in row
        if w not in span and order(w)[1] <= start and start - order(w)[1] <= length
        and _REV_MARK.fullmatch(str(w[4])) and not _date_readings(w[4])
    ]
    if not before:
        return None
    mark = max(before, key=lambda w: order(w)[1])
    # An OCR line can hold more of the cell than Azure's field ('20" STAIR ...' for
    # "STAIR ..."): a token of the field's own line is never the row's mark.
    if ocr and any(mark[5:7] == w[5:7] for w in hit):
        return None
    return str(mark[4])


def revision_number_from_pdf_row(revision_field, dates, words, ocr: bool = False) -> Optional[str]:
    """The mark of the one revision row printing a Revision Field line and Azure's date.

    ``words`` are PyMuPDF words of the PDF text layer, or with ``ocr`` Azure's OCR
    words (``ocr_page_words``)."""
    if not dates or not words or is_blank(revision_field):
        return None
    upper = [str(w[4]).upper() for w in words]
    marks = set()
    for line in str(revision_field).splitlines():
        tokens = line.upper().split()
        if not tokens or not any(sum(ch.isalpha() for ch in t) >= 3 for t in tokens):
            continue
        for i in range(len(words) - len(tokens) + 1):
            if upper[i:i + len(tokens)] == tokens:
                mark = _row_mark(words, words[i:i + len(tokens)], dates, ocr=ocr)
                if mark:
                    marks.add(mark)
    return marks.pop() if len(marks) == 1 else None


def ocr_page_words(page) -> list:
    """Azure's words of one page (azure_analyze legacy shape) as PyMuPDF-style tuples
    ``(x0, y0, x1, y1, text, line, 0, word)``, in reading order."""
    spans = sorted(
        (s.offset, s.offset + s.length, index)
        for index, line in enumerate(page.lines or []) for s in (line.spans or []) if s is not None
    )
    starts = [s[0] for s in spans]
    out, counts = [], Counter()
    for word in sorted((w for w in page.words or [] if w.span is not None), key=lambda w: w.span.offset):
        points = word.polygon or []
        if not points or not str(word.content or "").strip():
            continue
        at = bisect.bisect_right(starts, word.span.offset) - 1
        if at < 0 or word.span.offset + word.span.length > spans[at][1]:
            continue
        line = spans[at][2]
        xs, ys = [p.x for p in points], [p.y for p in points]
        out.append((min(xs), min(ys), max(xs), max(ys), str(word.content), line, 0, counts[line]))
        counts[line] += 1
    return out


def ocr_revision_row_mark(revision_field, revision_date, pages) -> Optional[str]:
    """The mark of the revision row printing Azure's Revision Field and Revision Date, read
    from Azure's own OCR words: for pages without PDF text (text drawn as lines, scans).
    None unless the result has exactly one page and one row decides."""
    pages = list(pages or [])
    if len(pages) != 1 or is_blank(revision_field):
        return None
    dates = azure_revision_dates(revision_date)
    if not dates:
        return None
    return revision_number_from_pdf_row(revision_field, dates, ocr_page_words(pages[0]), ocr=True)


def _mark_text(value) -> str:
    """A stored mark as text: 2.0 (an incremental save's Excel round trip) -> "2"."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _same_mark(value, mark) -> bool:
    """One revision mark, ignoring case, a float's ".0" and leading zeros ("02" = "2" = 2.0)."""
    def key(v):
        text = str(v).strip().upper()
        if re.fullmatch(r"\d+\.0+", text):
            text = text.split(".")[0]
        if text.isdigit():
            return text.lstrip("0") or "0"
        return text
    return key(value) == key(mark)


def _pdf_page_text_and_words(path, page):
    """(text, words) of the PDF page's own text layer, or (None, None)."""
    from document_number_check import MIN_WORDS, _page_index

    path = str(path or "")
    if not path.lower().endswith(".pdf") or not os.path.exists(path):
        return None, None
    try:
        import fitz

        with fitz.open(path) as doc:
            index = _page_index(page)
            if index >= len(doc):
                return None, None
            pdf_page = doc[index]
            text = pdf_page.get_text()
            if len(text.split()) < MIN_WORDS:
                return None, None
            return text, pdf_page.get_text("words")
    except Exception as exc:  # noqa: BLE001 - a PDF must never stop a run
        _logger.debug("PDF text unreadable for %s (%s)", path, type(exc).__name__)
        return None, None


# --- Revision Number --------------------------------------------------------


def correct_revision_number(value) -> Tuple[object, str]:
    if is_blank(value):
        return value, ""
    text = str(value).strip()
    parts = [p.strip(".") for p in re.split(r"[\s,;]+", text) if p.strip(".")]
    if len(parts) >= 2 and all(p.isdigit() for p in parts):
        return max(parts, key=int), "latest_of_several"
    if len(parts) == 1 and parts[0] != text and parts[0].isalnum():
        return parts[0], "punctuation"
    return value, ""


# --- Authors ------------------------------------------------------------------


def is_initials(value) -> bool:
    if is_blank(value) or not isinstance(value, str):
        return False
    return _INITIALS.match(value.strip()) is not None


# --- Authors from the org's own author list -----------------------------------
#
# Measured on 173 labelled drawings against the live /authors lists, each drawing
# left out of its own org list: correct authors found 12% -> 73%, share of written
# authors that are correct 36% -> 89%, drawings with exactly the right list 14 -> 90
# (UHN 3 -> 54 of 84, MBS 2 -> 16 of 44, CN Tower 9 -> 20 of 45).

_AUTHOR_SUFFIXES = frozenset({
    "INC", "INCORPORATED", "LTD", "LIMITED", "LLC", "LLP", "CORP", "CORPORATION", "CO",
    "COMPANY", "PLC", "PC", "PA", "PLLC", "ULC", "LP",
})
# A printed name made only of these words ("CONSULTING ENGINEERS") is no evidence.
_GENERIC_AUTHOR_WORDS = frozenset({
    "AND", "THE", "OF", "INC", "LTD", "LIMITED", "ARCHITECTS", "ARCHITECT", "ARCHITECTURE",
    "ENGINEERS", "ENGINEER", "ENGINEERING", "CONSULTING", "CONSULTANTS", "CONSULTANT",
    "PROFESSIONAL", "ASSOCIATES", "GROUP", "DESIGN", "PLANNING", "INTERIOR", "STRUCTURAL",
    "MECHANICAL", "ELECTRICAL", "CIVIL", "SERVICES", "PARTNERS", "PARTNERSHIP", "CONSTRUCTION",
    "CONTRACTORS", "COMPANY", "CORPORATION", "INCORPORATED", "LLC", "STUDIO", "OFFICE",
})
# "ONTARIO ELECTRICAL SAFETY CODE" cites a regulation; a name printed only
# right before one of these words is a citation, not an author.
_CITATION_WORDS = frozenset({"CODE", "CODES", "SAFETY", "ACT", "REGULATION", "REGULATIONS"})
# A name found in the OCR text counts only if it is this specific and this established.
AUTHOR_MIN_CHARS = 8
AUTHOR_MIN_WORDS = 2
AUTHOR_MIN_DOCUMENTS = 2
_SNAP_MIN_CHARS = 5
_SNAP_CLOSE_CUTOFF = 0.9
_SNAP_SQUASHED_MIN_CHARS = 6


def _author_text(value) -> str:
    text = str(value or "").upper().replace("&", " AND ").replace("+", " AND ")
    return " ".join(re.sub(r"[^A-Z0-9 ]", " ", text).split())


def author_core(name) -> str:
    """Comparable form: upper case, & and + as AND, no punctuation or legal suffix."""
    words = _author_text(name).split()
    while words and words[-1] in _AUTHOR_SUFFIXES:
        words.pop()
    return " ".join(words)


def build_author_index(entries) -> Dict[str, OrgAuthor]:
    """Merge the API's spellings by author_core; keep the most-used spelling."""
    grouped: Dict[str, Counter] = {}
    totals: Counter = Counter()
    sites: Dict[str, Counter] = {}
    for entry in entries or []:
        name = str((entry or {}).get("name") or "").strip()
        key = author_core(name)
        if not key:
            continue
        count = int((entry or {}).get("document_count") or 0)
        grouped.setdefault(key, Counter())[name] += count
        totals[key] += count
        sites.setdefault(key, Counter()).update((entry or {}).get("sites") or {})
    return {
        key: OrgAuthor(name=spellings.most_common(1)[0][0], count=totals[key], sites=dict(sites[key]))
        for key, spellings in grouped.items()
    }


def _is_generic_author(key: str) -> bool:
    """True when every word of an author core is a generic word ("ARCHITECTS", "AND ASSOCIATES")."""
    return all(word in _GENERIC_AUTHOR_WORDS for word in key.split())


def _without_connector(key: str) -> str:
    """An author core without its AND words: "&", "+", "AND" and nothing are the same connector."""
    return " ".join(word for word in key.split() if word != "AND")


def _snap_author(value, index: Dict[str, OrgAuthor]) -> Optional[str]:
    """The org author an Azure value names: same core, unique containment, or close spelling.

    An org author made only of generic words ("ARCHITECTS", an earlier booklet's noise) is never a
    containment hit: it turned "HANSON + JUNG ARCHITECTS INC" into "ARCHITECTS" (NOORIENT-1121).
    """
    key = author_core(value)
    if not key:
        return None
    if key in index:
        return key
    bare = _without_connector(key)
    same = [k for k in index if bare and _without_connector(k) == bare]
    if len(same) == 1:
        return same[0]
    if len(key) >= _SNAP_MIN_CHARS:
        padded = f" {key} "
        hits = [
            k for k in index
            if not _is_generic_author(k)
            and (padded in f" {k} " or (len(k) >= _SNAP_MIN_CHARS and f" {k} " in padded))
        ]
        if len(hits) == 1:
            return hits[0]
    close = difflib.get_close_matches(key, list(index), n=2, cutoff=_SNAP_CLOSE_CUTOFF)
    if close:
        return close[0] if len(close) == 1 else None
    # One misread character, ignoring spaces: 'superk"l' -> Superkul (CN Tower: 20 of 20
    # right on the labelled + held-out drawings; no other name changed).
    squashed = key.replace(" ", "")
    if len(squashed) < _SNAP_SQUASHED_MIN_CHARS or _is_generic_author(key):
        return None
    hits = [k for k in index if _one_edit_apart(squashed, k.replace(" ", ""))]
    return hits[0] if len(hits) == 1 else None


def _one_edit_apart(a: str, b: str) -> bool:
    """True when ``a`` and ``b`` are equal or differ by one inserted, deleted or changed character."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i + (len(a) == len(b)):] == b[i + 1:] if i < len(b) else True


def _printed_as_name(key: str, text: str) -> bool:
    """``key`` appears in ``text`` at least once not followed by a citation word."""
    for match in re.finditer(r"(?<= )" + re.escape(key) + r"(?= )", text):
        following = text[match.end():].split()[:1]
        if not following or following[0] not in _CITATION_WORDS:
            return True
    return False


# The org's own name is printed on its drawings as the client ("LONDON HEALTH
# SCIENCES CENTRE", "UNIVERSITY HEALTH NETWORK"), so finding it in the text is no
# evidence that it drew the sheet: added that way 4 times on the labelled and
# held-out drawings, right 0 times. baseline-cad-api has no display names, so it
# is recognised from the org code: the name's initials (uhn, lhsc) or its leading
# words (cn_tower, lakeridge_health). Only the OCR addition is stopped; a name
# Azure read into an author field stays.
OWN_ORG_MIN_CODE = 3


def is_own_org_name(name, org_db) -> bool:
    """True when ``name`` is the org named by the code ``org_db``."""
    words = [w for w in re.split(r"[^A-Z0-9]+", str(org_db or "").upper()) if w]
    code = "".join(words)
    name_words = author_core(name).split()
    if len(code) < OWN_ORG_MIN_CODE or not name_words:
        return False
    if len(words) == 1 and "".join(w[0] for w in name_words if w not in ("AND", "OF", "THE")) == code:
        return True
    joined = ""
    for word in name_words:
        joined += word
        if len(joined) >= len(code):
            break
    return joined == code


def match_authors(azure_values, ocr_text, site, index: Dict[str, OrgAuthor], site_names, org_db: str = "") -> List[str]:
    """
    The drawing's authors in the org's spelling, or [] to keep Azure's values.

    Azure's values are snapped to org authors first (unmatched ones are dropped
    once anything matched). Then org authors printed on the drawing are added:
    whole-phrase match in the OCR text, at least 8 characters and 2 words, used on
    2+ documents, not one of the org's site names, not the org itself
    (``is_own_org_name``), not only generic words, not part of a longer printed
    name, and from the drawing's site when its site has known authors.
    """
    if not index:
        return []
    snapped: List[str] = []
    for value in azure_values or []:
        key = _snap_author(value, index)
        if key and key not in snapped:
            snapped.append(key)
    pool = index
    site = str(site or "").strip()
    if site and any(site in author.sites for author in index.values()):
        pool = {k: a for k, a in index.items() if a.sites.get(site, 0) > 0}
    site_cores = {author_core(s) for s in site_names or []}
    text = f" {_author_text(ocr_text)} "
    found = [
        key
        for key, author in pool.items()
        if len(key) >= AUTHOR_MIN_CHARS
        and len(key.split()) >= AUTHOR_MIN_WORDS
        and author.count >= AUTHOR_MIN_DOCUMENTS
        and key not in site_cores
        and not is_own_org_name(key, org_db)
        and any(word not in _GENERIC_AUTHOR_WORDS for word in key.split())
        and f" {key} " in text
        and _printed_as_name(key, text)
    ]
    found = [k for k in found if not any(k != other and f" {k} " in f" {other} " for other in found)]
    ordered = list(dict.fromkeys(snapped + sorted(found, key=lambda k: (-index[k].count, k))))
    return [index[key].name for key in ordered]


def write_authors(row, names: List[str]) -> Dict[str, object]:
    """{architect column: value}; the last column takes any overflow, ';'-joined."""
    columns = [c for c in ARCHITECT_COLUMNS if c in row]
    values: Dict[str, object] = {}
    for i, column in enumerate(columns):
        if i == len(columns) - 1:
            rest = names[i:]
            values[column] = ";".join(rest) if rest else None
        else:
            values[column] = names[i] if i < len(names) else None
    return values


# --- Two-digit dates ----------------------------------------------------------


def _year(two_digits: int, today: datetime.date) -> int:
    return 2000 + two_digits if two_digits <= today.year % 100 else 1900 + two_digits


def _date(year: int, month: int, day: int) -> Optional[datetime.date]:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def _plausible_readings(a: str, b: str, c: str, today: datetime.date) -> Dict[str, datetime.date]:
    A, B, C = int(a), int(b), int(c)
    readings = {
        "YMD": _date(_year(A, today), B, C),
        "DMY": _date(_year(C, today), B, A),
        "MDY": _date(_year(C, today), A, B),
    }
    return {k: d for k, d in readings.items() if d and _OLDEST_PLAUSIBLE <= d <= today}


def correct_two_digit_date(raw, converted, *, modern: bool, today: Optional[datetime.date] = None) -> Optional[str]:
    """The year-first date as MM/DD/YYYY, or None to keep EDDE's conversion."""
    if is_blank(raw) or not isinstance(raw, str):
        return None
    text = raw.strip()
    if "\n" in text:
        return None
    matches = list(_TWO_DIGIT_TRIPLE.finditer(text))
    if len(matches) != 1 or re.search(r"\d", _TWO_DIGIT_TRIPLE.sub("", text)):
        return None
    readings = _plausible_readings(*matches[0].groups(), today or datetime.date.today())
    if list(readings) != ["YMD"] or not modern:
        return None
    value = readings["YMD"].strftime("%m/%d/%Y")
    return None if str(converted or "").strip() == value else value


def looks_modern(ocr_text, *, has_pdf_text: bool, today: Optional[datetime.date] = None) -> bool:
    """Born-digital PDF, or a year from 1990 to this year printed on the drawing."""
    if has_pdf_text:
        return True
    this_year = (today or datetime.date.today()).year
    return any(
        _MODERN_FROM_YEAR <= int(y) <= this_year for y in _FOUR_DIGIT_YEAR.findall(str(ocr_text or ""))
    )


# --- Day-first dates from a format label printed near the date ---------------
#
# EDDE reads "06-07-2021" month-first (datefinder). UHN-000019's sheet-issuance column
# prints "DY MM YR" ~1,050 px above its revision dates (6 July, not 7 June); its title
# block's "Date: 08-04-2021" is ~3,150 px away and keeps EDDE's reading (user decision,
# 2026-11-21: a label counts only for the date it is printed near, never the whole sheet).

_DAY_TOKENS = ("DD", "DY", "DAY", "JJ", "DIA", "DÍA", "D")
_MONTH_TOKENS = ("MM", "MO", "MON", "MTH", "MONTH", "MES", "M")
_YEAR_TOKENS = ("YYYY", "YY", "YR", "YEAR", "AAAA", "AA", "AÑO", "ANO", "Y")
_LABEL = re.compile(
    r"(?<![A-Z0-9ÑÍ])([A-ZÑÍ]{1,5})(\s*[-/.]\s*|\s+)([A-ZÑÍ]{1,5})(\s*[-/.]\s*|\s+)([A-ZÑÍ]{1,5})(?![A-Z0-9ÑÍ])"
)
_LABEL_ORDERS = {("D", "M", "Y"): "DMY", ("M", "D", "Y"): "MDY", ("Y", "M", "D"): "YMD"}
# How near a label must be: this share of the page's diagonal (UHN-000019: the revision
# date's label at 9 %, the title block's date 27 % away).
NEAR_LABEL_FRACTION = 0.12
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[-/. ](\d{1,2})[-/. ](\d{4}|\d{2})(?!\d)")


def _label_part(token: str) -> Optional[str]:
    for part, tokens in (("D", _DAY_TOKENS), ("M", _MONTH_TOKENS), ("Y", _YEAR_TOKENS)):
        if token in tokens:
            return part
    return None


def date_order_label(text) -> Optional[str]:
    """The day/month/year order a date-format label prints ("DY MM YR" -> "DMY",
    "MM/DD/YYYY" -> "MDY"), or None. One-letter labels need / - or . between them."""
    upper = str(text or "").upper()
    for match in _LABEL.finditer(upper):
        tokens, separators = match.group(1, 3, 5), match.group(2, 4)
        order = _LABEL_ORDERS.get(tuple(_label_part(t) for t in tokens))
        if order and not (all(len(t) == 1 for t in tokens) and any(not s.strip() for s in separators)):
            return order
    return None


def _center(points):
    xs, ys = [p.x for p in points], [p.y for p in points]
    return sum(xs) / len(xs), sum(ys) / len(ys)


def _line_points(line):
    points = list(getattr(line, "polygon", None) or [])
    if not points:
        for word in line.get_words():
            points.extend(word.polygon or [])
    return points


def nearby_date_order(regions, pages) -> Optional[str]:
    """The order of the format label nearest to a field's bounding region on its page,
    within NEAR_LABEL_FRACTION of the page's diagonal; None when there is none."""
    for region in regions or []:
        page = next((p for p in pages or [] if getattr(p, "page_number", None) == region.page_number), None)
        if page is None or not region.polygon or not page.width or not page.height:
            continue
        reach = NEAR_LABEL_FRACTION * math.hypot(page.width, page.height)
        cx, cy = _center(region.polygon)
        best = None
        for line in page.lines or []:
            order = date_order_label(line.content)
            points = _line_points(line) if order else []
            if not points:
                continue
            lx, ly = _center(points)
            distance = math.hypot(lx - cx, ly - cy)
            if distance <= reach and (best is None or distance < best[0]):
                best = (distance, order)
        if best:
            return best[1]
    return None


def date_in_label_order(raw, converted, order, *, today: Optional[datetime.date] = None) -> Optional[str]:
    """Azure's one numeric date read in the label's order ("DMY", "MDY", "YMD"), as
    MM/DD/YYYY, or None to keep EDDE's conversion (no such date, an impossible or future
    reading, or EDDE already read it that way)."""
    if order not in _LABEL_ORDERS.values() or is_blank(raw) or not isinstance(raw, str):
        return None
    text = raw.strip()
    matches = list(_NUMERIC_DATE.finditer(text))
    if len(matches) != 1 or re.search(r"\d", _NUMERIC_DATE.sub("", text)):
        return None
    first, second, third = matches[0].groups()
    today = today or datetime.date.today()

    def year(digits: str) -> int:
        return int(digits) if len(digits) == 4 else _year(int(digits), today)

    if order == "YMD":
        if len(third) != 2:  # "2021-06-07" never matches; "21/06/2007" is no year-first date
            return None
        value = _date(year(first), int(second), int(third))
    elif order == "DMY":
        value = _date(year(third), int(second), int(first))
    else:
        value = _date(year(third), int(first), int(second))
    if value is None or not _OLDEST_PLAUSIBLE <= value <= today:
        return None
    new = value.strftime("%m/%d/%Y")
    return None if str(converted or "").strip() == new else new


# --- the pipeline frame -------------------------------------------------------


def stash_raw_dates(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy Azure's date text aside before EDDE converts the date columns."""
    if frame is None or frame.empty:
        return frame
    out = frame.copy()
    for column, stash in RAW_DATE_COLUMNS.items():
        if column in out.columns:
            out[stash] = out[column]
    return out


def _has_pdf_text(path, page) -> bool:
    from document_number_check import pdf_page_text

    path = str(path or "")
    return path.lower().endswith(".pdf") and os.path.exists(path) and pdf_page_text(path, page) is not None


def _show(value) -> str:
    return "blank" if is_blank(value) else repr(str(value))


def apply_field_corrections(frame: pd.DataFrame, ctx: Optional[FieldCorrectionContext]) -> pd.DataFrame:
    """Apply the switched-on rules row by row; adds ``field_corrections``."""
    if frame is None or frame.empty:
        return frame
    ctx = ctx or FieldCorrectionContext()
    on = ctx.settings
    out = frame.copy()
    if on["revision_status_from_org_list"] and ctx.revision_statuses and REVISION_STATUS_COLUMN not in out.columns:
        out[REVISION_STATUS_COLUMN] = None
    columns = set(out.columns)
    totals: Counter = Counter()
    audits: List[str] = []
    for idx in out.index:
        notes: List[str] = []

        def record(column, new, rule):
            old = out.at[idx, column]
            if out[column].dtype != object:  # a column of numbers read back from Excel
                out[column] = out[column].astype(object)
            out.at[idx, column] = new
            notes.append(f"{column}: {_show(old)} -> {_show(new)}" + (f" ({rule})" if rule else ""))
            totals[f"{column}:{rule or 'changed'}"] += 1

        ocr = out.at[idx, "document_search"] if "document_search" in columns else ""
        pdf_cache: Dict[str, tuple] = {}

        def pdf_page():
            if "page" not in pdf_cache:
                pdf_cache["page"] = _pdf_page_text_and_words(
                    out.at[idx, "image_path"] if "image_path" in columns else "",
                    out.at[idx, "page"] if "page" in columns else 0,
                )
            return pdf_cache["page"]

        if (on["revision_field_from_pdf_text"] and REVISION_FIELD_COLUMN in columns
                and not is_blank(out.at[idx, REVISION_FIELD_COLUMN])):
            try:
                new, rule = printed_revision_field(out.at[idx, REVISION_FIELD_COLUMN], pdf_page()[0])
                if rule:
                    record(REVISION_FIELD_COLUMN, new, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Revision Field check failed for a row (%s)", type(exc).__name__)
        if (on["site_from_org_sites"] or on["site_from_project_name"]) and "site" in columns:
            try:
                new, rule = correct_site(
                    out.at[idx, "site"],
                    ocr,
                    ctx.site_names,
                    projects=ctx.projects if on["site_from_project_name"] else None,
                    name_rules=on["site_from_org_sites"],
                )
                if rule:
                    record("site", new, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Site correction failed for a row (%s)", type(exc).__name__)
        if (on["project_name_from_printed_title"] and "project_name" in columns
                and is_blank(out.at[idx, "project_name"])):
            try:
                printed = printed_project_name(ocr, out.at[idx, "project_id"] if "project_id" in columns else "")
                if printed:
                    record("project_name", printed, "printed_project_title")
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Printed project title failed for a row (%s)", type(exc).__name__)
        if on["project_name_from_site"] and {"site", "project_name"} <= columns:
            try:
                new, rule = project_name_from_site(out.at[idx, "site"], out.at[idx, "project_name"], ctx.site_names)
                if rule:
                    record("project_name", new, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Project Name from Site failed for a row (%s)", type(exc).__name__)
        if on["revision_status_from_org_list"] and ctx.revision_statuses:
            try:
                new, rule = correct_revision_status(
                    out.at[idx, REVISION_STATUS_COLUMN],
                    out.at[idx, REVISION_FIELD_COLUMN] if REVISION_FIELD_COLUMN in columns else "",
                    ocr,
                    ctx.revision_statuses,
                )
                if rule:
                    record(REVISION_STATUS_COLUMN, new, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Revision Status correction failed for a row (%s)", type(exc).__name__)
        if on["revision_number_cleanup"] and "revision_number" in columns:
            try:
                new, rule = correct_revision_number(out.at[idx, "revision_number"])
                if rule:
                    record("revision_number", new, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Revision Number correction failed for a row (%s)", type(exc).__name__)
        if on["drop_author_initials"]:
            for column in ARCHITECT_COLUMNS:
                try:
                    if column in columns and is_initials(out.at[idx, column]):
                        record(column, None, "initials")
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("Author correction failed for a row (%s)", type(exc).__name__)
        if on["authors_from_org_list"] and ctx.authors:
            try:
                present = [c for c in ARCHITECT_COLUMNS if c in columns]
                current = [str(out.at[idx, c]).strip() for c in present if not is_blank(out.at[idx, c])]
                names = match_authors(
                    current,
                    ocr,
                    out.at[idx, "site"] if "site" in columns else "",
                    ctx.authors,
                    ctx.site_names,
                    org_db=ctx.org_db,
                )
                if present and names and names != current:
                    for column, value in write_authors(out.loc[idx, present], names).items():
                        out.at[idx, column] = value
                    notes.append(f"authors: {_show('; '.join(current))} -> {_show('; '.join(names))} (org_list)")
                    totals["authors:org_list"] += 1
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Author list correction failed for a row (%s)", type(exc).__name__)
        if on["two_digit_year_first_dates"]:
            modern = None
            for column, stash in RAW_DATE_COLUMNS.items():
                if column not in columns or stash not in columns:
                    continue
                try:
                    raw, converted = out.at[idx, stash], out.at[idx, column]
                    if correct_two_digit_date(raw, converted, modern=True) is None:
                        continue
                    if modern is None:
                        modern = looks_modern(
                            ocr,
                            has_pdf_text=_has_pdf_text(
                                out.at[idx, "image_path"] if "image_path" in columns else "",
                                out.at[idx, "page"] if "page" in columns else 0,
                            ),
                        )
                    new = correct_two_digit_date(raw, converted, modern=modern)
                    if new:
                        old = out.at[idx, column]
                        out.at[idx, column] = new
                        notes.append(f"{column}: {_show(raw)} -> {_show(new)} (year_first; was {_show(old)})")
                        totals[f"{column}:year_first"] += 1
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("Date correction failed for a row (%s)", type(exc).__name__)
        if on["date_order_from_nearby_label"]:
            for column, stash in RAW_DATE_COLUMNS.items():
                order_column = DATE_ORDER_COLUMNS[column]
                if not {column, stash, order_column} <= columns:
                    continue
                try:
                    raw, old, order = out.at[idx, stash], out.at[idx, column], str(out.at[idx, order_column])
                    new = date_in_label_order(raw, old, order)
                    if new:
                        out.at[idx, column] = new
                        notes.append(f"{column}: {_show(raw)} -> {_show(new)} (date_label {order}; was {_show(old)})")
                        totals[f"{column}:date_label"] += 1
                except Exception as exc:  # noqa: BLE001
                    _logger.warning("Date label correction failed for a row (%s)", type(exc).__name__)
        if (on["revision_number_from_pdf_row"] and {"revision_number", "revision_date", REVISION_FIELD_COLUMN} <= columns
                and not is_blank(out.at[idx, REVISION_FIELD_COLUMN])
                and (is_blank(out.at[idx, "revision_number"]) or on["revision_number_replace_from_row"])):
            try:
                current = out.at[idx, "revision_number"]
                mark, rule = None, ""
                words = pdf_page()[1]
                if words is not None:  # the PDF's own text decides
                    dates = azure_revision_dates(out.at[idx, "revision_date"])
                    mark, rule = revision_number_from_pdf_row(out.at[idx, REVISION_FIELD_COLUMN], dates, words), "pdf_revision_row"
                elif (on["revision_number_from_ocr_row"] and OCR_ROW_MARK_COLUMN in columns
                        and not is_blank(out.at[idx, OCR_ROW_MARK_COLUMN])):
                    mark, rule = _mark_text(out.at[idx, OCR_ROW_MARK_COLUMN]), "ocr_revision_row"
                if mark and (is_blank(current) or not _same_mark(current, mark)):
                    record("revision_number", mark, rule)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Revision Number from the revision row failed for a row (%s)", type(exc).__name__)
        # After classification: the logo text helped the discipline (it names the consultant).
        if (on["document_number_drop_unprinted"] and {DOCUMENT_ID_COLUMN, DOCUMENT_CHECK_COLUMN} <= columns
                and out.at[idx, DOCUMENT_CHECK_COLUMN] == DOCUMENT_NOT_FOUND):
            try:
                if printed_nowhere(out.at[idx, DOCUMENT_ID_COLUMN], ocr):
                    record(DOCUMENT_ID_COLUMN, None, "printed_nowhere")
            except Exception as exc:  # noqa: BLE001
                _logger.warning("Document # check failed for a row (%s)", type(exc).__name__)
        # Still blank: the number / title printed in the PDF's own title block.
        fill_number = (on["document_number_from_pdf_title_block"] and DOCUMENT_ID_COLUMN in columns
                       and is_blank(out.at[idx, DOCUMENT_ID_COLUMN]))
        fill_title = (on["description_from_pdf_title_line"] and DESCRIPTION_COLUMN in columns
                      and is_blank(out.at[idx, DESCRIPTION_COLUMN]))
        if fill_number or fill_title:
            try:
                found = title_block_values(out.at[idx, "image_path"] if "image_path" in columns else "",
                                           out.at[idx, "page"] if "page" in columns else 0)
                if found and fill_number and found.number:
                    record(DOCUMENT_ID_COLUMN, found.number, found.number_rule)
                if found and fill_title and found.title:
                    record(DESCRIPTION_COLUMN, found.title, TITLE_LINE_RULE)
            except Exception as exc:  # noqa: BLE001
                _logger.warning("PDF title block failed for a row (%s)", type(exc).__name__)
        audits.append("; ".join(notes))
    out[AUDIT_COLUMN] = audits
    working = (*RAW_DATE_COLUMNS.values(), *DATE_ORDER_COLUMNS.values(), OCR_ROW_MARK_COLUMN)
    out = out.drop(columns=[c for c in working if c in out.columns])
    if totals:
        _logger.info("Field corrections applied | rows=%d | %s", len(out), dict(sorted(totals.items())))
    return out
