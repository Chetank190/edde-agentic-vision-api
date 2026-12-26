"""Discipline / sub-discipline and Building / Zone classification, from EDDE's own engines.

The cleaned Echo file has a ``Disciplines`` and a ``Buildings`` column. EDDE fills them with
``discipline_engine`` (trained model first, rules engine below it, org taxonomy) and the
evidence-first Building/Zone matcher. edde-vision runs its own copy of that engine, ``vision_engine``
(ported 2026-11-29 from edde-api 808f3d7; its changes are listed in ``vision_engine/PORTED.md``), with
the same settings
(``config.ini`` ``[TRANSFORMER_EXTRACTION_SETTINGS]``, ``[SUBDISCIPLINE_FALLBACKS]``,
``[DRAWING_PREFIX_MAPPINGS]``, the Building settings) so a sheet read by vision is classified exactly
as EDDE would classify the same row; only the inputs differ:

- ``description`` / ``drawing_number`` / ``site`` / ``project``: the cleaned vision values (what
  EDDE gets from Azure's fields after its own corrections);
- ``ocr_text``: the PDF's own text layer plus vision title / site / summary / key details
  (always merged when present — building names often appear only in vision). Scans with blank
  Buildings may get one selective Document Intelligence pass, the Buildings pass (learning/22):
  ``classification_text_source``; ``classification_docintel`` = ``sent`` when this run paid for that
  page, at most once per file; ``classification_docintel_model`` = ``read`` / ``custom``, the model it
  paid (``config.DOCINTEL_MODEL``: Azure's Read model since 2026-11-28).

It does not import ``utils`` (that pulls torch in, 15 s): ``utils.process_drawing_text`` is a thin
adapter over the same ``classify_row`` / ``classify_with_model_org_safe`` calls made here, with its
summary left out. Nothing here raises into a run: a failure gives blank Disciplines / Buildings and
the reason in the audit columns.
"""

import configparser
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import config
from edde_root import legacy_alias
from extract.schema import NONE_ASSIGNED

CONFIG_INI = os.path.join(config.VISION_ROOT, "config.ini")
SECTION = "TRANSFORMER_EXTRACTION_SETTINGS"
KEYWORDS_CSV = os.path.join(config.VISION_ROOT, "lib", "keywords.csv")  # vision_engine's copy
SUB_SEPARATOR = ";"

# engine keys read from [TRANSFORMER_EXTRACTION_SETTINGS]: (default, type, low, high)
_NUMBERS: Dict[str, Tuple[float, type, Optional[float], Optional[float]]] = {
    "use_locked_discipline_rules": (1, int, 0, 1),
    "discipline_priority_include_site": (1, int, 0, 1),
    "discipline_threshold_pct": (35.0, float, None, None),
    "discipline_margin_threshold_pct": (10.0, float, None, None),
    "sub_discipline_threshold_pct": (20.0, float, None, None),
    "discipline_site_description_late_weight": (0.0, float, 0.0, 1.0),
    "discipline_late_merge_ocr_min_top_pct": (0.0, float, 0.0, 100.0),
    "discipline_strip_title_block_noise_from_ocr": (1, int, 0, 1),
    "discipline_strip_row_metadata_from_ocr": (1, int, 0, 1),
    "discipline_row_metadata_min_chars": (12, int, 1, 500),
    "discipline_locked_rule_require_prefix_match": (1, int, 0, 1),
    "discipline_locked_rule_ocr_veto": (1, int, 0, 1),
    "discipline_enable_best_effort": (0, int, 0, 1),
    "discipline_tbd_max_top_pct": (20.0, float, 0.0, 100.0),
    "discipline_best_effort_min_top_pct": (25.0, float, 0.0, 100.0),
    "discipline_best_effort_min_margin_pct": (5.0, float, 0.0, 100.0),
    "org_taxonomy_boost_factor": (1.15, float, None, None),
}
# blank in config.ini = the engine's own default (the main threshold / margin, or none)
_OPTIONAL = ("discipline_priority_min_top_confidence_pct", "discipline_priority_min_margin_pct",
             "discipline_ocr_veto_min_top_pct", "discipline_ocr_veto_min_margin_pct",
             "discipline_priority_classify_top_confidence_pct", "discipline_priority_classify_margin_pct")

DISCIPLINE_AUDIT = [
    "discipline_source", "discipline_fallback_reason", "discipline_rule_needs_review", "discipline_rule_reason",
    "discipline_needs_review", "discipline_review_reason", "discipline_mixed_evidence", "discipline_mixed_reason",
    "discipline_secondary_candidates", "discipline_conf_top_pct", "discipline_conf_margin_pct",
    "discipline_filtered_invalid_subdisciplines", "discipline_model_version", "discipline_sub_source",
    "discipline_sub_suggestions",
]
BUILDING_AUDIT = [
    "building_source", "building_evidence", "building_evidence_kind", "building_alternatives",
    "building_suggestion", "building_fallback_reason", "building_needs_review", "building_zone_source",
    "building_zone_corroboration", "building_zone_needs_review", "building_zone_suggestions",
    "building_conf_top_pct", "building_conf_margin_pct",
]
# raw-file columns this module owns, in order
CLASSIFICATION_COLUMNS = (["Discipline", "Sub Discipline", "Buildings", "classification_text_source",
                           "classification_docintel", "classification_docintel_model"]
                          + DISCIPLINE_AUDIT + BUILDING_AUDIT)


def _number(section, key: str, default, cast, low, high):
    try:
        value = cast(float(str(section.get(key, default)).strip()))
    except (ValueError, TypeError, AttributeError):
        value = cast(default)
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


def read_settings(config_path: str = CONFIG_INI) -> dict:
    """The engine keys of ``[TRANSFORMER_EXTRACTION_SETTINGS]`` as EDDE's main script reads them
    (same names, defaults, clamps), plus the drawing-prefix mappings."""
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(config_path, encoding="utf-8")
    except (configparser.Error, OSError):
        pass
    section = parser[SECTION] if parser.has_section(SECTION) else {}
    cfg: dict = {k: _number(section, k, d, c, lo, hi) for k, (d, c, lo, hi) in _NUMBERS.items()}
    for key in _OPTIONAL:
        raw = str(section.get(key, "") or "").strip()
        try:
            cfg[key] = float(raw) if raw else None
        except ValueError:
            cfg[key] = None
    if cfg["discipline_priority_min_top_confidence_pct"] is None:
        cfg["discipline_priority_min_top_confidence_pct"] = cfg["discipline_threshold_pct"]
    if cfg["discipline_priority_min_margin_pct"] is None:
        cfg["discipline_priority_min_margin_pct"] = cfg["discipline_margin_threshold_pct"]
    policy = str(section.get("discipline_prefix_e_ambiguous_policy", "allow_locked") or "").strip().lower()
    cfg["discipline_prefix_e_ambiguous_policy"] = policy if policy in {"allow_locked", "reject_locked"} \
        else "allow_locked"
    try:
        signal = int(str(section.get("discipline_prefix_signal_enabled", 1) or 1).strip()) == 1
    except ValueError:
        signal = True
    to_primary: dict = {}
    hints: dict = {}
    if parser.has_section("DRAWING_PREFIX_MAPPINGS"):
        defaults = set(parser.defaults().keys())
        for key, value in parser["DRAWING_PREFIX_MAPPINGS"].items():
            prefix = key.upper().strip()
            if key in defaults or not prefix or prefix == "E":  # E is the ambiguous prefix
                continue
            discipline, _, hint = value.partition("|")
            if discipline.strip():
                to_primary[prefix] = discipline.strip()
                hints[prefix] = hint.strip() or discipline.strip().lower()
    # EDDE's main script runs the S-sheet keyword step after the engine unless this is "0" (vision since 2026-11-29)
    s_sheet = str(section.get("discipline_s_sheet_keywords", "1") or "1").strip() != "0"
    return {"cfg": cfg, "prefix_signal_enabled": signal, "prefix_to_primary": to_primary or None,
            "prefix_hints": hints or None, "s_sheet_keywords": s_sheet}


@dataclass
class Engine:
    """What one run loads once: the keyword classifier, the trained model and the settings."""
    classifier: object = None
    cfg: dict = field(default_factory=dict)
    model: object = None
    prefix_signal_enabled: bool = True
    prefix_to_primary: Optional[dict] = None
    prefix_hints: Optional[dict] = None
    config_path: str = CONFIG_INI
    error: str = ""
    memo: Dict[str, dict] = field(default_factory=dict)
    sheet_keywords: List[dict] = field(default_factory=list)  # keywords.csv rows for the S-sheet step; [] = off

    @property
    def ready(self) -> bool:
        return self.classifier is not None

    @property
    def summary(self) -> dict:
        model = self.model
        return {"engine": "ready" if self.ready else f"off: {self.error}",
                "model_loaded": bool(getattr(model, "bundle", None) is not None),
                "model_version": getattr(model, "model_version", ""),
                "model_threshold": getattr(model, "threshold", None)}


def load_engine(config_path: str = CONFIG_INI) -> Engine:
    """Build the classifier and load the model once. Never raises: ``Engine.error`` says why it is off."""
    try:
        from vision_engine.classify import DrawingClassifier
        from vision_engine import build_default_config
        from vision_engine.discipline_prefix_gate import load_sheet_keywords
        from vision_engine.edde_config import load_classifier_overrides
        from vision_engine.edde_model import load_model_context

        settings = read_settings(config_path)
        cfg = build_default_config()
        cfg.update(settings["cfg"])
        cfg.update(load_classifier_overrides(config_path))
        return Engine(classifier=DrawingClassifier(KEYWORDS_CSV), cfg=cfg, model=load_model_context(config_path),
                      prefix_signal_enabled=settings["prefix_signal_enabled"],
                      prefix_to_primary=settings["prefix_to_primary"], prefix_hints=settings["prefix_hints"],
                      config_path=config_path,
                      sheet_keywords=load_sheet_keywords(KEYWORDS_CSV) if settings["s_sheet_keywords"] else [])
    except Exception as exc:  # noqa: BLE001 - classification is an add-on, never a reason to stop a run
        return Engine(config_path=config_path, error=f"{type(exc).__name__}: {exc}")


@dataclass
class OrgClassify:
    org: str = ""
    taxonomy: object = None  # OrgTaxonomyContext, None when the org's taxonomy could not be fetched
    building: object = None  # BuildingContext
    summary: Dict[str, object] = field(default_factory=dict)


def load_org_classify(org: str, engine: Engine, waits: Tuple[int, ...] = (3, 8, 15)) -> OrgClassify:
    """The org's taxonomy and Building context from baseline-cad-api. The cloud API answers 504 now
    and then on a cold index, so a failed fetch is asked again after each wait before the org is left
    without it (no taxonomy = no org boost; no locations = Buildings stay blank, both flagged)."""
    org = (org or "").strip()
    out = OrgClassify(org=org)
    if not engine.ready:
        out.summary = {"org": org, "classification": "off"}
        return out
    from vision_engine.edde_building import prepare_building_context

    notes: List[str] = []
    if org:
        from vision_engine.org_taxonomy_fetch import get_org_taxonomy

        for wait in (0,) + tuple(waits):
            time.sleep(wait)
            try:
                out.taxonomy = get_org_taxonomy(org)
                break
            except Exception as exc:  # noqa: BLE001
                notes.append(f"taxonomy: {type(exc).__name__}")
    out.building = prepare_building_context(org, engine.config_path)
    if org and out.building.enabled and not out.building.stats.get("api_sites"):
        for wait in waits:
            time.sleep(wait)
            out.building = prepare_building_context(org, engine.config_path)
            if out.building.stats.get("api_sites"):
                break
    stats = getattr(out.building, "stats", {}) or {}
    out.summary = {
        "org": org,
        "taxonomy_disciplines": len(getattr(out.taxonomy, "valid_disciplines", ()) or ()),
        "building": "on" if out.building.enabled else f"off ({out.building.reason})",
        "building_sites": stats.get("api_sites", 0), "building_buildings": stats.get("api_buildings", 0),
        "building_client_doc": stats.get("client_doc", False), "building_head": stats.get("head", False),
        "classification_notes": "; ".join(dict.fromkeys(notes)) or None}
    return out


def vision_text(values: dict) -> str:
    """Text the building / discipline engines can use from vision fields.

    Always includes title, printed discipline, summary, site, project, sheet number,
    address, revision name and key details — building names often appear only there.
    """
    parts = [
        values.get("title"), values.get("discipline_printed"), values.get("summary"),
        values.get("site"), values.get("project_name"), values.get("project_number"),
        values.get("document_number"), values.get("building_address"), values.get("revision_name"),
    ]
    details = values.get("key_details")
    if isinstance(details, list):
        parts.extend(str(d) for d in details)
    elif details:
        parts.append(str(details))
    return "\n".join(str(p).strip() for p in parts if p and str(p).strip())


def classification_text(pdf_text: str, has_text: bool, text_incomplete: bool, values: dict) -> Tuple[str, str]:
    """(text for the engines, where it came from).

    Vision stand-in is **always** merged when present: searchable layers often omit building /
    wing names that vision read from the title block or drawing area.
    """
    layer = (pdf_text or "").strip() if has_text else ""
    stand_in = vision_text(values)
    if layer and stand_in:
        return f"{layer}\n{stand_in}".strip(), "pdf_text+vision"
    if layer:
        return layer, "pdf_text"
    return stand_in, "vision" if stand_in else "none"


# -- the selective Document Intelligence pass (the Buildings pass, learning/22) ------------------------------------
# One page on the Read model costs about 0.6 of a luna read, on the custom model about 11 (config.DOCINTEL_CAD_PER_PAGE,
# config.DOCINTEL_MODEL). Until 2026-11-27 a run sent the
# same file again on every workbook rebuild (assemble() re-classifies every row: up to N times in an N-sheet
# run with --save-every 1) and --reclean sent it again. Now a file goes at most once per process, and its text
# is kept in the run's docintel_cache/ so a re-clean reads it back without Azure.
_DOCINTEL = {"cache_dir": None, "live": True}
_DOCINTEL_TEXT: Dict[str, Tuple[str, str]] = {}


def configure_docintel(cache_dir: Optional[str] = None, live: bool = True) -> None:
    """Where the pass keeps each file's text, and whether a file not in it may be sent to Azure
    (``live=False``: ``--reclean`` and ``--no-docintel``). Clears what this process remembers."""
    _DOCINTEL["cache_dir"], _DOCINTEL["live"] = cache_dir, live
    _DOCINTEL_TEXT.clear()


def _docintel_cache_file(path: str) -> Optional[str]:
    d = _DOCINTEL["cache_dir"]
    if not d:
        return None
    key = hashlib.sha1(os.path.normcase(os.path.abspath(path)).encode("utf-8")).hexdigest()[:16]
    return os.path.join(d, f"{key}.txt")


def _docintel_content_file(path: str) -> Optional[str]:
    """Where this file's text is kept by its content (the first 16 hex of its bytes' SHA-1): the same file in
    another folder (a copied or moved job, another machine) finds it. Keyed on the absolute path alone, a copied
    job lost every OCR text, and with the pass on paid for it again."""
    d = _DOCINTEL["cache_dir"]
    if not d or not os.path.isfile(path):
        return None
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return os.path.join(d, f"c-{h.hexdigest()[:16]}.txt")


def _docintel_cached_file(path: str) -> Optional[str]:
    """The cache file holding this file's text, if any: by its content, else by its path (runs cached before
    2026-12-22). A run made while this folder sat inside edde-api (``edde-api/edde-vision``) keyed its cache on
    that path, so the old form is tried too."""
    by_content = _docintel_content_file(path)
    if by_content and os.path.isfile(by_content):
        return by_content
    primary = _docintel_cache_file(path)
    if not primary or os.path.isfile(primary):
        return primary
    alias = legacy_alias(path, config.LEGACY_EDDE_ROOT, config.VISION_ROOT)
    old = _docintel_cache_file(alias) if alias else None
    return old if old and os.path.isfile(old) else primary


def docintel_text(path: str, call=None) -> Tuple[str, str]:
    """``(text, how)`` for one file. ``how``: ``sent`` (this process sent it to Azure: one billed page),
    ``cache`` (an earlier run's text, no Azure), ``failed`` (the call raised; not kept, so a later run may
    try again), ``off`` (not sent: pass switched off), ``""`` (no file). A file asked for again in the same
    process answers what it answered the first time, without a second call."""
    if not path or not os.path.isfile(path):
        return "", ""
    key = os.path.normcase(os.path.abspath(path))
    if key in _DOCINTEL_TEXT:
        return _DOCINTEL_TEXT[key]
    cached = _docintel_cached_file(path)
    if cached and os.path.isfile(cached):
        with open(cached, encoding="utf-8") as fh:
            _DOCINTEL_TEXT[key] = (fh.read(), "cache")
        by_content = _docintel_content_file(path)
        if by_content and not os.path.isfile(by_content):  # found by its old path: keep it by content too
            try:
                with open(by_content, "w", encoding="utf-8") as fh:
                    fh.write(_DOCINTEL_TEXT[key][0])
            except OSError:
                pass
        return _DOCINTEL_TEXT[key]
    cache = _docintel_content_file(path) or _docintel_cache_file(path)
    if not _DOCINTEL["live"]:
        _DOCINTEL_TEXT[key] = ("", "off")
        return _DOCINTEL_TEXT[key]
    try:
        text = (call or _docintel_call)(path)
    except Exception:  # noqa: BLE001 - enrichment must never stop a run
        _DOCINTEL_TEXT[key] = ("", "failed")
        return _DOCINTEL_TEXT[key]
    _DOCINTEL_TEXT[key] = (text, "sent")
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        with open(cache, "w", encoding="utf-8") as fh:
            fh.write(text)
    return _DOCINTEL_TEXT[key]


def docintel_pages_sent() -> int:
    """Pages this process sent to Document Intelligence (each file once)."""
    return sum(1 for _t, how in _DOCINTEL_TEXT.values() if how == "sent")


def docintel_page_text(path: str) -> str:
    """Selective Document Intelligence OCR text for one file. Empty on failure (``docintel_text``)."""
    return docintel_text(path)[0]


READ_MODEL_ID = "prebuilt-read"
AZURE_MAX_SIDE_PX = 10000  # Document Intelligence refuses a larger image (InvalidContentDimensions)


def _within_azure_pixels(path: str, out_path: str) -> str:
    """``path``, or a lossless copy at ``out_path`` scaled down to Azure's 10,000 px long side. EDDE resizes every
    scan before Azure (utils.resize_image); the pass sent the original, and a 7,481 × 10,092 TIFF came back with no
    text (learning/28). Never scaled up or further than the limit."""
    from PIL import Image

    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # large scans are the point here
    try:
        with Image.open(path) as im:
            if max(im.size) <= AZURE_MAX_SIDE_PX:
                return path
            scale = AZURE_MAX_SIDE_PX / max(im.size)
            size = (max(1, int(im.width * scale)), max(1, int(im.height * scale)))
            if im.mode in ("L", "RGB"):
                src = im
            else:  # bilevel / 16-bit grey → L; palette, CMYK, alpha → RGB (PNG cannot hold CMYK)
                src = im.convert("L" if im.mode in ("1", "LA", "I", "I;16", "F") else "RGB")
            src.resize(size, Image.LANCZOS).save(out_path)
        return out_path
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def _page_for_azure(path: str, work: str, page_no: int = 0) -> str:
    """``path``, or for a PDF of several pages a one-page copy of ``page_no`` in ``work``: the pass is for the page
    that was read. SO-20260396 GEN-07372, a 1,034-page spec read from its first page as one Manual, went whole:
    Azure read and billed every page, and a section deep inside gave the Building (learning/30)."""
    if not path.lower().endswith(".pdf"):
        return path
    import fitz

    try:
        src = fitz.open(path)
    except Exception:  # noqa: BLE001 - not readable here: sent as it is, as before
        return path
    with src:
        if src.page_count <= 1:
            return path
        os.makedirs(work, exist_ok=True)
        out = os.path.join(work, "page.pdf")
        one = fitz.open()
        one.insert_pdf(src, from_page=page_no, to_page=page_no)
        one.save(out)
        one.close()
    return out


def _docintel_call(path: str) -> str:
    """One Document Intelligence call (LIVE, one billed page). Raises on failure.

    Used when Buildings stay blank on a scan / raster after vision stand-in alone. The page goes to
    Azure's Read model (``config.DOCINTEL_MODEL = read``, the default) or to EDDE's custom extraction
    model (``custom``); the pass uses only the page's text, which both return.
    """
    import tempfile

    import azure_analyze
    import azure_upload

    creds = config.docintel_credentials()
    source = path
    with tempfile.TemporaryDirectory() as work:
        path = _page_for_azure(path, work, 0)  # the page read (page 1); never a whole manual
        if not path.lower().endswith(".pdf"):
            path = _within_azure_pixels(path, os.path.join(work, "capped.png"))
        limit = azure_upload.configure("S0", 0)
        up = azure_upload.prepare_upload(
            path, limit, out_stem=os.path.join(work, "p"),
            pdf_path=path if path.lower().endswith(".pdf") else None)
        model_id = creds["CUSTOM_MODEL_ID"] if config.DOCINTEL_MODEL == "custom" else READ_MODEL_ID
        result = azure_analyze.analyze_document(creds["ENDPOINT"], creds["API_KEY"], model_id, up.path)
    legacy = azure_analyze.to_legacy_result(result)
    try:  # the same answer's lines, kept for the OCR table (ocr_data, _box.xlsx): no call of their own
        from extract import ocr_lines

        ocr_lines.save_docintel_lines(source, legacy)
    except Exception:  # noqa: BLE001 - the text is what the pass needs; the lines are extra
        pass
    content = getattr(legacy, "content", None) or getattr(result, "content", None) or ""
    if content:
        return str(content)
    pages = getattr(legacy, "pages", None) or []
    lines = []
    for page in pages:
        for line in getattr(page, "lines", None) or []:
            t = getattr(line, "content", None) or getattr(line, "text", None)
            if t:
                lines.append(str(t))
    return "\n".join(lines)


def disciplines_cell(discipline: str, sub_discipline: str) -> str:
    """EDDE's cleaned ``Disciplines``: Discipline;Sub;Sub (``None Assigned`` when empty)."""
    parts = [str(discipline or "").strip()]
    parts += [p.strip() for p in str(sub_discipline or "").split(SUB_SEPARATOR)]
    return SUB_SEPARATOR.join(p for p in parts if p) or NONE_ASSIGNED


def _norm_disc(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").casefold())


def _taxonomy_primary(printed: str, taxonomy) -> Optional[str]:
    """Match a printed discipline word to an org primary name (Audio/Video, Audio Visual, …)."""
    if not printed or taxonomy is None:
        return None
    want = _norm_disc(printed)
    if not want:
        return None
    valids = list(getattr(taxonomy, "valid_disciplines", ()) or ())
    for d in valids:
        if _norm_disc(d) == want:
            return d
    # loose: a truncated read ("ELECTRICA") or another language ("ESTRUCTURAL"). Only for one printed word: E-401's
    # title "STRUCTURAL EXTERIOR LIGHTING ..." came back as printed "Structural Exterior" and made a lighting sheet
    # Structural (learning/28). And only when it names one org discipline: "MECHANICAL & ELECTRICAL" holds two, and
    # the first of a frozenset (its order changes per process) used to win, so UHN-000096 / PKWD-00006 flipped
    # between re-cleans (learning/27)
    if len(re.findall(r"[^\W\d_]+", printed)) != 1:
        return None
    loose = sorted(d for d in valids if want in _norm_disc(d) or _norm_disc(d) in want)
    return loose[0] if len(loose) == 1 else None


_AV_PREFIX = re.compile(r"^AV[\s\-]?\d", re.I)
_GLASS_SPECS = re.compile(r"\bglass\b|\bspecs?\b|\bspecification", re.I)


def _subs_under(primary: str, subs, taxonomy) -> list:
    """The engine's sub-disciplines the org files under ``primary``. When a printed discipline replaces the engine's,
    the old primary's subs do not follow it (70 Canuck "Architectural;HVAC", jan6067 "Electrical;Landscaping",
    learning/28). A taxonomy without sub-discipline lists keeps them all, as before."""
    subs = [p for p in subs if _norm_disc(p) != _norm_disc(primary)]
    by_disc = getattr(taxonomy, "valid_sub_disciplines", None)
    if not isinstance(by_disc, dict):
        return subs
    allowed = {_norm_disc(x) for x in (by_disc.get(str(primary).lower()) or ())}
    return [p for p in subs if _norm_disc(p) in allowed]


def prefer_printed_discipline(cell: str, discipline_printed: Optional[str], taxonomy,
                              *, drawing_number: str = "", description: str = "") -> Tuple[str, str]:
    """Prefer a sheet-printed / AV / glass-specs discipline when it is in the org taxonomy.

    Returns ``(disciplines_cell, rule)``. Empty rule = unchanged.
    """
    cell = cell or NONE_ASSIGNED
    if cell == NONE_ASSIGNED:
        return cell, ""
    parts = [p.strip() for p in str(cell).split(SUB_SEPARATOR) if p.strip()]
    primary = parts[0] if parts else ""
    printed = (discipline_printed or "").strip()
    hit = _taxonomy_primary(printed, taxonomy) if printed else None
    if hit and _norm_disc(hit) != _norm_disc(primary):
        rest = _subs_under(hit, parts[1:], taxonomy)
        return disciplines_cell(hit, SUB_SEPARATOR.join(rest)), "discipline_printed"
    if _AV_PREFIX.match(drawing_number or ""):
        for cand in ("Audio/Video", "Audio Visual", "Communications"):
            hit = _taxonomy_primary(cand, taxonomy)
            if hit and _norm_disc(hit) != _norm_disc(primary):
                rest = _subs_under(hit, parts[1:], taxonomy)
                return disciplines_cell(hit, SUB_SEPARATOR.join(rest)), "av_prefix"
    if (re.match(r"^S[\s\-]?\d", drawing_number or "", re.I)
            and _GLASS_SPECS.search(description or "")
            and _norm_disc(primary) != _norm_disc("Architectural")):
        hit = _taxonomy_primary("Architectural", taxonomy)
        if hit:
            return disciplines_cell(hit, "General"), "glass_specs_S_prefix"
    return cell, ""


# High-confidence ranker guess without text evidence (batch20: Echo buildings matched at ≥90%).
HIGH_CONF_BUILDING_PCT = 90.0
_SUGGESTION_PCT = re.compile(r"^(.*?)\s*\((\d+(?:\.\d+)?)\s*%\)\s*$")


def parse_building_suggestion(suggestion: str):
    """``(name, pct)`` from ``Norman Urquhart (97.8%)``; pct 0 when the suffix is missing."""
    text = str(suggestion or "").strip()
    if not text:
        return None, 0.0
    m = _SUGGESTION_PCT.match(text)
    if not m:
        return text, 0.0
    return (m.group(1).strip() or None), float(m.group(2))


def buildings_cell(buildings: str, needs_review: bool, *, suggestion: str = "",
                   fallback_reason: str = "") -> str:
    """EDDE's cleaned ``Buildings``: every review-flagged row is blank (``blank_review_flagged_buildings``).

    Until 2026-11-28 a ranker suggestion of 90 % or more with ``no_text_evidence`` was kept. It matched Echo
    117 of 117 on the labelled sets because the per-org heads learned those labels, and on 35 new sncdsb
    drawings it wrote "Main" / "Ground" / "Second" on 14 sheets that name no building (learning/24). The
    drawing decides: the suggestion stays in the raw file (``building_suggestion``), never in the cleaned
    cell. ``suggestion`` / ``fallback_reason`` are kept in the signature for callers.
    """
    if not needs_review and str(buildings or "").strip():
        return str(buildings).strip()
    if needs_review or not str(buildings or "").strip():
        return NONE_ASSIGNED
    return str(buildings).strip()


def _blank(reason: str) -> dict:
    row: dict = {c: None for c in CLASSIFICATION_COLUMNS}
    row.update({"Discipline": None, "Sub Discipline": None, "Buildings": None,
                "discipline_fallback_reason": reason, "building_fallback_reason": reason,
                "building_needs_review": False, "disciplines_cell": NONE_ASSIGNED,
                "buildings_cell": NONE_ASSIGNED})
    return row


def classify_sheet(engine: Engine, org: OrgClassify, *, site: str, description: str, drawing_number: str,
                   project: str, ocr_text: str, source_path: str = "", strip_values: Optional[List[str]] = None,
                   text_source: str = "", title_block_text: str = "") -> dict:
    """One sheet's classification: the raw-file columns (``CLASSIFICATION_COLUMNS``) plus the two
    cleaned cells ``disciplines_cell`` / ``buildings_cell``. Same inputs, same answer (memoised).
    ``title_block_text``: the sheet's project / site / address boxes (``title_block_text_of``)."""
    if not engine.ready:
        return _blank(f"engine_off: {engine.error}")
    strip = [s for s in (strip_values or []) if s]
    key = hashlib.sha1(json.dumps([org.org, site, description, drawing_number, project, ocr_text, strip,
                                   source_path if source_path.lower().endswith(".pdf") else "", title_block_text],
                                  ensure_ascii=False).encode("utf-8")).hexdigest()
    if key in engine.memo:
        return dict(engine.memo[key])
    row = _blank("")
    row["classification_text_source"] = text_source or None
    try:
        from vision_engine import classify_row
        from vision_engine import edde_model

        cfg = dict(engine.cfg)
        cfg["discipline_metadata_strip_values"] = strip or None
        kwargs = dict(site=site or "", description=description or "", drawing_number=drawing_number or "",
                      ocr_text=ocr_text or "", config=cfg, discipline_metadata_strip_values=strip or None,
                      org_taxonomy=org.taxonomy, prefix_signal_enabled=engine.prefix_signal_enabled,
                      prefix_to_primary=engine.prefix_to_primary, prefix_hints=engine.prefix_hints)
        bundle = getattr(engine.model, "bundle", None) if getattr(engine.model, "enabled", False) else None
        if bundle is not None:
            result = edde_model.classify_with_model_org_safe(
                engine.classifier, bundle=bundle, threshold=float(engine.model.threshold), **kwargs)
        else:
            result = classify_row(classifier=engine.classifier, **kwargs)
        if engine.sheet_keywords:
            # EDDE's main script: an S sheet (S hints Site / Structural) takes the discipline its whole sheet's
            # keywords clearly favour (discipline_prefix_gate.s_sheet_by_sheet_keywords; CNT-00066, HS-0082)
            from vision_engine.discipline_prefix_gate import s_sheet_by_sheet_keywords

            result = s_sheet_by_sheet_keywords(result, drawing_number or "", ocr_text or "", engine.sheet_keywords)
        discipline = result.get("discipline", "TBD") or "TBD"
        sub = "" if discipline == "TBD" else (result.get("sub_discipline", "") or "")
        confidence = result.get("confidence", {}) or {}
        ordered = sorted(confidence.values(), reverse=True)
        top = float(ordered[0]) if ordered else 0.0
        margin = top - (float(ordered[1]) if len(ordered) > 1 else 0.0)
        row.update({
            "Discipline": discipline, "Sub Discipline": sub,
            "discipline_source": str(result.get("discipline_source", "") or ""),
            "discipline_fallback_reason": str(result.get("discipline_fallback_reason", "") or ""),
            "discipline_rule_needs_review": bool(result.get("rule_needs_review", False)),
            "discipline_rule_reason": str(result.get("rule_reason", "") or ""),
            "discipline_conf_top_pct": top, "discipline_conf_margin_pct": margin,
        })
        for col in ("discipline_needs_review", "discipline_review_reason", "discipline_mixed_evidence",
                    "discipline_mixed_reason", "discipline_secondary_candidates",
                    "discipline_filtered_invalid_subdisciplines", "discipline_model_version",
                    "discipline_sub_source", "discipline_sub_suggestions"):
            row[col] = result.get(col, "")
        row["disciplines_cell"] = disciplines_cell(discipline, sub)
    except Exception as exc:  # noqa: BLE001
        row["discipline_fallback_reason"] = f"classification_error: {type(exc).__name__}"
        row["disciplines_cell"] = NONE_ASSIGNED
    if org.building is not None:
        from vision_engine.edde_building import building_columns_for_row

        b = building_columns_for_row(org.building, description=description or "", drawing_number=drawing_number or "",
                                     site=site or "", project=project or "", ocr_text=ocr_text or "",
                                     source_path=source_path or "", title_block_text=title_block_text or "")
        row["Buildings"] = b.get("buildings") or None
        for col in BUILDING_AUDIT:
            row[col] = b.get(col, "")
        row["buildings_cell"] = buildings_cell(
            b.get("buildings"), bool(b.get("building_needs_review")),
            suggestion=str(b.get("building_suggestion") or ""),
            fallback_reason=str(b.get("building_fallback_reason") or ""))
    engine.memo[key] = dict(row)
    return row


def strip_values_of(values: dict) -> List[str]:
    """Row metadata EDDE removes from the OCR before it scores disciplines: the building address
    and the architect columns (a consultant's name must not read as a discipline)."""
    out = [values.get("building_address")]
    authors = [a for a in (values.get("authors") or []) if a]
    out += authors[:3] + ([";".join(authors[3:])] if len(authors) > 3 else [])
    return [str(v) for v in out if v and str(v).strip()]


def _apply_printed_discipline(row: dict, org: OrgClassify, cleaned_values: dict) -> dict:
    cell, rule = prefer_printed_discipline(
        row.get("disciplines_cell") or NONE_ASSIGNED,
        cleaned_values.get("discipline_printed"),
        getattr(org, "taxonomy", None),
        drawing_number=cleaned_values.get("document_number") or "",
        description=cleaned_values.get("title") or "",
    )
    if rule:
        row = dict(row)
        row["disciplines_cell"] = cell
        parts = [p for p in cell.split(SUB_SEPARATOR) if p]
        if parts:
            row["Discipline"] = parts[0]
            row["Sub Discipline"] = SUB_SEPARATOR.join(parts[1:])
        prev = str(row.get("discipline_fallback_reason") or "")
        row["discipline_fallback_reason"] = (prev + ";" if prev else "") + rule
        row["discipline_source"] = (str(row.get("discipline_source") or "") + "+printed").strip("+")
    return row


BUILDING_INITIALS_MIN = 4  # PMCRT; 3-letter initials (TGH, PMH) are too often other things


def expand_building_initials(text: str, building_ctx) -> str:
    """``text`` plus the full name of each org building whose initials (at least ``BUILDING_INITIALS_MIN``
    letters, belonging to that one building) are printed as a word in capitals. The title block of UHN-000036
    prints "PMCRT" / "PROJECT: PMCRT 4FL", the org's building is "Princess Margaret Cancer Research Tower",
    and EDDE's engine, which matches names, found nothing (learning/26). The engine then decides as always."""
    locs = getattr(building_ctx, "locations_by_site", None) or {}
    by_initials: Dict[str, set] = {}
    for entries in locs.values():
        for e in entries or []:
            if (e or {}).get("depth") != 0:
                continue
            name = str(e.get("value") or "").strip()
            ini = "".join(w[0] for w in re.findall(r"[A-Za-z]+", name)).upper()
            if len(ini) >= BUILDING_INITIALS_MIN:
                by_initials.setdefault(ini, set()).add(name)
    words = set(re.findall(r"\b[A-Z]{%d,}\b" % BUILDING_INITIALS_MIN, text or ""))
    names = [next(iter(n)) for ini, n in sorted(by_initials.items()) if ini in words and len(n) == 1]
    names = [n for n in names if n.upper() not in (text or "").upper()]
    return "\n".join([text] + names) if names else text


def title_block_text_of(values: dict, building_ctx) -> str:
    """The sheet's project / client / site / address boxes as vision read them, building initials expanded: where
    a sheet names the building it is for (learning/27). The client line is one of them: Elekta's sheets name toh's
    building only there ("THE OTTAWA HOSPITAL CANCER CENTRE"), and once Site is that building's site (General
    Campus, 2026-12-03) the per-org head preferred "Main" and the printed building was blanked for review. The
    sheet title is left out: it names the view ("SUB-BASEMENT PLAN", "FOUNDATION PLAN"), and floor words filed as
    buildings would pass."""
    parts = [values.get("project_name"), values.get("client"), values.get("site"), values.get("building_address")]
    text = "\n".join(str(p).strip() for p in parts if p and str(p).strip() and str(p).strip() != NONE_ASSIGNED)
    return expand_building_initials(text, building_ctx) if text else ""


def classify_read(engine: Engine, org: OrgClassify, *, cleaned_values: dict, project_text: str, pdf_text: str,
                  has_text: bool, text_incomplete: bool, path: str,
                  enrich_ocr: bool = True) -> dict:
    """``classify_sheet`` for one read of the extract run, from its cleaned values.

    When Buildings stay blank and the page has no usable text layer, optionally run Document
    Intelligence once (``enrich_ocr``) and classify again with that OCR text. With
    ``config.DOCINTEL_ALL_SCANS`` every page with no text layer goes, found Buildings or not (learning/28).
    """
    text, source = classification_text(pdf_text, has_text, text_incomplete, cleaned_values)
    project = "" if project_text in (None, NONE_ASSIGNED) else project_text
    block = title_block_text_of(cleaned_values, org.building if org else None)
    row = classify_sheet(
        engine, org, site=cleaned_values.get("site") or "", description=cleaned_values.get("title") or "",
        drawing_number=cleaned_values.get("document_number") or "", project=project,
        ocr_text=expand_building_initials(text, org.building if org else None),
        source_path=path, strip_values=strip_values_of(cleaned_values), text_source=source,
        title_block_text=block)
    need_ocr = (enrich_ocr and path and not has_text
                and (config.DOCINTEL_ALL_SCANS or (row.get("buildings_cell") or NONE_ASSIGNED) == NONE_ASSIGNED))
    how = ""
    if need_ocr:
        extra, how = docintel_text(path)
        if extra.strip():
            merged = f"{text}\n{extra}".strip() if text else extra
            row = classify_sheet(
                engine, org, site=cleaned_values.get("site") or "", description=cleaned_values.get("title") or "",
                drawing_number=cleaned_values.get("document_number") or "", project=project,
                ocr_text=expand_building_initials(merged, org.building if org else None),
                source_path=path, strip_values=strip_values_of(cleaned_values),
                text_source=(source + "+docintel") if source != "none" else "docintel", title_block_text=block)
    # sent = this run sent the page to Document Intelligence (one billed page, config.DOCINTEL_CAD_PER_PAGE),
    # on config.DOCINTEL_MODEL: the cost report prices the page by it
    row["classification_docintel"] = how or None
    row["classification_docintel_model"] = config.DOCINTEL_MODEL if how == "sent" else None
    return _apply_printed_discipline(row, org, cleaned_values)


def disciplines_right(vision_cell: Optional[str], label: Optional[str]) -> Optional[Dict[str, bool]]:
    """Score a ``Disciplines`` cell against Echo's label (``Architectural;Demolition``): whether the
    primary discipline is the label's first, is anywhere in it, whether the cell holds every label
    part (the engine may name more sub-disciplines than the label), and whether it matches exactly.
    None when the sheet has no label."""
    if label is None or str(label).strip() in ("", "nan"):
        return None
    norm = lambda s: [p.strip().lower() for p in str(s or "").split(SUB_SEPARATOR) if p.strip()]  # noqa: E731
    want, got = norm(label), norm(vision_cell)
    if got == [NONE_ASSIGNED.lower()]:
        got = []
    return {"first": bool(got and want and got[0] == want[0]),
            "any": bool(got and got[0] in want),
            "covers": bool(got and want and set(want) <= set(got)),
            "exact": bool(got and set(got) == set(want))}
