"""Azure Document Intelligence v4.0 (API 2024-11-30) call and result adapter.

The pipeline was written against ``azure-ai-formrecognizer`` 3.3.1, which can only
send API 2023-07-31. ``analyze_document`` sends API 2024-11-30 through
``azure-ai-documentintelligence``, and ``to_legacy_result`` hands ``utils.analyze_read``
a result with the shape the old SDK gave it, so the code reading it is unchanged:

- ``document.fields[name].value`` is the typed value (``value_string``, ``value_date``, ...)
  and ``.content`` is ``None`` when empty
- polygons are lists of ``Point(x, y)``, not the flat ``[x0, y0, x1, y1, ...]`` of v4.0
- ``line.get_words()`` returns the page's words whose span lies inside one of the
  line's spans (v4.0 has no ``get_words``)
- ``page.angle`` is ``None`` when 0 and wrapped to (-180, 180]; ``page.unit`` is a plain str
- missing lists and maps (pages, lines, words, documents, fields) are ``[]`` / ``{}``

High-resolution OCR (``ocrHighResolution``) is a paid add-on Microsoft aims at small text
on large sheets (A1/A2/A3, engineering drawings), billed per page on top of the model.
``[PIPELINE_SETTINGS] azure_high_resolution`` picks the pages that ask for it: ``off``
(default), ``large`` (sheets of ``azure_high_resolution_min_size`` or bigger, ANSI A-E)
or ``all``. Microsoft lists premium add-ons as unsupported on the free F0 tier; when Azure
refuses the add-on, the page is re-sent without it and the rest of the run stops asking.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, NamedTuple, Optional, Sequence

API_VERSION = "2024-11-30"
SDK_DIST_NAME = "azure_ai_documentintelligence"

HIGH_RESOLUTION = "ocrHighResolution"
HIGH_RES_MODES = ("off", "large", "all")
SHEET_SIZES = "ABCDE"  # ANSI A (8.5x11 in) .. E (34x44 in), as utils.standard_sizes
# D = 22x34 in (about A1): full-size sheets, where title-block text is smallest
# relative to the sheet.
DEFAULT_HIGH_RES_MIN_SIZE = "D"

_logger = logging.getLogger(__name__)
_high_res_mode = "off"
_high_res_min_size = DEFAULT_HIGH_RES_MIN_SIZE
_high_res_refused: Optional[str] = None  # Azure's answer, once it refused the add-on

# The old SDK always sent unicodeCodePoint (Python string offsets); v4.0 sends nothing
# and the service then counts text elements. Kept so span offsets stay as before.
STRING_INDEX_TYPE = "unicodeCodePoint"

# DocumentField.type -> the attribute holding its typed value (old SDK: field.value).
_VALUE_ATTR = {
    "string": "value_string",
    "date": "value_date",
    "time": "value_time",
    "phoneNumber": "value_phone_number",
    "number": "value_number",
    "integer": "value_integer",
    "selectionMark": "value_selection_mark",
    "countryRegion": "value_country_region",
    "signature": "value_signature",
    "array": "value_array",
    "object": "value_object",
    "currency": "value_currency",
    "address": "value_address",
    "boolean": "value_boolean",
    "selectionGroup": "value_selection_group",
}


def sdk_version() -> Optional[str]:
    try:
        from azure.ai.documentintelligence import __version__

        return __version__
    except Exception:
        return None


def analyze_document(endpoint: str, key: str, model_id: str, path: str,
                     *, features: Optional[Sequence[str]] = None,
                     api_version: str = API_VERSION):
    """POST the file at ``path`` to ``model_id`` and wait for the v4.0 AnalyzeResult.

    ``features`` are add-ons for this one call (e.g. ``[HIGH_RESOLUTION]``).
    """
    from azure.ai.documentintelligence import DocumentIntelligenceClient
    from azure.core.credentials import AzureKeyCredential

    with open(path, "rb") as fh:
        data = fh.read()
    with DocumentIntelligenceClient(
        endpoint=endpoint, credential=AzureKeyCredential(key), api_version=api_version
    ) as client:
        poller = client.begin_analyze_document(
            model_id,
            data,
            # Raw file bytes; the SDK would otherwise label them application/json.
            content_type="application/octet-stream",
            string_index_type=STRING_INDEX_TYPE,
            features=list(features) if features else None,
        )
        return poller.result()


# --- high-resolution add-on ----------------------------------------------------------


def configure_high_resolution(mode: Optional[str] = "off",
                              min_size: Optional[str] = DEFAULT_HIGH_RES_MIN_SIZE) -> str:
    """Set the run's add-on choice from config; returns the mode in force."""
    global _high_res_mode, _high_res_min_size, _high_res_refused
    mode_norm = (mode or "off").strip().lower()
    if mode_norm not in HIGH_RES_MODES:
        _logger.warning("Unknown azure_high_resolution %r; using off", mode)
        mode_norm = "off"
    size_norm = (min_size or DEFAULT_HIGH_RES_MIN_SIZE).strip().upper()
    if size_norm not in SHEET_SIZES or len(size_norm) != 1:
        _logger.warning(
            "Unknown azure_high_resolution_min_size %r; using %s",
            min_size, DEFAULT_HIGH_RES_MIN_SIZE,
        )
        size_norm = DEFAULT_HIGH_RES_MIN_SIZE
    _high_res_mode, _high_res_min_size, _high_res_refused = mode_norm, size_norm, None
    return mode_norm


def high_resolution_settings() -> Dict[str, Any]:
    """The run's add-on choice, for the config snapshot and logs."""
    return {
        "mode": _high_res_mode,
        "min_size": _high_res_min_size,
        "refused": _high_res_refused,
    }


def high_resolution_wanted() -> bool:
    """True while the run may ask for the add-on (configured on, not refused)."""
    return _high_res_mode != "off" and _high_res_refused is None


def features_for(sheet_size: Optional[str]) -> List[str]:
    """Add-ons to ask for on a page of ANSI ``sheet_size`` (A-E; None = unknown)."""
    if _high_res_refused is not None or _high_res_mode == "off":
        return []
    if _high_res_mode == "all":
        return [HIGH_RESOLUTION]
    size = (sheet_size or "").strip().upper()
    if len(size) == 1 and size in SHEET_SIZES and (
        SHEET_SIZES.index(size) >= SHEET_SIZES.index(_high_res_min_size)
    ):
        return [HIGH_RESOLUTION]
    return []


def is_feature_rejection(exc: BaseException) -> bool:
    """True when Azure refused the request for the add-on (e.g. on the free F0 tier)."""
    if getattr(exc, "status_code", None) not in (400, 403):
        return False
    text = str(exc).lower()
    return any(token in text for token in ("highresolution", "feature", "premium"))


def note_high_resolution_refused(exc: BaseException) -> None:
    """Stop asking for the add-on for the rest of the run."""
    global _high_res_refused
    _high_res_refused = str(exc).strip().splitlines()[0][:300] if str(exc).strip() else "refused"
    _logger.warning(
        "Azure refused the %s add-on; the rest of this run goes without it: %s",
        HIGH_RESOLUTION, _high_res_refused,
    )


# --- legacy-shaped result -------------------------------------------------------


class Point(NamedTuple):
    x: float
    y: float


@dataclass
class Span:
    offset: int
    length: int


@dataclass
class LegacyRegion:
    """Where a field was read: its page and polygon (the page's unit)."""
    page_number: Optional[int]
    polygon: List[Point]


@dataclass
class LegacyField:
    value: Any
    value_type: Optional[str]
    content: Optional[str]
    confidence: Optional[float]
    bounding_regions: List[LegacyRegion] = field(default_factory=list)


@dataclass
class LegacyDocument:
    doc_type: Optional[str]
    confidence: Optional[float]
    fields: Dict[str, LegacyField]


@dataclass
class LegacyWord:
    content: Optional[str]
    confidence: Optional[float]
    span: Optional[Span]
    polygon: List[Point]


@dataclass
class LegacyLine:
    content: Optional[str]
    polygon: List[Point]
    spans: List[Span]
    _page_words: List[LegacyWord] = field(default_factory=list, repr=False)

    def get_words(self) -> List[LegacyWord]:
        return [w for w in self._page_words if _in_span(w, self.spans)]


@dataclass
class LegacyPage:
    page_number: Optional[int]
    angle: Optional[float]
    width: Optional[float]
    height: Optional[float]
    unit: Optional[str]
    lines: List[LegacyLine]
    words: List[LegacyWord]


@dataclass
class LegacyResult:
    api_version: Optional[str]
    model_id: Optional[str]
    content: Optional[str]
    pages: List[LegacyPage]
    documents: List[LegacyDocument]


def _plain(value) -> Optional[str]:
    """A str-valued enum (LengthUnit.PIXEL, DocumentFieldType.STRING) as its plain str."""
    if value is None:
        return None
    return str(getattr(value, "value", value))


def to_points(polygon) -> List[Point]:
    """v4.0 flat ``[x0, y0, x1, y1, ...]`` -> ``[Point(x0, y0), ...]``."""
    if not polygon:
        return []
    return [Point(polygon[i], polygon[i + 1]) for i in range(0, len(polygon) - 1, 2)]


def _span(span) -> Optional[Span]:
    if span is None:
        return None
    return Span(offset=span.offset, length=span.length)


def _in_span(word: LegacyWord, spans: List[Span]) -> bool:
    if word.span is None:
        return False
    start, end = word.span.offset, word.span.offset + word.span.length
    return any(start >= s.offset and end <= s.offset + s.length for s in spans)


def _angle(angle) -> Optional[float]:
    # The old SDK: None when 0 or missing, else wrapped to (-180, 180].
    if not angle:
        return None
    return angle - 360.0 if angle > 180.0 else angle


def field_value(doc_field) -> Any:
    attr = _VALUE_ATTR.get(_plain(getattr(doc_field, "type", None)) or "")
    return getattr(doc_field, attr, None) if attr else None


def _field(doc_field) -> LegacyField:
    return LegacyField(
        value=field_value(doc_field),
        value_type=_plain(getattr(doc_field, "type", None)),
        content=doc_field.content if doc_field.content else None,
        confidence=doc_field.confidence,
        bounding_regions=[
            LegacyRegion(page_number=region.page_number, polygon=to_points(region.polygon))
            for region in (getattr(doc_field, "bounding_regions", None) or [])
        ],
    )


def _page(page) -> LegacyPage:
    words = [
        LegacyWord(
            content=w.content,
            confidence=w.confidence,
            span=_span(w.span),
            polygon=to_points(w.polygon),
        )
        for w in (page.words or [])
    ]
    lines = [
        LegacyLine(
            content=ln.content,
            polygon=to_points(ln.polygon),
            spans=[_span(s) for s in (ln.spans or []) if s is not None],
            _page_words=words,
        )
        for ln in (page.lines or [])
    ]
    return LegacyPage(
        page_number=page.page_number,
        angle=_angle(page.angle),
        width=page.width,
        height=page.height,
        unit=_plain(page.unit),
        lines=lines,
        words=words,
    )


def to_legacy_result(result) -> LegacyResult:
    """A v4.0 ``AnalyzeResult`` in the shape ``utils.analyze_read`` reads (see module doc)."""
    documents = [
        LegacyDocument(
            doc_type=doc.doc_type,
            confidence=doc.confidence,
            fields={name: _field(f) for name, f in (doc.fields or {}).items()},
        )
        for doc in (result.documents or [])
    ]
    return LegacyResult(
        api_version=result.api_version,
        model_id=result.model_id,
        content=result.content,
        pages=[_page(p) for p in (result.pages or [])],
        documents=documents,
    )
