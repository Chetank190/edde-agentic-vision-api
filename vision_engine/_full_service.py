"""
Canonical discipline-classification engine for EDDE.

Verbatim copy of discipline_classification/discipline_engine/service.py
(workspace HEAD 9ec62cd, 2026-09-17); only this docstring differs. When the
standalone engine improves, overwrite this file from that copy again.
``discipline_engine.service`` re-exports ``classify_row`` / ``build_default_config``.
"""

import logging
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from .classify import DrawingClassifier
from .discipline_admission import decide_discipline_admission
from .discipline_prefix_gate import (
    PREFIX_TO_PRIMARY,
    drawing_number_signal_text,
    drawing_prefix_support_hint,
    extract_drawing_prefix,
    ocr_vetoes_locked_rule,
    prefix_complements_locked_rule,
)
from .discipline_late_merge import (
    _rank_subdisciplines_for_discipline,
    _select_subdisciplines,
    late_stage_merge_full_ocr_with_site_description,
)
from .discipline_text_filters import (
    ocr_informative_ratio,
    ocr_text_for_discipline_classification,
    strip_discipline_metadata_substrings,
)

from .normalization import advanced_clean_ocr_text, safe_text
from .rules import load_rules, classify_rules
from .fallback import confidence_metrics

_logger = logging.getLogger(__name__)
_REGEX_CACHE: dict[tuple[str, int], re.Pattern] = {}
_SIMPLE_PAGE_NUMBER_RE = re.compile(
    r"^\d+[A-Za-z]?(?:\.\d+)?(?:\s+of\s+\d+)?$",
    re.IGNORECASE,
)
_SECTION_STYLE_DRAWING_NUMBER_RE = re.compile(
    r"^\d+\.\d+\.\d+[A-Za-z]?$",
    re.IGNORECASE,
)
_PAGE_OF_RE = re.compile(r"^\d+\s+of\s+\d+$", re.IGNORECASE)
_CUP_PREFIX_RE = re.compile(r"\bCUP[-\s]", re.IGNORECASE)
_SK_DRAWING_NUMBER_RE = re.compile(r"(?:^|[-_\s])SK(?:[-_\s]|\d|$)", re.IGNORECASE)


def _compiled_regex(pattern: str, flags: int = re.IGNORECASE) -> re.Pattern:
    key = (pattern, flags)
    compiled = _REGEX_CACHE.get(key)
    if compiled is None:
        compiled = re.compile(pattern, flags=flags)
        _REGEX_CACHE[key] = compiled
    return compiled


def _summarize_scores(confidence: Dict, limit: int = 5) -> str:
    if not confidence:
        return "none"
    ordered = sorted(confidence.items(), key=lambda item: item[1], reverse=True)[:limit]
    return ", ".join(f"{label}={score:.1f}%" for label, score in ordered)


def _short_text(value: str, limit: int = 180) -> str:
    text = (value or "").replace("\r", " ").replace("\n", " ").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


_PRIMARY_SHEET_TYPE_PATTERNS = (
    r"\bfloor\s+plans?\b",
    r"\bplan\s+views?\b",
    r"\blayouts?\b",
    r"\bdetails?\b",
    r"\bschematics?\b",
    r"\blegends?\b",
    r"\bdrawing\s+lists?\b",
    r"\bnew\s+work\b",
    r"\bscales?\b",
)

_DISCIPLINE_SIGNAL_PATTERNS = {
    "Electrical": (
        r"\belectrical\b",
        r"\bpower\b",
        r"\bwiring\b",
        r"\bcircuit\b",
        r"\bbreaker\b",
        r"\bpanel\b",
        r"\bswitchboards?\b",
        r"\bsingle\s+line\b",
        r"\bone\s+line\b",
        r"\btransformer\b",
        r"\breceptacle\b",
    ),
    "Mechanical": (
        r"\bmechanical\b",
        r"\bmech\b",
        r"\bhvac\b",
        r"\bpiping\b",
        r"\bpipe\b",
        r"\bplumbing\b",
        r"\bduct\b",
        r"\bair\s+side\b",
        r"\bcompressor\b",
        r"\bcryo(?:cooler)?\b",
        r"\bheating\b",
        r"\bcentral\s+utility\s+plant\b",
        r"\bcooling\s+tower\b",
        r"\bfire\s+protection\b",
        r"\bsprinklers?\b",
        r"\bstandpipe\b",
    ),
    "Equipment": (
        r"\bequipment\b",
        r"\bcabinet\b",
        r"\bgantry\b",
        r"\bpatient\s+chair\b",
        r"\bmeasurement\s+unit\b",
        r"\bmegin\b",
        r"\belekta\b",
        r"\bneuromag\b",
    ),
    "Structural": (
        r"\bstructural\b",
        r"\bframing\b",
        r"\bbeam\b",
        r"\bcolumn\b",
        r"\bfoundation\b",
        r"\bretaining\s+walls?\b",
        r"\blintels?\b",
        r"\bR\.?\s*C\.?\b",
        r"\breinforced\s+concrete\b",
    ),
    "Site": (
        r"\bplot\s+plans?\b",
        r"\bsite\s+services?\b",
        r"\bsite\s+plans?\b",
        r"\bcivil\b",
        r"\blandscap(?:e|ing)\b",
        r"\bgrading\b",
        r"\bsurvey\b",
        r"\bpaving\b",
    ),
    "Architectural": (
        r"\barchitectural\b",
        r"\bpartition\b",
        r"\breflected\s+ceiling\b",
        r"\bmillwork\b",
        r"\bfinish(?:es)?\b",
        r"\bdoor\s+schedule\b",
        r"\broom\s+schedule\b",
    ),
}

_SYSTEM_SUBDISCIPLINE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    # "phase" must not match project phasing ("PHASE 2", "PHASE II") — only
    # electrical usage ("single phase", "phase voltage").
    ("Power", (r"\bpower\b", r"\bwiring\b", r"\bbreakers?\b", r"\bpanels?\b", r"\btransformers?\b", r"\breceptacles?\b", r"\bground(?:ing)?\b", r"\bups\b", r"\bvoltage\b", r"\bphase\b(?!\s*(?:\d|[ivx]+\b))")),
    ("Lighting", (r"\blighting\b", r"\blight(?:ing)?\s+fixtures?\b", r"\bluminaires?\b", r"\bemergency\s+lights?\b")),
    ("Systems", (r"\bsystems?\b", r"\bdata\s+(?:outlets?|cables?)\b", r"\bcommunication\s+devices?\b", r"\bsecurity\s+(?:camera|cameras|system)\b", r"\boccupancy\s+sensors?\b", r"\bx[-\s]?ray\s+in\s+use\b")),
    ("Communications", (r"\bcommunications?\b", r"\bvoice\s*/\s*data\b", r"\bvoice\s+data\b", r"\bdata\s+(?:outlets?|cables?|drops?)\b", r"\bcommunications?\s+closets?\b", r"\bdata\s+closets?\b", r"\bnetwork\b", r"\blan\b", r"\btelecom\b", r"\bcable\s+tray\b", r"\bpatch\s+panels?\b", r"\bfib(?:er|re)(?:\s+optic)?\b", r"\bethernet\b", r"\bnurse\s+call\b", r"\bcctv\b", r"\bintercom\b")),
    ("Security", (r"\bsecurity\b", r"\baccess\s+control\b", r"\bvideo\s+surveillance\b", r"\bsurveillance\b", r"\bcctv\b", r"\bcard\s+readers?\b", r"\bdoor\s+contacts?\b", r"\bkeypads?\b", r"\bpatient\s+wander\b", r"\bRS[-\s]?485\b")),
    ("Audio Visual", (r"\baudio\s*/?\s*visual\b", r"\baudiovisual\b", r"\bAV\s+systems?\b", r"\bsound\s+systems?\b", r"\bprojection\b", r"\bmicrophones?\b")),
    ("Controls", (r"\bcontrols?\b", r"\bcontrol\s+wiring\b", r"\bthermostats?\b", r"\bsensors?\b", r"\bhumidistats?\b")),
    ("HVAC", (r"\bhvac\b", r"\bheating\b", r"\bcooling\b", r"\bair\s+side\b", r"\bducts?\b", r"\bdiffusers?\b", r"\bsupply\s+air\b", r"\breturn\s+air\b", r"\bexhaust\s+air\b", r"\boutdoor\s+air\b", r"\bgrilles?\b", r"\bdampers?\b", r"\bvav\b", r"\bcav\b", r"\berv\b", r"\bhrv\b", r"\brtu\b", r"\bmake[-\s]?up\s+air\b", r"\breheat\b", r"\bventilation\b", r"\bair\s+flow\b", r"\bahu\b", r"\bfcu\b")),
    ("Piping", (r"\bpiping\b", r"\bpipes?\b", r"\bvalves?\b", r"\bball\s+valves?\b", r"\bhoses?\b", r"\btubes?\b", r"\bchilled\s+water\b", r"\bhot\s+water\b", r"\bcondensate\b")),
    ("Plumbing", (r"\bplumbing\b", r"\bdrains?\b", r"\bsanitary\b", r"\bwaste\b", r"\bdomestic\s+water\b", r"\bfixtures?\b")),
    ("Medical Gases", (r"\bmedical\s+gas(?:es)?\b", r"\boxygen\b", r"\bnitrous\b", r"\bvacuum\b", r"\bmed(?:ical)?\s+air\b")),
    ("Gases", (r"\bgas(?:es)?\b", r"\bhelium\b", r"\bnitrogen\b", r"\bexhaust\s+gas\b")),
    ("Steam", (r"\bsteam\b", r"\bcondensate\b")),
    (
        "Pneumatic",
        (
            r"\bpneumatic\b",
            r"\bpneum\.?\b",
            r"\bpneum\.?\s+tub(?:e|ing)s?\b",
            r"\bcompressed\s+air\b",
            r"\bair\s+compressors?\b",
        ),
    ),
    ("Life Safety", (r"\blife\s+safety\b", r"\bfire\s+alarm\b", r"\bfire\s+protection\b", r"\bemergency\b", r"\bexit\b")),
    ("Millwork", (r"\bmillwork\b", r"\bcabinets?\b", r"\bcounters?\b")),
    ("Furniture", (r"\bfurniture\b", r"\bchairs?\b", r"\btables?\b")),
    ("Framing", (r"\bframing\b", r"\bbeams?\b", r"\bcolumns?\b", r"\bjoists?\b", r"\btrusses?\b")),
    ("Landscaping", (r"\blandscap(?:e|ing)\b", r"\bplanting\b", r"\birrigation\b", r"\bgrading\b", r"\bgardens?\b", r"\bcourtyards?\b")),
    ("Services", (r"\bservices?\b", r"\butility\b", r"\butilities\b", r"\bu\s*/\s*g\s+services?\b", r"\bunderground\s+services?\b", r"\bparking\s+control\b", r"\bpay\s+on\s+foot\b")),
    ("Survey", (r"\bsurvey\b", r"\btopographic\b", r"\bbenchmark\b")),
)

_SHEET_TYPE_SUBDISCIPLINE_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("Cover Page", (r"\bcover\s+(?:page|sheet)\b", r"\btitle\s+sheet\b")),
    ("Key Plans", (r"\bkey\s+plans?\b",)),
    # Bare "plan(s)" must not fire for "PLAN DETAILS" / "PLAN SCHEDULE(S)"
    # titles — those are Details/Schedules sheets, not floor plans.
    ("Floor Plan", (r"\bfloor\s+plans?\b", r"\bplans?\b(?!\s+details?\b)(?!\s+schedules?\b)", r"\bplan\s+views?\b", r"\blayouts?\b")),
    ("Reflected Ceiling Plan", (r"\breflected\s+ceiling\s+plans?\b", r"\brcp\b")),
    ("Details", (r"\bdetails?\b",)),
    ("Sections", (r"\bsections?\b",)),
    ("Elevations", (r"\belevations?\b", r"\beelvations?\b")),
    ("Interior Elevations", (r"\binterior\s+elevations?\b", r"\binterior\s+eelvations?\b")),
    ("Exterior Elevations", (r"\bexterior\s+elevations?\b", r"\bexterior\s+eelvations?\b")),
    ("Schematics", (r"\bschematics?\b", r"\bdiagrams?\b")),
    ("Single Line Diagrams", (r"\bsingle\s+line\b", r"\bone\s+line\b")),
    ("Riser Diagrams", (r"\briser\s+diagrams?\b", r"\briser\b")),
    ("Demolition", (r"\bdemolition\b", r"\bdemoution\b", r"\bdemoliton\b", r"\bdemoltion\b", r"\bdemo\b")),
    ("Site Plan", (r"\bsite\s+plans?\b",)),
)

_SHEET_TYPE_SUBDISCIPLINES = frozenset(
    sub.lower() for sub, _patterns in _SHEET_TYPE_SUBDISCIPLINE_PATTERNS
)
_SYSTEM_SUBDISCIPLINES = frozenset(
    sub.lower() for sub, _patterns in _SYSTEM_SUBDISCIPLINE_PATTERNS
)
_SUBDISCIPLINE_ALIASES = {
    "single line diagram": "Single Line Diagrams",
    "single-line diagram": "Single Line Diagrams",
    "one line diagram": "Single Line Diagrams",
    "one-line diagram": "Single Line Diagrams",
    "riser diagram": "Riser Diagrams",
    "floor plans": "Floor Plan",
    "floor plan": "Floor Plan",
    "layout": "Floor Plan",
    "layouts": "Floor Plan",
    "plan": "Floor Plan",
    "plans": "Floor Plan",
}

# When a proposed sub-discipline is not in the org taxonomy, try these
# semantic fallback buckets (lowercased) before dropping it — but only when
# the org actually defines the fallback name for that discipline. Example:
# UHN has no Electrical 'Security' sub and files those sheets under 'Systems'.
# Overridable per deployment via the [SUBDISCIPLINE_FALLBACKS] config section
# (threaded through config as "discipline_subdiscipline_fallbacks").
_ORG_FALLBACK_SUBS_DEFAULT = {
    "security": ("systems",),
    "audio visual": ("systems",),
    "communications": ("systems",),
    "schedules": ("details", "general"),
}
# Active map for the current run; None = use the built-in defaults. Set once
# per classify_row from config (single classification worker per process).
_org_fallback_subs_active: Optional[Dict[str, tuple]] = None


def _fallback_subs_map() -> Dict[str, tuple]:
    if _org_fallback_subs_active is not None:
        return _org_fallback_subs_active
    return _ORG_FALLBACK_SUBS_DEFAULT
_GENERIC_SUBDISCIPLINE_PARENT_HINTS: Dict[str, Tuple[str, str]] = {
    # Common CAD taxonomy terms that are sometimes exported as top-level labels
    # by keyword data, but are usually sub-disciplines in drawing registers.
    "millwork": ("Architectural", "Millwork"),
    "casework": ("Architectural", "Millwork"),
    "furniture": ("Architectural", "Furniture"),
}
_GENERIC_PARENT_WEAK_SUBS = {
    "general",
    "details",
    "sections",
    "demolition",
    "life safety",
    "floor plan",
    "elevations",
    "schematics",
    "services",
}
_PLACEHOLDER_SITE_LABELS = {
    "",
    "none",
    "none assigned",
    "not assigned",
    "n/a",
    "na",
    "nan",
    "null",
    "tbd",
    "unknown",
}
_LOCATION_ONLY_SITE_RE = re.compile(
    r"^\s*[A-Z][A-Za-z .'-]+,\s*[A-Z]{2}(?:\s+[A-Z0-9 -]{3,10})?(?:\s+(?:USA|U\.S\.A\.|US|CANADA|CA))?\s*$",
    re.IGNORECASE,
)
_DRAFTING_STANDARD_NOISE_PATTERNS = (
    r"\bprojection\s+per\s+(?:ASME\s+)?Y14(?:\.\d+)?\b",
    r"\b(?:first|third)\s+angle\s+projection\b",
)
_FOREIGN_REFERENCE_PATTERNS = (
    r"\b(?:refer|see)\s+to\s+(?:the\s+)?(?:architectural|electrical|mechanical|plumbing|structural|civil|site)\s+drawings?\b",
    r"\b(?:refer|see)\s+(?:architectural|electrical|mechanical|plumbing|structural|civil|site)\s+drawings?\b",
    r"\bby\s+(?:architectural|electrical|mechanical|plumbing|structural|civil|site|others)\b",
)

_DEMOLITION_TITLE_PATTERNS = (
    r"\bdemolition\b",
    r"\bdemoution\b",
    r"\bdemoliton\b",
    r"\bdemoltion\b",
    r"\bdemo\b",
)
_ARCHITECTURAL_PREFIX_TITLE_PATTERNS = (
    r"\barchitectural\s+site\s+instruction\b",
    r"\bequipment\s+closet\b",
    r"\bcover\s+(?:page|sheet)\b",
    r"\btitle\s+sheet\b",
    r"\btitle\s*(?:&|and)\s*information\b",
    r"\bproject\s+(?:title|information|description|drawing\s+lists?)\b",
    r"\bdrawing\s+lists?\b",
    r"\bfloor\s+plans?\b",
    r"\bplans?\b",
    r"\bRCP\b",
    r"\bmain\s+floor\s+plans?\b",
    r"\bsecond\s+floor\s+plans?\b",
    r"\bthird\s+floor\s+plans?\b",
    r"\bfourth\s+floor\s+plans?\b",
    r"\boverall\s+floor\s+plans?\b",
    r"\benlarged\b.*\bplans?\b",
    r"\bwashroom\s+plans?\b",
    r"\bfinish\s+plans?\b",
    r"\bwall\s+protection\s+plans?\b",
    r"\bmounting\s+heights?\b",
    r"\binterior\s+plans?\b",
    r"\bplan\s+details?\b",
    r"\btypical\s+details?\b",
    r"\bfoundation\s+details?\b",
    r"\bdrawing\s+references?\b",
    r"\bwall\s+(?:and|&)\s+roof\s+types?\b",
    r"\bassembly\s+types?\b",
    r"\bdoor\s*(?:and|&)\s*frame\s+types?\b",
    r"\bframe\s+types?\b",
    r"\bvinyl\s+wall\s+graphics?\b",
    r"\broof\s+types?\b",
    r"\breference\s+symbols?\b",
    r"\bgeneral\s+notes?\b",
    r"\babbreviations?\b",
    r"\bspecifications?\b",
    r"\barchitectural\s+specifications?\b",
    r"\bbuilding\s+code\b",
    r"\bOBC\b",
    r"\blife\s+safety\b",
    r"\bOBC\s+matrix\b",
    r"\bfire\s+separations?\b",
    r"\broof\s+(?:plans?|details?)\b",
    r"\b(?:interior|exterior)\s+elevations?\b",
    r"\b(?:interior|exterior)\s+eelvations?\b",
    r"\belevations?\b",
    r"\beelvations?\b",
    r"\breflected\s+ceiling\s+plans?\b",
    r"\bceiling\s+demolition\s+plans?\b",
    r"\bceiling\s+plans?\b",
    r"\bsections?\b",
    r"\bdetails?\b",
    r"\bschedules?\b",
    *_DEMOLITION_TITLE_PATTERNS,
)
_STRUCTURAL_PREFIX_TITLE_PATTERNS = (
    r"\bfoundation\b",
    r"\bretaining\s+walls?\b",
    r"\blintels?\b",
    r"\bR\.?\s*C\.?\b",
    r"\breinforced\s+concrete\b",
    r"\bdeck\s+depression\b",
    r"\bslope\s+plans?\b",
    r"\bshear\s*walls?\b",
    r"\bshearwall\b",
    r"\bstair\b",
    r"\belevator\b",
    r"\bbracing\b",
    r"\bcanop(?:y|ies)\b",
    r"\bchimney\s+support\b",
    r"\bgeneral\s+notes?\b",
    r"\bsections?\b",
    r"\belevations?\b",
    r"\bdetails?\b",
)
_FIRE_ALARM_PATTERNS = (
    r"\bfire\s+alarm\b",
    r"\bFA\b",
)
_FIRE_PROTECTION_PATTERNS = (
    r"\bfire\s+protection\b",
    r"\bsprinklers?\b",
    r"\bstandpipe\b",
)
_MECHANICAL_COORDINATION_PATTERNS = (
    r"\bcoordination\s+dwg\b",
    r"\bcoordination\s+drawing\b",
)
_MECHANICAL_COORDINATION_SYSTEM_PATTERNS = (
    r"\bdom(?:estic)?\.?\s+water\b",
    r"\bdomestic\b",
    r"\bsan(?:itary)?\b",
    r"\bstorm\b",
    r"\bmed(?:ical)?\.?\s+gas\b",
    r"\bpropane\s+gas\b",
    r"\bventilation\b",
    r"\bheating\b",
    r"\bpiping\b",
    r"\bplumbing\b",
)
_MECHANICAL_PREFIX_TITLE_PATTERNS = (
    r"\bmechanical\b",
    r"\bspecifications?\b",
    r"\blegends?\b",
    r"\bdrawing\s+lists?\b",
    r"\bschedules?\b",
    r"\bschematics?\b",
    r"\bcontrol\s+schematics?\b",
    r"\bductwork\b",
    r"\bduct\s+work\b",
    r"\bplumbing\b",
    r"\bfire\s+protection\b",
    r"\bair\s+distribution\b",
    r"\bmedical\s+gas(?:es)?\b",
    r"\bmed\.?\s+gas\b",
    r"\bHVAC\b",
    r"\bERV[-\s]?\d*\b",
    r"\bAHU[-\s]?\d*\b",
    r"\bRTU[-\s]?\d*\b",
    r"\bFCU[-\s]?\d*\b",
    r"\bVAV[-\s]?\d*\b",
    r"\bCAV[-\s]?\d*\b",
    r"\bHRV[-\s]?\d*\b",
    r"\bventilation\b",
    r"\bpiping\b",
    *_DEMOLITION_TITLE_PATTERNS,
)
_ELECTRICAL_PREFIX_TITLE_PATTERNS = (
    r"\belectrical\b",
    r"\bspecifications?\b",
    r"\blegends?\b",
    r"\bschedules?\b",
    r"\bfloor\s+plans?\b",
    r"\bplans?\b",
    r"\bpower\b",
    r"\blighting\b",
    r"\bfire\s+alarm\b",
    *_DEMOLITION_TITLE_PATTERNS,
)
_ELECTRICAL_PROTECTION_TITLE_PATTERNS = (
    r"\belectrical\b",
    r"\bpower\b",
    r"\blighting\b",
    r"\bfire\s+alarm\b",
    r"\bCCTV\b",
    r"\bcard\s+access\b",
    r"\bsecurity\b",
    r"\briser\s+diagrams?\b",
)
_ELECTRICAL_PROTECTION_CONTEXT_PATTERNS = (
    r"\bpanels?\b",
    r"\bpanelboards?\b",
    r"\bcircuits?\b",
    r"\bcircuit\s+numbers?\b",
    r"\bconduits?\b",
    r"\bfeeders?\b",
    r"\bbreakers?\b",
    r"\bjunction\s+boxes?\b",
    r"\boutlets?\b",
    r"\breceptacles?\b",
    r"\bwiring\b",
    r"\bwireways?\b",
    r"\bcables?\b",
    r"\bdisconnects?\b",
    r"\btransformers?\b",
    r"\bvoltage\b",
    r"\b\d{2,4}\s*V(?:AC)?\b",
)
_ELECTRICAL_REFERENCE_TITLE_PATTERNS = (
    r"\blegends?\b",
    r"\bspecifications?\b",
    r"\bpanel\s+schedules?\b",
    r"\bdrawing\s+lists?\b",
    r"\bgeneral\s+notes?\b",
)
_ELECTRICAL_VENDOR_CONTEXT_PATTERNS = (
    r"\bswitchboards?\b",
    r"\bbreakers?\b",
    r"\bwiring\b",
    r"\bSPD\b",
    r"\bCUTLER[-\s]?HAMMER\b",
    r"\bEATON\b",
    r"\bkirk\s+interlocks?\b",
    r"\bASCO\b",
    r"\bmetering\b",
    r"\bPLC\b",
    r"\bnameplates?\b",
    r"\bmimic\b",
    r"\bground\s+fault\b",
    r"\bpower\s+source\b",
    r"\bcontrol\s+source\b",
    r"\bvolts?\b",
    r"\bamps?\b",
    r"\bphase\b",
    r"\belectrical\b",
    r"\bpanels?\b",
    r"\btransformers?\b",
)
_ELECTRICAL_VENDOR_PAGE_TITLES = (
    r"^\s*specifications?\s*$",
    r"^\s*layouts?\s*$",
    r"^\s*rear\s+layouts?\s*$",
    r"^\s*side\s+views?\s*$",
    r"\bnameplates?\s+and\s+mimic\b",
    r"\bSPD\s+info\b",
    r"\bkirk\s+interlocks?\b",
    r"\bbreaker\s+data\b",
    r"\bbreaker\s+wiring\b",
    r"\bzone\s+select(?:ive|ion)\s+wiring\b",
    r"\bmetering\s+wiring\b",
)
_LOW_VOLTAGE_COMMUNICATION_PATTERNS = (
    r"\bIT\s*/\s*communications?\b",
    r"\bcommunications?\b",
    r"\btelecom(?:munications?)?\b",
    r"\bnetwork\b",
    r"\bLAN\b",
    r"\bcommunications?\s+closets?\b",
    r"\bdata\s+closets?\b",
    r"\bdata\s+(?:outlets?|cables?|drops?)\b",
    r"\bpatch\s+panels?\b",
    r"\bfib(?:er|re)(?:\s+optic)?\b",
    r"\bethernet\b",
    r"\bintercom\b",
    r"\bnurse\s+call\b",
)
_LOW_VOLTAGE_SECURITY_PATTERNS = (
    r"\baccess\s+control\b",
    r"\bvideo\s+surveillance\b",
    r"\bsurveillance\b",
    r"\bCCTV\b",
    r"\bsecurity\b",
    r"\bpatient\s+wander\b",
    r"\bcard\s+readers?\b",
    r"\bdoor\s+contacts?\b",
    r"\bkeypads?\b",
    r"\bRS[-\s]?485\b",
    r"\brequest\s+to\s+exit\b",
    r"\bREX\b",
)
_LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS = (
    r"\baudio\s*/?\s*visual\b",
    r"\baudiovisual\b",
    r"\bAV\s+systems?\b",
    r"\bsound\s+systems?\b",
    r"\bprojection\b",
    r"\bmicrophones?\b",
)
_ARCHITECTURAL_PREFIX_EXPLICIT_OTHER_TITLE_PATTERNS = (
    r"\bstructural\b",
    r"\bframing\b",
    r"\bfoundation\b",
    r"\belectrical\b",
    r"\bpower\b",
    r"\blighting\b",
    r"\bfire\s+alarm\b",
    *_LOW_VOLTAGE_COMMUNICATION_PATTERNS,
    *_LOW_VOLTAGE_SECURITY_PATTERNS,
    *_LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS,
    r"\bmechanical\b",
    r"\bHVAC\b",
    r"\bplumbing\b",
    r"\bpiping\b",
    r"\bducts?\b",
    r"\bsite\s+plans?\b",
    r"\bcivil\b",
    r"\blandscap(?:e|ing)\b",
)
_LOW_VOLTAGE_STRONG_DOC_PATTERNS = (
    r"^\s*IT[-_\s]?\d",
    r"^\s*SC[-_\s]?\d",
    r"^\s*ED[-_\s]?\d",
)
_STRUCTURAL_STEEL_CONTEXT_PATTERNS = (
    r"\bstructural\b",
    r"\bHSS\b",
    r"\bwide\s+flange\b",
    r"\bW\d+x\d+\b",
    r"\bsteel\b",
    r"\bbeams?\b",
    r"\bcolumns?\b",
    r"\bplates?\b",
    r"\bbase\s+plates?\b",
    r"\banchor\s+bolts?\b",
    r"\bbracing\b",
    r"\bframing\b",
)
_STRONG_MECHANICAL_CONTEXT_PATTERNS = (
    r"\bmechanical\b",
    r"\bmech\b",
    r"\bHVAC\b",
    r"\bAHU[-\s]?\d*\b",
    r"\bRTU[-\s]?\d*\b",
    r"\bFCU[-\s]?\d*\b",
    r"\bVAV[-\s]?\d*\b",
    r"\bCAV[-\s]?\d*\b",
    r"\bHRV[-\s]?\d*\b",
    r"\bERV[-\s]?\d*\b",
    r"\bsupply\s+air\b",
    r"\breturn\s+air\b",
    r"\bexhaust\s+air\b",
    r"\bducts?\b",
    r"\bplenum\b",
    r"\bair\s+handling\b",
    r"\bdampers?\b",
    r"\bdiffusers?\b",
    r"\bfans?\b",
    r"\bEF[-\s]?\d*\b",
    r"\bmechanical\s+space\b",
)
_SITE_TITLE_PATTERNS = (
    r"\bplot\s+plans?\b",
    r"\bsite\s+plans?\b",
    r"\bsite\s+details?\b",
    r"\bcivil\s+plans?\b",
    r"\bplan\s+C[-\s]?\d+\b",
    r"\bexterior\s+CCTV\b",
    r"\bexterior\s+lighting\b",
)

_SITE_PLOT_TITLE_PATTERNS = (
    r"\bplot\s+(?:and\s+roof\s+)?plans?\b",
    r"\bplot\s+plans?\b",
    r"\bsite\s+plans?\b",
    r"\bcivil\s+plans?\b",
    r"\bplan\s+C[-\s]?\d+\b",
)
_SITE_PLOT_EXCLUSION_PATTERNS = (
    r"\belectrical\b",
    r"\bmechanical\b",
    r"\bplumbing\b",
    r"\bHVAC\b",
    r"\bheating\b",
    r"\bpiping\b",
    r"\bstructural\b",
    r"\bframing\b",
    r"\bfoundation\b",
)
_GENERIC_ARCHITECTURAL_NO_OCR_PATTERNS = (
    r"\bfloor\s+plans?\b",
    r"\b(?:basement|ground|first|second|third|fourth|main)\s+floor\b",
    r"\b(?:basement|ground|first|second|third|fourth|main)\s+(?:and\s+)?(?:first\s+)?fl\.?\s+plans?\b",
    r"\b(?:basement|ground|first|second|third|fourth|main)\s+floor\s+plans?\b",
    r"\bclassr(?:oom|'?m)?\b.*\blibrary\b.*\blayouts?\b",
    r"\bclassrooms?\b.*\blayouts?\b",
    r"\blibrary\b.*\blayouts?\b",
    r"\blayouts?\b",
    r"\brenovations?\b",
    r"\bstage\b.*\bdetails?\b",
    r"\broof\s+plans?\b",
    r"\bbuilding\s+code\b",
    r"\bOBC\b",
    r"\blife\s+safety\b",
    r"\bfire\s+separations?\b",
)
_GENERIC_ARCHITECTURAL_EXCLUSION_PATTERNS = (
    r"\belectrical\b",
    r"\bmechanical\b",
    r"\bplumbing\b",
    r"\bHVAC\b",
    r"\bheating\b",
    r"\bpiping\b",
    r"\bstructural\b",
    r"\bframing\b",
    r"\bfoundation\b",
    r"\bretaining\s+walls?\b",
    r"\blintels?\b",
    r"\bR\.?\s*C\.?\b",
    r"\bpower\b",
    r"\blighting\b",
    r"\bfire\s+alarm\b",
    r"\bdemolition\b",
    r"\bsystems?\b",
)
_NO_OCR_PREFIX_REFERENCE_TITLE_PATTERNS = (
    r"\bgeneral\s+notes?\b",
    r"\bspecifications?\b",
    r"\blegends?\b",
    r"\bschedules?\b",
    r"\bsections?\b",
    r"\belevations?\b",
    r"\bdetails?\b",
    r"\bplans?\b",
    r"\blayouts?\b",
    r"\bisometric\b",
    r"\bappendix\b",
)
_DETAIL_SCHEDULE_TITLE_PATTERNS = (
    r"\bdoor\b.*\bschedules?\b",
    r"\bschedules?\b.*\bdoor\b",
    r"\bequipment\s+legend\b",
    r"\bscreen\s+schedule\b",
)
_PATIENT_WANDER_TITLE_PATTERNS = (r"\bpatient\s+wander\b",)
_REFERENCE_DRAWING_NUMBER_RE = re.compile(r"^[Gg]\d*$")
_MECHANICAL_EQUIPMENT_ACRONYM_PATTERNS = (
    r"\bERV[-\s]?\d*\b",
    r"\bHRV[-\s]?\d*\b",
    r"\bAHU[-\s]?\d*\b",
    r"\bRTU[-\s]?\d*\b",
    r"\bFCU[-\s]?\d*\b",
    r"\bVAV[-\s]?\d*\b",
    r"\bCAV[-\s]?\d*\b",
    r"\bMAU[-\s]?\d*\b",
)

_EQUIPMENT_PACKAGE_PREFIXES = frozenset({"PNL", "PXM", "PXCM", "BIM"})
_ENGINEERING_DRAWING_PREFIXES = frozenset(
    {"A", "AD", "AG", "D", "E", "F", "I", "M", "S", "L", "CG", "SP"}
)
_EQUIPMENT_CODE_PATTERNS = (
    r"\bPXCM[_-]?\d+\b",
    r"\bPXCC[_-]?\d+\b",
    r"\bBIM\s*\d+\b",
    r"\b\d{2}[_-]\d{4}p\d{3}\b",
)
_EQUIPMENT_PACKAGE_TITLE_PATTERNS = (
    r"\bair\s+handling\s+units?\b",
    r"\bAHU\b",
    r"\bCAV\s+box\b",
    r"\bVAV\s+box\b",
    r"\bfan\s+coil\b",
    r"\bunit\s+heater\b",
    r"\bhumidifier\b",
    r"\bchilled\s+(?:and|&)\s+condenser\s+water\s+control\b",
    r"\bheating\s+water\s+control\b",
    r"\bsteam\s+control\b",
    r"\bwater\s+differential\s+pressure\b",
    r"\bpressuri[sz]ed\s+room\s+cont(?:r)?ol\b",
    r"\bisolation\s+(?:rm|room)\b",
    r"\bante\s+(?:rm|room)\b",
    r"\blab\s+[A-Z]?\d",
    r"\bmech(?:anical)?\s+(?:rm|room)\s+ventilation\b",
    r"\belec(?:trical)?\s+(?:rm|room)\s+ventilation\b",
    r"\bgenerator\s+(?:rm|room)\s+ventilation\b",
    r"\bexhaust\s+fan\b",
    r"\bgeneral\s+exhaust\b",
    r"\bboiler\s+room\s+ventilation\b",
    r"\bambulance\s+bay\s+ventilation\b",
    r"\bchiller\s+room\s+ventilation\b",
    r"\brefrigerator\s+(?:and|&)\s+freezer\s+monitoring\b",
    r"\bgas\s+cylinder\s+storage\b",
    r"\banesthetic\s+gas\b",
    r"\bautopsy\s+room\s+exhaust\b",
    r"\bflammable\s+storage\b",
    r"\bsmoke\s+zone\b",
    r"\bOR\s+suite\b",
    r"\bpost\s+operative\b",
    r"\burology\b",
    r"\bcontrols?\s+as[-\s]+built\s+maintenance\s+manual\b",
    r"\bsupply\s+fan\b",
    r"\bhot\s+(?:and|&)\s+wet\s+labs?\b",
    r"\bglycol\s+heat\s+recovery\b",
    r"\bkitchen\s+exhaust\s+systems?\b",
    r"\bMRI\s+room\s+HVAC\s+control\b",
    r"\bVFD\s+wiring\b",
    r"\bisolation\s+(?:rm|room)\s+control\s+wiring\b",
    r"\bchemo\s+(?:rm|room)\b",
    r"\bEF[-\s]?\d+\b",
    r"\bproduct\s+planning\s+guide\b",
)
_EQUIPMENT_SECTION_TITLE_PATTERNS = (
    r"\bproduct\s+planning\s+guide\b",
    r"\b(?:spec|subs)\b",
)
_STRONG_EQUIPMENT_PACKAGE_TITLE_PATTERNS = (
    r"\bsupply\s+fan\b",
    r"\bhot\s+(?:and|&)\s+wet\s+labs?\b",
    r"\bglycol\s+heat\s+recovery\b",
    r"\bkitchen\s+exhaust\s+systems?\b",
    r"\bMRI\s+room\s+HVAC\s+control\b",
    r"\bstandard\s+misc\.?\s+(?:and|&)\s+VFD\s+wiring\b",
    r"\bVFD\s+wiring\b",
    r"\bisolation\s+(?:rm|room)\s+control\s+wiring\b",
    r"\bchemo\s+(?:rm|room)\b",
    r"\bEF[-\s]?\d+\b",
)
_NON_EQUIPMENT_PACKAGE_TITLE_PATTERNS = (
    r"\bswitchboards?\b",
    r"\bsingle\s+line\b",
    r"\bone\s+line\b",
    r"\bbreaker\b",
    r"\bpower\s+source\b",
    r"\bground\s+fault\b",
    r"\bmetering\s+wiring\b",
    r"\bPLC\b",
    r"\bpiping\s+layouts?\b",
    r"\bcentral\s+utility\s+plant\b",
    r"\bfloor\s+plans?\b",
)
_LIGHTING_PRODUCT_CORE_PATTERNS = (
    r"\bLED\b",
    r"\blighting\b",
    r"\blight(?:ing)?\s+fixtures?\b",
    r"\bluminaires?\b",
    r"\bdownlights?\b",
    r"\bstrip\s+lights?\b",
    r"\blinear\s+LED\b",
    r"\bchannel\s+fixtures?\b",
    r"\bcove\s+lighting\b",
    r"\baccent\s+lighting\b",
    r"\buplights?\b",
    r"\btrack\s+systems?\b",
)
_LIGHTING_PRODUCT_SPEC_PATTERNS = (
    r"\blumens?\b",
    r"\bdelivered\s+lumens?\b",
    r"\blumen\s+output\b",
    r"\bCCT\b",
    r"\bCRI\b",
    r"\bcandela\b",
    r"\bcandlepower\b",
    r"\bphotometric(?:s| data)?\b",
    r"\bcone\s+of\s+light\b",
    r"\bbeam\s+angle\b",
    r"\bcolor\s+temp(?:erature)?\b",
    r"\bLED\s+pitch\b",
    r"\bwattage\b",
    r"\bpower\s+consumption\b",
    r"\binput\s+power\b",
    r"\bIP(?:20|65|67|68)\b",
)
_LIGHTING_PRODUCT_ELECTRICAL_PATTERNS = (
    r"\bdrivers?\b",
    r"\bpower\s+suppl(?:y|ies)\b",
    r"\bdimming\b",
    r"\bdimmers?\b",
    r"\b0\s*[-–]\s*10\s*V\b",
    r"\bDALI\b",
    r"\bDMX(?:512)?\b",
    r"\bvoltage\b",
    r"\b24\s*VDC\b",
    r"\b120\s*[-–]\s*277\s*V(?:AC)?\b",
    r"\bwiring\s+diagrams?\b",
    r"\bcontrol(?:ler|lers|s)?\b",
)
_LIGHTING_PRODUCT_COMPONENT_PATTERNS = (
    r"\blenses?\b",
    r"\blouvers?\b",
    r"\breflectors?\b",
    r"\bbaffles?\b",
    r"\boptics?\b",
    r"\bhousings?\b",
    r"\bfixture\s+bod(?:y|ies)\b",
    r"\btrims?\b",
    r"\bmounting\s+clips?\b",
    r"\bceiling\s+thickness(?:es)?\b",
    r"\bcutouts?\b",
    r"\bspacers?\b",
)
_PRODUCT_SHEET_MARKER_PATTERNS = (
    r"\boverview\b.*\bspecifications?\b.*\bordering\b",
    r"\bproduct\s+specifications?\b",
    r"\bordering\s+(?:guide|information)\b",
    r"\bperformance(?:\s+data)?\b",
    r"\bdimming\s+compatibility\b",
    r"\bavailable\s+drivers?\b",
    r"\bdrivers?\s*/\s*controllers?\b",
    r"\bwire\s+gauge\s+chart\b",
    r"\baccessories\b",
    r"\bcompatibility\b",
    r"\bproject\s+catalog\b",
    r"\bsample\s+order\s+number\b",
    r"\btypical\s+applications\b",
    r"\bproduct\s+features\b",
    r"\bdownlights?\s*/\s*housings?\b",
    r"\bdownlights?\s+housings?\b",
    r"\blight\s+engine\b",
    r"\btechnical\s+construction\b",
    r"\bpower\s+suppl(?:y|ies)\b",
)
_PLUMBING_FIXTURE_CORE_PATTERNS = (
    r"\bsinks?\b",
    r"\bbar\s+sinks?\b",
    r"\bkitchen\s+sinks?\b",
    r"\bmop\s+sinks?\b",
    r"\bservice\s+sinks?\b",
    r"\blavator(?:y|ies)\b",
    r"\bfaucets?\b",
    r"\bwater\s+closets?\b",
    r"\btoilets?\b",
    r"\burinals?\b",
    r"\bshowers?\b",
    r"\bbathtubs?\b",
    r"\bfloor\s+drains?\b",
    r"\bhub\s+drains?\b",
    r"\btrench\s+drains?\b",
    r"\bdrinking\s+fountains?\b",
    r"\bhose\s+bibbs?\b",
)
_PLUMBING_FIXTURE_SUPPORT_PATTERNS = (
    r"\bfaucet\s+holes?\b",
    r"\bdrain(?:s| hole| outlet)?\b",
    r"\bP[-\s]?traps?\b",
    r"\btailpieces?\b",
    r"\bstrainers?\b",
    r"\btop[-\s]?mount\b",
    r"\bundermount\b",
    r"\bunder[-\s]?mount\b",
    r"\bdeck[-\s]?mount\b",
    r"\bsingle\s+bowl\b",
    r"\bbowls?\b",
    r"\bbase\s+cabinet\s+width\b",
    r"\bfixture\s+holes?\b",
    r"\binstallation\s+hardware\b",
    r"\brough[-\s]?ins?\b",
    r"\bsupply\s+stops?\b",
    r"\bwaste\s+outlets?\b",
)
_REFRIGERATION_CORE_PATTERNS = (
    r"\bwalk[-\s]?in\b",
    r"\bcoolers?\b",
    r"\bfreezers?\b",
    r"\brefrigerat(?:ed|ion|or)\b",
    r"\bevaporators?\b",
    r"\bcondens(?:er|ing)\s+units?\b",
    r"\bBTU\b",
    r"\brefrigerants?\b",
    r"\bR[-\s]?\d{3,4}[A-Z]?\b",
)
_REFRIGERATION_SPEC_PATTERNS = (
    r"\bwalk[-\s]?in\s+specifications?\b",
    r"\bcooler\s+overall\s+size\b",
    r"\bfloor\s+type\b.*\bcooler\b",
    r"\bfoamed\s+in\s+place\b",
    r"\burethane\s+foam\b",
    r"\bgalvalume\b",
    r"\bKASON\b",
    r"\bvolts?\s*:\s*\d",
    r"\bcompressors?\b",
)
_FABRICATION_FRAME_PATTERNS = (
    r"\bfabrication(?:s)?\b",
    r"\bframe\b",
    r"\bframe\s+hardware\b",
    r"\blogo\s+hardware\b",
    r"\bbrackets?\b",
    r"\bmounting\s+brackets?\b",
    r"\bplatforms?\b",
    r"\bdeck\b",
    r"\bhandrails?\b",
    r"\bcam[-\s]?locks?\b",
    r"\bwinches?\b",
    r"\bbackers?\b",
    r"\bhardware\b",
)
_FABRICATION_WEIGHT_PATTERNS = (
    r"\bweight\s+notes?\b",
    r"\bestimated\s+weight\b",
    r"\btotal\s+weight\b",
    r"\bsafety\s+factor\b",
    r"\blbs?\b",
)
_FABRICATION_MATERIAL_PATTERNS = (
    r"\bsteel\s+plates?\b",
    r"\bSTL\s+PLT\b",
    r"\balum(?:inum)?\s+frames?\b",
    r"\balum(?:inum)?\s+edge\b",
    r"\balum(?:inum)?\s+(?:tube|angle|extrusion|ext)\b",
    r"\bsteel\s+tub(?:e|ing)\b",
    r"\bsteel\s+hook\b",
    r"\b(?:sq|rect)\s+\d",
    r"\bply(?:wood)?\b",
    r"\bformica\b",
    r"\bbuilding\s+materials?\b",
)
_MILLWORK_COMPONENT_PATTERNS = (
    r"\bmillwork(?:er)?\b",
    r"\bcasework\b",
    r"\bcabinets?\b",
    r"\bcountertops?\b",
    r"\bstone\s+countertops?\b",
    r"\bsolid\s+surface\b",
    r"\bwood\s+veneers?\b",
    r"\bwood\s+blocking\b",
    r"\bdrink\s+rail\b",
    r"\bbar\s+components?\b",
    r"\bbar\s+wall\b",
    r"\btambour\b",
    r"\bbrass(?:works)?\b",
)
_ARCHITECTURAL_CSI_SPEC_PATTERNS = (
    r"\btechnical\s+specifications?\b",
    r"\bdivision\s+0[2-6]\b",
    r"\bdivision\s+02\s+through\s+06\b",
    r"\bsection\s+0[2-6]\d{4}\b",
    r"\bexisting\s+conditions\b",
    r"\bselective\s+demolition\b",
    r"\bcutting\s+and\s+patching\b",
)
_ARCHITECTURAL_WOODWORK_SPEC_PATTERNS = (
    r"\binterior\s+architectural\s+woodwork\b",
    r"\bsection\s+064023\b",
    r"\b064023\b",
)
_PHOTOMETRIC_PRODUCT_MARKER_PATTERNS = (
    r"\bphotometric\s+data\b",
    r"\bcandlepower\s+distribution\b",
    r"\bzonal\s+lumen\s+summary\b",
    r"\bluminance\b",
    r"\bcone\s+of\s+light\b",
)


def _normalize_confidence(confidence: Dict) -> Dict:
    if not confidence:
        return {}
    clean = {str(k): float(v) for k, v in confidence.items() if k}
    total = float(sum(clean.values()))
    if total <= 0:
        return {}
    normalized = {label: (score / total) * 100.0 for label, score in clean.items()}
    return dict(sorted(normalized.items(), key=lambda item: item[1], reverse=True))


def _primary_signal_text(text: str) -> str:
    stripped = text or ""
    for pattern in _DRAFTING_STANDARD_NOISE_PATTERNS:
        stripped = re.sub(pattern, " ", stripped, flags=re.IGNORECASE)
    for pattern in _FOREIGN_REFERENCE_PATTERNS:
        stripped = re.sub(pattern, " ", stripped, flags=re.IGNORECASE)
    for pattern in _PRIMARY_SHEET_TYPE_PATTERNS:
        stripped = re.sub(pattern, " ", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\bplans?\b", " ", stripped, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", stripped).strip()


def _discipline_text_signals(text: str) -> Dict[str, int]:
    haystack = text or ""
    signals: Dict[str, int] = {}
    for discipline, patterns in _DISCIPLINE_SIGNAL_PATTERNS.items():
        count = 0
        for pattern in patterns:
            count += len(_compiled_regex(pattern).findall(haystack))
        if count:
            signals[discipline] = count
    return signals


def _normalized_label(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip()).casefold()


def _is_generic_subdiscipline_label(value: str) -> bool:
    return _normalized_label(value) in _GENERIC_PARENT_WEAK_SUBS


def _known_primary_disciplines(classifier: DrawingClassifier) -> Set[str]:
    labels: Set[str] = set(_DISCIPLINE_SIGNAL_PATTERNS.keys())
    hierarchy = getattr(classifier, "discipline_hierarchy", {}) or {}
    labels.update(str(label or "").strip() for label in hierarchy.keys() if label)
    return {label for label in labels if _usable_taxonomy_discipline(label)}


def _build_subdiscipline_parent_lookup(
    classifier: DrawingClassifier,
    org_taxonomy,
) -> Dict[str, List[Dict[str, str]]]:
    lookup: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    def add(sub: str, parent: str, canonical_sub: str, source: str) -> None:
        sub_key = _normalized_label(sub)
        parent = str(parent or "").strip()
        canonical_sub = str(canonical_sub or "").strip()
        if (
            not sub_key
            or not parent
            or not canonical_sub
            or sub_key in _PLACEHOLDER_SITE_LABELS
            or sub_key == _normalized_label(parent)
            or _is_generic_subdiscipline_label(canonical_sub)
        ):
            return
        existing = lookup[sub_key]
        if any(_normalized_label(item["parent"]) == _normalized_label(parent) for item in existing):
            return
        existing.append(
            {
                "parent": parent,
                "sub_discipline": canonical_sub,
                "source": source,
            }
        )

    for pair in getattr(org_taxonomy, "raw_pairs", []) or []:
        discipline = str(getattr(pair, "discipline", "") or "").strip()
        sub_discipline = str(getattr(pair, "sub_discipline", "") or "").strip()
        if _usable_taxonomy_discipline(discipline) and _usable_taxonomy_discipline(sub_discipline):
            add(sub_discipline, discipline, sub_discipline, "org_taxonomy")

    hierarchy = getattr(classifier, "discipline_hierarchy", {}) or {}
    for discipline, subs in hierarchy.items():
        if not _usable_taxonomy_discipline(discipline):
            continue
        for sub_discipline in subs or []:
            if _usable_taxonomy_discipline(sub_discipline):
                add(sub_discipline, discipline, sub_discipline, "classifier_taxonomy")

    for key, (parent, canonical_sub) in _GENERIC_SUBDISCIPLINE_PARENT_HINTS.items():
        add(key, parent, canonical_sub, "generic_taxonomy")
        add(canonical_sub, parent, canonical_sub, "generic_taxonomy")

    return dict(lookup)


def _choose_parent_candidate(
    candidates: List[Dict[str, str]],
    *,
    confidence: Dict,
    description: str,
    drawing_number: str,
    ocr_text: str,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> Optional[Dict[str, str]]:
    if not candidates:
        return None
    if len(candidates) == 1:
        return candidates[0]

    expected = (
        _prefix_expected_primary(drawing_number, prefix_to_primary)
        if prefix_signal_enabled
        else ""
    )
    text_signals = _discipline_text_signals(" ".join([description or "", ocr_text or ""]))
    scored: List[Tuple[float, Dict[str, str]]] = []
    for candidate in candidates:
        parent = candidate["parent"]
        score = float(confidence.get(parent, 0.0) or 0.0)
        score += float(text_signals.get(parent, 0) * 18.0)
        if expected and _normalized_label(expected) == _normalized_label(parent):
            score += 35.0
        if candidate.get("source") == "org_taxonomy":
            score += 5.0
        scored.append((score, candidate))

    scored.sort(key=lambda item: item[0], reverse=True)
    if not scored:
        return None
    if len(scored) == 1 or scored[0][0] >= scored[1][0] + 10.0:
        return scored[0][1]
    return None


def _promote_subdiscipline_primary(
    result: Dict,
    *,
    classifier: DrawingClassifier,
    org_taxonomy,
    description: str,
    drawing_number: str,
    ocr_text: str,
    org_valid_disciplines: Set[str],
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> None:
    discipline = str(result.get("discipline", "") or "").strip()
    if not discipline or discipline in {"TBD", "Unknown"}:
        result.setdefault("discipline_taxonomy_correction", "")
        return

    parent_lookup = _build_subdiscipline_parent_lookup(classifier, org_taxonomy)
    candidates = parent_lookup.get(_normalized_label(discipline), [])
    if not candidates:
        result.setdefault("discipline_taxonomy_correction", "")
        return

    known_primaries = {
        _normalized_label(label)
        for label in _known_primary_disciplines(classifier)
    } | {_normalized_label(label) for label in org_valid_disciplines}
    discipline_key = _normalized_label(discipline)
    generic_parent = _GENERIC_SUBDISCIPLINE_PARENT_HINTS.get(discipline_key)
    if discipline_key in known_primaries and not generic_parent:
        result.setdefault("discipline_taxonomy_correction", "")
        return

    selected = _choose_parent_candidate(
        candidates,
        confidence=result.get("confidence", {}) or {},
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_text,
        prefix_signal_enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
    )
    if not selected:
        result.setdefault("discipline_taxonomy_correction", "")
        result["discipline_taxonomy_correction_unresolved"] = (
            "ambiguous_subdiscipline_parent:"
            + discipline
            + "->"
            + ",".join(sorted({item["parent"] for item in candidates}, key=str.casefold))
        )
        return

    parent = selected["parent"]
    promoted_sub = selected["sub_discipline"]
    if _normalized_label(parent) == discipline_key:
        result.setdefault("discipline_taxonomy_correction", "")
        return

    confidence = dict(result.get("confidence", {}) or {})
    original_score = float(confidence.pop(discipline, 0.0) or 0.0)
    if original_score:
        confidence[parent] = max(float(confidence.get(parent, 0.0) or 0.0), original_score)
    elif parent not in confidence:
        confidence[parent] = max(confidence.values(), default=0.0) or 1.0
    result["confidence"] = _normalize_confidence(confidence)

    current_subs = [
        sub
        for sub in _split_subs(result.get("sub_discipline", ""))
        if sub.strip().lower() not in {"", "general", "unknown", "none assigned"}
    ]
    result["discipline"] = parent
    merged_subs = [promoted_sub]
    _append_unique_subs(merged_subs, current_subs)
    result["sub_discipline"] = "; ".join(merged_subs)
    if not str(result.get("discipline_subdiscipline_policy", "") or "").strip():
        result["discipline_subdiscipline_policy"] = "trust_current"
    result["discipline_taxonomy_correction"] = (
        f"{discipline}->{parent}/{promoted_sub} ({selected.get('source', 'taxonomy')})"
    )
    if org_valid_disciplines and all(
        _normalized_label(parent) != _normalized_label(value)
        for value in org_valid_disciplines
    ):
        result["discipline_taxonomy_correction"] += "; parent_not_in_org_taxonomy"
    _logger.debug(
        "Discipline | taxonomy_parent_correction %s",
        result["discipline_taxonomy_correction"],
    )


def _pattern_match_count(text: str, patterns: Sequence[str]) -> int:
    haystack = text or ""
    return sum(len(_compiled_regex(pattern).findall(haystack)) for pattern in patterns)


def _subdiscipline_pattern_hits(text: str) -> List[Tuple[str, str, int]]:
    hits: List[Tuple[str, str, int]] = []
    for sub_discipline, patterns in _SYSTEM_SUBDISCIPLINE_PATTERNS:
        count = _pattern_match_count(text, patterns)
        if count:
            hits.append((sub_discipline, "system", count))
    for sub_discipline, patterns in _SHEET_TYPE_SUBDISCIPLINE_PATTERNS:
        count = _pattern_match_count(text, patterns)
        if count:
            hits.append((sub_discipline, "sheet_type", count))
    return hits


def _site_signal_profile(
    site: str,
    *,
    description: str,
    ocr_text: str,
    ocr_confidence: Dict,
    strict_top: float,
    prefix_expected: str = "",
) -> Dict[str, object]:
    site_value = str(site or "").strip()
    if not site_value:
        return {"include": False, "status": "blank", "signals": "", "subsignals": ""}

    site_key = _normalized_label(site_value)
    if site_key in _PLACEHOLDER_SITE_LABELS:
        return {"include": False, "status": "placeholder", "signals": "", "subsignals": ""}

    site_signals = _discipline_text_signals(site_value)
    site_subsignals = {
        sub: count
        for sub, _kind, count in _subdiscipline_pattern_hits(site_value)
        if sub.strip().lower() != "general"
    }
    has_site_signal = bool(site_signals or site_subsignals)
    if not has_site_signal:
        if _LOCATION_ONLY_SITE_RE.match(site_value) or re.search(r"\b\d{5}(?:-\d{4})?\b", site_value):
            return {
                "include": False,
                "status": "location_only",
                "signals": "",
                "subsignals": "",
            }
        return {
            "include": False,
            "status": "project_metadata_only",
            "signals": "",
            "subsignals": "",
        }

    supporting_text = " ".join([description or "", ocr_text or ""]).strip()
    supporting_signals = _discipline_text_signals(supporting_text)
    supporting_subsignals = {
        sub
        for sub, _kind, count in _subdiscipline_pattern_hits(supporting_text)
        if count and sub.strip().lower() != "general"
    }
    shared_disciplines = {
        disc for disc in site_signals if supporting_signals.get(disc, 0) > 0
    }
    shared_subs = {
        sub for sub in site_subsignals if sub in supporting_subsignals
    }
    prefix_matches = bool(
        prefix_expected
        and any(_normalized_label(prefix_expected) == _normalized_label(disc) for disc in site_signals)
    )

    description_weak = (
        len(str(description or "").split()) <= 3
        or not (_discipline_text_signals(description) or _subdiscipline_pattern_hits(description))
    )
    ocr_top, _ocr_margin = confidence_metrics(ocr_confidence or {})
    ocr_weak = not str(ocr_text or "").strip() or len(str(ocr_text or "")) < 120 or ocr_top < strict_top
    corroborated = bool(shared_disciplines or shared_subs or prefix_matches)

    if corroborated:
        status = "included_corroborated"
        include = True
    elif description_weak and ocr_weak:
        status = "included_weak_source"
        include = True
    else:
        status = "ignored_uncorroborated"
        include = False

    return {
        "include": include,
        "status": status,
        "signals": ", ".join(sorted(site_signals, key=str.casefold)),
        "subsignals": ", ".join(sorted(site_subsignals, key=str.casefold)),
        "shared_disciplines": ", ".join(sorted(shared_disciplines, key=str.casefold)),
        "shared_subdisciplines": ", ".join(sorted(shared_subs, key=str.casefold)),
    }


def _subdiscipline_kind(sub_discipline: str) -> str:
    key = str(sub_discipline or "").strip().lower()
    if key in _SYSTEM_SUBDISCIPLINES:
        return "system"
    if key in _SHEET_TYPE_SUBDISCIPLINES:
        return "sheet_type"
    if key == "general":
        return "general"
    return "system"


def _build_org_sub_lookup(org_taxonomy) -> Dict[str, Dict[str, str]]:
    lookup: Dict[str, Dict[str, str]] = defaultdict(dict)
    for pair in getattr(org_taxonomy, "raw_pairs", []) or []:
        discipline = str(getattr(pair, "discipline", "") or "").strip()
        sub_discipline = str(getattr(pair, "sub_discipline", "") or "").strip()
        if discipline and sub_discipline:
            lookup[discipline.lower()][sub_discipline.lower()] = sub_discipline
    return dict(lookup)


def _canonical_subdiscipline(
    sub_discipline: str,
    discipline: str,
    org_sub_lookup: Dict[str, Dict[str, str]],
) -> str:
    sub = str(sub_discipline or "").strip()
    if not sub:
        return ""
    sub = _SUBDISCIPLINE_ALIASES.get(sub.lower(), sub)
    return org_sub_lookup.get(str(discipline or "").lower(), {}).get(sub.lower(), sub)


def _taxonomy_allows_subdiscipline(
    sub_discipline: str,
    discipline: str,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
) -> bool:
    sub = str(sub_discipline or "").strip()
    if not sub:
        return False
    if not org_valid_disciplines:
        return True
    discipline_key = str(discipline or "").strip().lower()
    valid = org_valid_subs.get(discipline_key)
    if not valid:
        return True
    return sub.lower() in valid


def _classifier_allows_subdiscipline(
    sub_discipline: str,
    discipline: str,
    classifier: DrawingClassifier,
) -> bool:
    sub = str(sub_discipline or "").strip()
    if not sub:
        return False
    if sub.lower() == "general" or _subdiscipline_kind(sub) == "sheet_type":
        return True
    if sub.lower() == "life safety" and str(discipline or "").strip().lower() in {
        "architectural",
        "electrical",
        "mechanical",
    }:
        return True

    hierarchy = getattr(classifier, "discipline_hierarchy", {}) or {}
    discipline_key = str(discipline or "").strip().lower()
    valid_for_discipline = {
        str(value or "").strip().lower()
        for label, values in hierarchy.items()
        if str(label or "").strip().lower() == discipline_key
        for value in (values or [])
    }
    known_anywhere = {
        str(value or "").strip().lower()
        for values in hierarchy.values()
        for value in (values or [])
    }
    sub_key = sub.lower()
    if sub_key in valid_for_discipline:
        return True
    if sub_key in known_anywhere:
        return False
    return True


def _subdiscipline_allowed(
    sub_discipline: str,
    discipline: str,
    classifier: DrawingClassifier,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
) -> bool:
    if not _taxonomy_allows_subdiscipline(
        sub_discipline,
        discipline,
        org_valid_disciplines,
        org_valid_subs,
    ):
        return False

    discipline_key = str(discipline or "").strip().lower()
    has_explicit_org_subs = bool(org_valid_disciplines and org_valid_subs.get(discipline_key))
    if has_explicit_org_subs:
        return True
    return _classifier_allows_subdiscipline(sub_discipline, discipline, classifier)


def _normalize_score_counter(scores: Counter) -> Dict[str, float]:
    clean = Counter({str(k): float(v) for k, v in scores.items() if k and float(v) > 0})
    total = float(sum(clean.values()))
    if total <= 0:
        return {}
    return dict(
        sorted(
            ((label, (score / total) * 100.0) for label, score in clean.items()),
            key=lambda item: item[1],
            reverse=True,
        )
    )


def _add_confidence_priors(
    confidence: Dict,
    labels: Sequence[str],
    *,
    prior_score: float = 1.0,
) -> Dict:
    if not confidence or not labels or prior_score <= 0:
        return confidence
    adjusted = dict(confidence)
    for label in labels:
        label = str(label or "").strip()
        if not label or label.lower() in {"none assigned", "unknown", "tbd"}:
            continue
        adjusted[label] = adjusted.get(label, 0.0) + prior_score
    return _normalize_confidence(adjusted)


def _usable_taxonomy_discipline(value: str) -> bool:
    return str(value or "").strip().lower() not in {
        "",
        "none",
        "none assigned",
        "nan",
        "null",
        "tbd",
        "unknown",
    }


def _prefix_expected_primary(
    drawing_number: str,
    prefix_to_primary: Optional[Dict[str, str]],
) -> str:
    prefix = extract_drawing_prefix(drawing_number or "")
    if not prefix:
        return ""
    effective_map = (
        {str(key).upper(): str(value) for key, value in prefix_to_primary.items()}
        if prefix_to_primary is not None
        else dict(PREFIX_TO_PRIMARY)
    )
    return effective_map.get(prefix, "")


def _apply_soft_discipline_signals(
    confidence: Dict,
    *,
    description: str,
    drawing_number: str,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> Dict:
    adjusted = dict(confidence or {})
    base_total = float(sum(float(v) for v in adjusted.values() if v)) or 1.0
    title_bonus_unit = max(1.5, min(5.0, base_total * 0.35))
    for discipline, count in _discipline_text_signals(description).items():
        adjusted[discipline] = adjusted.get(discipline, 0.0) + min(
            title_bonus_unit * 3.0,
            count * title_bonus_unit,
        )

    if prefix_signal_enabled:
        expected = _prefix_expected_primary(drawing_number, prefix_to_primary)
        if expected and adjusted:
            adjusted[expected] = adjusted.get(expected, 0.0) + max(
                0.75,
                min(2.5, base_total * 0.12),
            )

    return _normalize_confidence(adjusted)


def _top_label(confidence: Dict) -> str:
    return next(iter(confidence.keys())) if confidence else "Unknown"


def _locked_rule_conflict_reason(
    rule_discipline: str,
    *,
    description: str,
    priority_confidence: Dict,
    ocr_confidence: Dict,
    strict_top: float,
    strict_margin: float,
    prio_top: float,
    prio_margin: float,
) -> str:
    if not rule_discipline or rule_discipline in {"Unknown", "TBD"}:
        return ""
    title_signals = _discipline_text_signals(description)
    for discipline, count in sorted(title_signals.items(), key=lambda item: item[1], reverse=True):
        if discipline.lower() != rule_discipline.lower() and count >= 1:
            return f"rule_rejected_title_conflict:{discipline}"

    priority_top_label = _top_label(priority_confidence)
    ptop, pmarg = confidence_metrics(priority_confidence)
    if (
        priority_top_label not in {"Unknown", ""}
        and priority_top_label.lower() != rule_discipline.lower()
        and ptop >= prio_top
        and pmarg >= prio_margin
    ):
        return f"rule_rejected_priority_conflict:{priority_top_label}"

    ocr_top_label = _top_label(ocr_confidence)
    otop, omarg = confidence_metrics(ocr_confidence)
    if (
        ocr_top_label not in {"Unknown", ""}
        and ocr_top_label.lower() != rule_discipline.lower()
        and otop >= strict_top
        and omarg >= max(5.0, strict_margin * 0.75)
    ):
        return f"rule_rejected_ocr_conflict:{ocr_top_label}"

    return ""


def _split_subs(value: str) -> List[str]:
    return [part.strip() for part in str(value or "").split(";") if part.strip()]


def _has_any_pattern(text: str, patterns: Sequence[str]) -> bool:
    haystack = text or ""
    return any(_compiled_regex(pattern).search(haystack) for pattern in patterns)


def _simple_page_or_numeric_drawing_number(drawing_number: str) -> bool:
    value = str(drawing_number or "").strip()
    if not value:
        return True
    if value.lower() in {"none", "none assigned", "nan", "null"}:
        return True
    return bool(_SIMPLE_PAGE_NUMBER_RE.match(value))


def _section_style_drawing_number(drawing_number: str) -> bool:
    value = str(drawing_number or "").strip()
    if not value:
        return False
    return bool(_SECTION_STYLE_DRAWING_NUMBER_RE.match(value))


def _lighting_product_cut_sheet_signal(ocr_text: str) -> str:
    if not str(ocr_text or "").strip():
        return ""

    core_count = _pattern_match_count(ocr_text, _LIGHTING_PRODUCT_CORE_PATTERNS)
    spec_count = _pattern_match_count(ocr_text, _LIGHTING_PRODUCT_SPEC_PATTERNS)
    electrical_count = _pattern_match_count(
        ocr_text,
        _LIGHTING_PRODUCT_ELECTRICAL_PATTERNS,
    )
    component_count = _pattern_match_count(
        ocr_text,
        _LIGHTING_PRODUCT_COMPONENT_PATTERNS,
    )
    product_marker_count = _pattern_match_count(
        ocr_text,
        _PRODUCT_SHEET_MARKER_PATTERNS,
    )
    photometric_count = _pattern_match_count(
        ocr_text,
        _PHOTOMETRIC_PRODUCT_MARKER_PATTERNS,
    )
    if photometric_count >= 2 and spec_count >= 3:
        return "lighting_product_photometric_sheet"
    if product_marker_count <= 0:
        return ""
    if core_count >= 1 and spec_count >= 1 and electrical_count >= 1:
        return "lighting_product_cut_sheet"
    if core_count >= 1 and electrical_count >= 2:
        return "lighting_product_electrical_compatibility_sheet"
    if core_count >= 2 and (spec_count + electrical_count + component_count) >= 3:
        return "lighting_product_cut_sheet"
    if core_count >= 1 and component_count >= 2 and (
        spec_count >= 1 or electrical_count >= 1 or product_marker_count >= 1
    ):
        return "lighting_product_accessory_sheet"
    return ""


def _plumbing_fixture_product_signal(ocr_text: str) -> str:
    if not str(ocr_text or "").strip():
        return ""

    core_count = _pattern_match_count(ocr_text, _PLUMBING_FIXTURE_CORE_PATTERNS)
    support_count = _pattern_match_count(ocr_text, _PLUMBING_FIXTURE_SUPPORT_PATTERNS)
    has_named_fixture = _has_any_pattern(
        ocr_text,
        (
            r"\b(?:bar|kitchen|mop|service)\s+sinks?\b",
            r"\btop[-\s]?/[-\s]?undermount\b",
            r"\bunder[-\s]?mount\s+(?:bar\s+)?sinks?\b",
            r"\bfaucet\s+holes?\b",
            r"\bwater\s+closets?\b",
            r"\bfloor\s+drains?\b",
            r"\burinals?\b",
            r"\blavator(?:y|ies)\b",
        ),
    )
    if has_named_fixture and support_count >= 1:
        return "plumbing_fixture_product"
    if core_count >= 2 and support_count >= 2:
        return "plumbing_fixture_product"
    return ""


def _refrigeration_package_signal(ocr_text: str) -> str:
    if not str(ocr_text or "").strip():
        return ""
    core_count = _pattern_match_count(ocr_text, _REFRIGERATION_CORE_PATTERNS)
    spec_count = _pattern_match_count(ocr_text, _REFRIGERATION_SPEC_PATTERNS)
    if _has_any_pattern(
        ocr_text,
        (
            r"\bwalk[-\s]?in\s+(?:coolers?|freezers?)\b",
            r"\b(?:coolers?|freezers?)\s+overall\s+size\b",
        ),
    ):
        return "walk_in_refrigeration_package"
    if core_count >= 3 and spec_count >= 2:
        return "refrigeration_package"
    if core_count >= 2 and _has_any_pattern(ocr_text, (r"\bBTU\b", r"\brefrigerants?\b", r"\bcompressors?\b")):
        return "refrigeration_mechanical_context"
    return ""


def _fabrication_frame_signal(description: str, site: str, ocr_text: str) -> str:
    text = " ".join(part for part in [description, site, ocr_text] if part).strip()
    if not text:
        return ""
    if _has_any_pattern(text, _ARCHITECTURAL_WOODWORK_SPEC_PATTERNS):
        return ""
    fabrication_count = _pattern_match_count(text, _FABRICATION_FRAME_PATTERNS)
    weight_count = _pattern_match_count(text, _FABRICATION_WEIGHT_PATTERNS)
    material_count = _pattern_match_count(text, _FABRICATION_MATERIAL_PATTERNS)
    photometric_count = _pattern_match_count(text, _PHOTOMETRIC_PRODUCT_MARKER_PATTERNS)
    if photometric_count >= 2:
        return ""
    if weight_count >= 1 and fabrication_count >= 2 and material_count >= 2:
        return "fabrication_weight_frame_context"
    if weight_count >= 2 and material_count >= 2:
        return "fabrication_weight_context"
    if (
        fabrication_count >= 4
        and material_count >= 2
        and _has_any_pattern(text, (r"\bplatforms?\b", r"\bdeck\b", r"\bhandrails?\b"))
    ):
        return "structural_platform_frame_context"
    return ""


def _architectural_millwork_component_signal(
    description: str,
    drawing_number: str,
    ocr_text: str,
    *,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> str:
    text = " ".join(part for part in [description, ocr_text] if part).strip()
    if not text:
        return ""
    millwork_count = _pattern_match_count(text, _MILLWORK_COMPONENT_PATTERNS)
    if millwork_count < 2:
        return ""
    expected = (
        _prefix_expected_primary(drawing_number, prefix_to_primary)
        if prefix_signal_enabled
        else ""
    )
    title_component_context = _has_any_pattern(
        description,
        (
            r"\bbar\s+components?\b",
            r"\binterior\s+elevations?\b",
            r"\bfinish(?:es)?\b",
            r"\bmillwork\b",
            r"\bcasework\b",
            r"\bcabinetry\b",
            r"\bcounters?\b",
        ),
    )
    ocr_component_context = _has_any_pattern(
        ocr_text,
        (
            r"\bprovided\s+by\s+owner,\s*installed\s+by\s+millworker\b",
            r"\bmounted\s+to\s+wood\s+blocking\b",
            r"\bstone\s+countertop\b",
        ),
    )
    architectural_context = title_component_context or ocr_component_context
    if not architectural_context:
        return ""
    if _has_any_pattern(text, (r"\bbar\s+components?\b", r"\bdrink\s+rail\b", r"\bstone\s+countertop\b")):
        return "architectural_bar_millwork_component"
    return "architectural_millwork_component"


def _architectural_csi_spec_signal(
    description: str,
    drawing_number: str,
    ocr_text: str,
    *,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> Tuple[str, str]:
    text = " ".join(part for part in [description, ocr_text] if part).strip()
    if not text:
        return "", ""
    expected = (
        _prefix_expected_primary(drawing_number, prefix_to_primary)
        if prefix_signal_enabled
        else ""
    )
    if str(expected or "").strip().lower() != "architectural":
        return "", ""
    spec_count = _pattern_match_count(text, _ARCHITECTURAL_CSI_SPEC_PATTERNS)
    if spec_count < 2:
        return "", ""
    if _has_any_pattern(text, (r"\bselective\s+demolition\b", r"\bdemolition\s+and\s+removal\b", r"\bsection\s+024119\b")):
        return "architectural_csi_demolition_specification", "Demolition"
    return "architectural_csi_specification", "General"


def _architectural_woodwork_spec_signal(description: str, ocr_text: str) -> Tuple[str, str]:
    text = " ".join(part for part in [description, ocr_text] if part).strip()
    if not text:
        return "", ""
    if not _has_any_pattern(text, _ARCHITECTURAL_WOODWORK_SPEC_PATTERNS):
        return "", ""
    return "architectural_woodwork_specification", "Millwork"


def _generic_project_specification_title(description: str) -> bool:
    title = str(description or "").strip()
    if len(title.split()) <= 2:
        return False
    if not _has_any_pattern(title, (r"\bspecifications?\b", r"\bgeneral\s+information\b")):
        return False
    if _has_any_pattern(
        title,
        (
            r"\belectrical\b",
            r"\blighting\b",
            r"\bLED\b",
            r"\bfixtures?\b",
            r"\bdownlights?\b",
            r"\bproduct\b",
            r"\bcatalog\b",
        ),
    ):
        return False
    return True


def _equipment_package_signal(description: str, drawing_number: str, ocr_text: str = "") -> str:
    title = str(description or "").strip()
    number = str(drawing_number or "").strip()
    combined = " ".join(part for part in [number, title, ocr_text] if part).strip()
    prefix = extract_drawing_prefix(number)

    if not combined:
        return ""

    has_code = _has_any_pattern(combined, _EQUIPMENT_CODE_PATTERNS)
    has_equipment_title = _has_any_pattern(title or combined, _EQUIPMENT_PACKAGE_TITLE_PATTERNS)
    has_strong_equipment_title = _has_any_pattern(
        title or combined,
        _STRONG_EQUIPMENT_PACKAGE_TITLE_PATTERNS,
    )
    has_non_equipment_title = _has_any_pattern(title or combined, _NON_EQUIPMENT_PACKAGE_TITLE_PATTERNS)

    if prefix in _EQUIPMENT_PACKAGE_PREFIXES:
        return f"equipment_package_prefix:{prefix}"

    if has_code and prefix not in _ENGINEERING_DRAWING_PREFIXES:
        return "equipment_package_code"

    if _simple_page_or_numeric_drawing_number(number) and has_strong_equipment_title:
        return "equipment_package_title"

    if (
        _simple_page_or_numeric_drawing_number(number)
        and has_equipment_title
        and not has_non_equipment_title
    ):
        return "equipment_package_title"

    if _section_style_drawing_number(number) and _has_any_pattern(
        title or combined,
        _EQUIPMENT_SECTION_TITLE_PATTERNS,
    ):
        return "equipment_package_section_title"

    return ""


def _mechanical_utility_plant_signal(description: str, drawing_number: str) -> str:
    text = " ".join(part for part in [drawing_number, description] if part).strip()
    if not text:
        return ""
    if _has_any_pattern(
        text,
        (
            r"\bcentral\s+utility\s+plant\b",
            r"\bcooling\s+tower\b",
        ),
    ) or _CUP_PREFIX_RE.search(text):
        return "mechanical_utility_plant_title"
    return ""


def _looks_like_electrical_sheet_number(
    drawing_number: str,
    expected_from_prefix: str = "",
) -> bool:
    expected_key = str(expected_from_prefix or "").strip().lower()
    if expected_key == "electrical":
        return True
    value = str(drawing_number or "").strip()
    if not value:
        return False
    return bool(re.match(r"^E\s*[-_.]?\s*\d", value, flags=re.IGNORECASE))


def _clear_electrical_sheet_signal(
    description: str,
    drawing_number: str,
    ocr_text: str,
    expected_from_prefix: str = "",
) -> str:
    if not _looks_like_electrical_sheet_number(drawing_number, expected_from_prefix):
        return ""

    title = description or ""
    combined = " ".join(part for part in [description, ocr_text] if part).strip()
    title_count = _pattern_match_count(title, _ELECTRICAL_PROTECTION_TITLE_PATTERNS)
    context_count = _pattern_match_count(
        combined,
        _ELECTRICAL_PROTECTION_CONTEXT_PATTERNS,
    )
    if title_count >= 2:
        return "electrical_prefix_title"
    if title_count >= 1 and context_count >= 1:
        return "electrical_prefix_title_context"
    if context_count >= 3:
        return "electrical_prefix_context"
    return ""


def _canonical_label_from_pool(
    candidate_names: Sequence[str],
    labels: Sequence[str],
) -> str:
    by_norm = {
        _normalized_label(label): str(label).strip()
        for label in labels
        if str(label or "").strip()
    }
    for name in candidate_names:
        label = by_norm.get(_normalized_label(name))
        if label:
            return label
    return ""


def _canonical_low_voltage_parent(
    *,
    subdisciplines: Sequence[str],
    classifier: DrawingClassifier,
    org_valid_disciplines: Set[str],
) -> str:
    labels = (
        list(org_valid_disciplines)
        if org_valid_disciplines
        else sorted(_known_primary_disciplines(classifier), key=str.casefold)
    )
    sub_keys = {str(sub or "").strip().lower() for sub in subdisciplines}
    candidate_names: List[str] = []
    if "security" in sub_keys:
        candidate_names.extend(
            [
                "Security",
                "Electronic Safety and Security",
                "Low Voltage",
                "Communications",
                "Electrical",
            ]
        )
    if "audio visual" in sub_keys:
        candidate_names.extend(
            ["Audio Visual", "Audiovisual", "AV", "Low Voltage", "Electrical"]
        )
    if "communications" in sub_keys:
        candidate_names.extend(
            [
                "Communications",
                "Communication",
                "Telecommunications",
                "Telecom",
                "ICT",
                "Information Technology",
                "IT",
                "Technology",
                "Low Voltage",
                "Electrical",
            ]
        )
    candidate_names.append("Electrical")
    parent = _canonical_label_from_pool(candidate_names, labels)
    if parent:
        return parent
    return "" if org_valid_disciplines else "Electrical"


def _strong_mechanical_low_voltage_guard(
    *,
    description: str,
    drawing_number: str,
    ocr_text: str,
    expected_from_prefix: str,
) -> bool:
    if str(expected_from_prefix or "").strip().lower() == "mechanical":
        return True
    title = " ".join(part for part in [drawing_number, description] if part).strip()
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    if (
        _pattern_match_count(title, _LOW_VOLTAGE_COMMUNICATION_PATTERNS)
        + _pattern_match_count(title, _LOW_VOLTAGE_SECURITY_PATTERNS)
        + _pattern_match_count(title, _LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS)
    ) >= 1:
        return False
    if _has_any_pattern(title, _STRONG_MECHANICAL_CONTEXT_PATTERNS):
        return True
    mechanical_hits = _pattern_match_count(
        combined,
        _STRONG_MECHANICAL_CONTEXT_PATTERNS,
    )
    if mechanical_hits < 2:
        return False
    return _has_any_pattern(
        combined,
        (
            r"\bmechanical\b",
            r"\bHVAC\b",
            r"\bAHU[-\s]?\d*\b",
            r"\bsupply\s+air\b",
            r"\breturn\s+air\b",
            r"\bexhaust\s+air\b",
            r"\bducts?\b",
            r"\bair\s+handling\b",
        ),
    )


def _low_voltage_sheet_signal(
    *,
    description: str,
    drawing_number: str,
    ocr_text: str,
    classifier: DrawingClassifier,
    org_valid_disciplines: Set[str],
    expected_from_prefix: str,
) -> Dict[str, str]:
    title = description or ""
    number = drawing_number or ""
    title_text = " ".join(part for part in [number, title] if part).strip()
    ocr = ocr_text or ""
    combined = " ".join(part for part in [title_text, ocr] if part).strip()
    if not combined:
        return {}
    if (
        _has_any_pattern(title, (r"\bcover\s+(?:page|sheet)\b", r"\btitle\s+sheet\b", r"\bwander\s+cover\b"))
        and _has_any_pattern(title_text, _PATIENT_WANDER_TITLE_PATTERNS)
        and not _has_any_pattern(
            title_text,
            (r"\bfloor\s+plans?\b", r"\blayouts?\b", r"\bterminations?\b", r"\bdoors?\b"),
        )
    ):
        return {}
    if (
        _has_any_pattern(title, (r"\bcover\b",))
        and not _has_any_pattern(
            title_text,
            (r"\bfloor\s+plans?\b", r"\blayouts?\b", r"\bterminations?\b", r"\bdoors?\b"),
        )
        and not _has_any_pattern(
            title_text,
            (
                r"\bpower\b",
                r"\blighting\b",
                r"\bfire\s+alarm\b",
                r"\bcommunications?\b",
                r"\bsecurity\b",
            ),
        )
    ):
        return {}
    if _strong_mechanical_low_voltage_guard(
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_text,
        expected_from_prefix=expected_from_prefix,
    ):
        return {}

    title_comm = _pattern_match_count(title_text, _LOW_VOLTAGE_COMMUNICATION_PATTERNS)
    title_sec = _pattern_match_count(title_text, _LOW_VOLTAGE_SECURITY_PATTERNS)
    title_av = _pattern_match_count(title_text, _LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS)
    context_comm = _pattern_match_count(ocr, _LOW_VOLTAGE_COMMUNICATION_PATTERNS)
    context_sec = _pattern_match_count(ocr, _LOW_VOLTAGE_SECURITY_PATTERNS)
    context_av = _pattern_match_count(ocr, _LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS)
    title_hits = title_comm + title_sec + title_av
    context_hits = context_comm + context_sec + context_av
    doc_hint = _has_any_pattern(number, _LOW_VOLTAGE_STRONG_DOC_PATTERNS)

    if not title_hits and _has_any_pattern(
        title_text,
        (
            r"\bpower\b",
            r"\blighting\b",
            r"\bfire\s+alarm\b",
            r"\blife\s+safety\b",
            r"\bpanel(?:board)?s?\b",
            r"\bsingle\s+line\b",
            r"\bone\s+line\b",
        ),
    ):
        return {}

    strong_title = title_hits >= 1
    strong_context = context_hits >= 2 or (doc_hint and context_hits >= 1)
    if not (strong_title or strong_context):
        return {}

    subs: List[str] = []
    if title_hits:
        if title_comm:
            subs.append("Communications")
        if title_sec:
            subs.append("Security")
        if title_av:
            subs.append("Audio Visual")
    else:
        if context_comm:
            subs.append("Communications")
        if context_sec:
            subs.append("Security")
        if context_av:
            subs.append("Audio Visual")
    if not subs:
        return {}

    sheet_source = title_text if strong_title else combined
    if _has_any_pattern(title_text, _PATIENT_WANDER_TITLE_PATTERNS):
        subs = _patient_wander_power_systems_subs()
        if _title_has_demolition(sheet_source):
            _append_unique_subs(subs, ["Demolition"])
    else:
        has_riser_sheet = _has_any_pattern(sheet_source, (r"\briser\s+diagrams?\b", r"\briser\b"))
        if _has_any_pattern(sheet_source, (r"\bfloor\s+plans?\b", r"\bplans?\b", r"\blayouts?\b")):
            subs.append("Floor Plan")
        if has_riser_sheet:
            subs.append("Riser Diagrams")
        if _has_any_pattern(sheet_source, (r"\bschematics?\b", r"\bdiagrams?\b")) and not has_riser_sheet:
            subs.append("Schematics")
        if _has_any_pattern(sheet_source, (r"\bdetails?\b",)):
            subs.append("Details")
        if _title_has_demolition(sheet_source):
            subs.append("Demolition")

    parent = _canonical_low_voltage_parent(
        subdisciplines=subs,
        classifier=classifier,
        org_valid_disciplines=org_valid_disciplines,
    )
    if not parent:
        return {}

    source = "title_override" if strong_title else "full_ocr_context"
    if doc_hint and context_hits and not strong_title:
        reason = "it_prefix_low_voltage_context"
    elif strong_title:
        reason = "low_voltage_system_title"
    else:
        reason = "low_voltage_system_context"

    return {
        "discipline": parent,
        "sub_discipline": "; ".join(dict.fromkeys(subs[:4])),
        "discipline_source": source,
        "discipline_fallback_reason": reason,
    }


def _drawing_prefix_value(drawing_number: str) -> str:
    return extract_drawing_prefix(drawing_number or "")


def _is_reference_drawing_number(drawing_number: str) -> bool:
    value = str(drawing_number or "").strip()
    if not value:
        return True
    lower = value.lower()
    if lower in {"", "-", "none", "none assigned", "nan", "null", "tbd", "unknown"}:
        return True
    return bool(_REFERENCE_DRAWING_NUMBER_RE.fullmatch(value))


def _patient_wander_power_systems_subs() -> List[str]:
    return ["Power", "Systems"]


def _title_mentions_sub_in_description(description: str, sub: str) -> bool:
    title = str(description or "").strip().lower()
    token = str(sub or "").strip().lower()
    if not title or not token:
        return False
    return bool(re.search(rf"\b{re.escape(token)}\b", title))


def _title_has_demolition(text: str) -> bool:
    return _has_any_pattern(text, _DEMOLITION_TITLE_PATTERNS)


def _architectural_title_subdiscipline(description: str, ocr_text: str = "") -> str:
    title = description or ""
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    parts: List[str] = []
    if _has_any_pattern(title, (r"\bcover\s+(?:page|sheet)\b", r"\btitle\s+sheet\b")):
        parts.append("Cover Page")
    if _has_any_pattern(title, (r"\bkey\s+plans?\b",)):
        parts.append("Key Plans")
    if _has_any_pattern(
        title,
        (
            r"\blife\s+safety\b",
            r"\bbuilding\s+code\b",
            r"\bOBC\b",
            r"\bfire\s+separations?\b",
            r"\bfire\s+separation\s+plans?\b",
        ),
    ):
        parts.append("Life Safety")
    if _has_any_pattern(title, (r"\bmounting\s+heights?\b",)):
        parts.append("Details")
    if _has_any_pattern(
        title,
        (
            r"\bgeneral\s+notes?\b",
            r"\babbreviations?\b",
            r"\bspecifications?\b",
            r"\blegends?\b",
        ),
    ) and not parts:
        return "General"
    if _has_any_pattern(title, (r"\breflected\s+ceiling\s+plans?\b", r"\bRCP\b", r"\bceiling\s+demolition\s+plans?\b")):
        parts.append("Reflected Ceiling Plan")
    elif _has_any_pattern(
        title,
        (
            r"\bfloor\s+plans?\b",
            r"\b(?:basement|ground|first|second|third|fourth|main)\s+floor\b",
            r"\boverall\s+floor\s+plans?\b",
            r"\binterior\s+plans?\b",
            r"\bfinish\s+plans?\b",
            r"\bwashroom\s+plans?\b",
            r"\bwall\s+protection\s+plans?\b",
            r"\benlarged\b.*\bplans?\b",
            r"\bplans?\b",
            r"\blayouts?\b",
        ),
    ):
        parts.append("Floor Plan")
    if _has_any_pattern(
        title,
        (
            r"\bwashroom\b",
            r"\bfinish\s+plans?\b",
            r"\bsections?\b.*\bdetails?\b",
            r"\bdetails?\b",
        ),
    ):
        parts.append("Details")
    if _has_any_pattern(title, (r"\bwall\s+protection\s+plans?\b",)) and _has_any_pattern(
        combined,
        (r"\bprotection\b", r"\bguard\b", r"\bsafety\b"),
    ):
        parts.append("Life Safety")
    if _title_has_demolition(title):
        parts.append("Demolition")
    if parts:
        return "; ".join(dict.fromkeys(parts[:3]))
    if _has_any_pattern(title, (r"\bdetails?\b",)):
        return "Details"
    if _has_any_pattern(title, (r"\bsections?\b",)):
        return "Sections"
    if _has_any_pattern(title, (r"\b(?:interior|exterior)?\s*elevations?\b", r"\b(?:interior|exterior)?\s*eelvations?\b")):
        if _has_any_pattern(title, (r"\bexterior\s+elevations?\b", r"\bexterior\s+eelvations?\b")):
            return "Exterior Elevations"
        if _has_any_pattern(title, (r"\binterior\s+elevations?\b", r"\binterior\s+eelvations?\b")):
            return "Interior Elevations"
        return "Elevations"
    if _has_any_pattern(title, _DETAIL_SCHEDULE_TITLE_PATTERNS):
        return "Details"
    return "General"


def _mechanical_title_subdiscipline(description: str, ocr_text: str = "") -> str:
    title = description or ""
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    parts: List[str] = []
    if _has_any_pattern(title, (r"\bschematics?\b", r"\bdiagrams?\b")):
        parts.append("Schematics")
    if _has_any_pattern(title, (r"\bdetails?\b",)):
        parts.append("Details")
    is_reference_sheet = _has_any_pattern(
        title,
        (
            r"\blegends?\b",
            r"\bdrawing\s+lists?\b",
            r"\bschedules?\b",
            r"\bgeneral\s+notes?\b",
            r"\bspecifications?\b",
        ),
    )
    if is_reference_sheet and not _has_any_pattern(
        title,
        (
            r"\bdetails?\b",
            r"\bschematics?\b",
            r"\bfloor\s+plans?\b",
            r"\bplumbing\b",
            r"\bfire\s+protection\b",
            r"\bair\s+distribution\b",
            r"\bmedical\s+gas(?:es)?\b",
            r"\bmed\.?\s+gas\b",
        ),
    ):
        return "General"
    if _has_any_pattern(title, _FIRE_PROTECTION_PATTERNS):
        parts.append("Life Safety")
    if _has_any_pattern(title, (r"\bplumbing\b", r"\bdomestic\s+water\b", r"\bsanitary\b", r"\bstorm\b")):
        parts.append("Plumbing")
    if _has_any_pattern(title, (r"\bair\s+distribution\b", r"\bHVAC\b", r"\bventilation\b", r"\bheating\b", r"\bcooling\b", r"\bducts?\b", r"\bductwork\b", r"\bduct\s+work\b", *_MECHANICAL_EQUIPMENT_ACRONYM_PATTERNS)):
        parts.append("HVAC")
    if _has_any_pattern(title, (r"\bmedical\s+gas(?:es)?\b", r"\bmed\.?\s+gas\b")):
        parts.append("Medical Gases")
    if _has_any_pattern(title, (r"\bpiping\b", r"\bpipe\b")):
        parts.append("Piping")
    if _title_has_demolition(title):
        parts.append("Demolition")
    if not parts and _has_any_pattern(combined, (r"\bmechanical\b", r"\bHVAC\b", r"\bplumbing\b")):
        parts.append("General")
    return "; ".join(dict.fromkeys(parts[:3]))


def _electrical_title_subdiscipline(description: str, ocr_text: str = "") -> str:
    title = description or ""
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    parts: List[str] = []
    reference_title = _has_any_pattern(title, _ELECTRICAL_REFERENCE_TITLE_PATTERNS)
    details_title = _has_any_pattern(title, (r"\bdetails?\b",))
    explicit_system_title = _has_any_pattern(
        title,
        (
            r"\bpower\b",
            r"\blighting\b",
            r"\bfire\s+alarm\b",
            r"\blife\s+safety\b",
            r"\bsystems?\b",
            r"\bcommunications?\b",
            r"\bsecurity\b",
            r"\baccess\s+control\b",
            r"\bvideo\s+surveillance\b",
        ),
    )
    has_single_line_title = _has_any_pattern(title, (r"\bsingle\s+line\b", r"\bone\s+line\b"))
    has_riser_title = _has_any_pattern(title, (r"\briser\s+diagrams?\b", r"\briser\b"))
    if has_single_line_title:
        parts.append("Single Line Diagrams")
    if has_riser_title:
        parts.append("Riser Diagrams")
    if _has_any_pattern(title, (r"\bschematics?\b", r"\bdiagrams?\b")) and not (
        has_single_line_title or has_riser_title
    ):
        parts.append("Schematics")
    if details_title:
        parts.append("Details")
    if reference_title and not parts:
        return "General"
    if details_title and not explicit_system_title:
        return "Details"

    if _has_any_pattern(
        combined,
        (
            r"\blighting\b",
            r"\blight(?:ing)?\s+fixtures?\b",
            r"\bluminaires?\b",
            r"\bpot\s+lights?\b",
            r"\bexit\s+lights?\b",
        ),
    ):
        parts.append("Lighting")
    if _has_any_pattern(
        combined,
        (
            r"\bfire\s+alarm\b",
            r"\balarm\s+(?:speaker|strobe)\b",
            r"\bsmoke\s+detectors?\b",
            r"\bexit\s+lights?\b",
            r"\bemergency\s+(?:lights?|lighting|power)\b",
            r"\blife\s+safety\b",
        ),
    ):
        parts.append("Life Safety")
    if _has_any_pattern(
        combined,
        (
            r"\bpower\b",
            r"\belectrical\b",
            r"\breceptacles?\b",
            r"\bpanels?\b",
            r"\bconduits?\b",
            r"\bwiring\b",
            r"\btransformers?\b",
        ),
    ):
        parts.append("Power")
    if _title_has_demolition(title):
        parts.append("Demolition")
    if _has_any_pattern(
        combined,
        (
            r"\bsystems?\b",
            r"\bdata\s+(?:outlets?|cables?)\b",
            r"\bcommunication\s+devices?\b",
            r"\bsecurity\s+(?:camera|cameras|system)\b",
            r"\boccupancy\s+sensors?\b",
            r"\bx[-\s]?ray\s+in\s+use\b",
            r"\bnurse\s+call\b",
        ),
    ):
        parts.append("Systems")
    if _has_any_pattern(title, (r"\blayout\b", r"\belectrical\s+layout\b")) and (
        "power" in {part.lower() for part in parts}
        or _has_any_pattern(title, (r"\belectrical\b", r"\bpower\b"))
    ):
        parts.append("Systems")
    if not parts:
        parts.append("Power")
    return "; ".join(dict.fromkeys(parts[:4]))


def _structural_title_subdiscipline(description: str) -> str:
    title = description or ""
    parts: List[str] = []
    if _has_any_pattern(title, (r"\bgeneral\s+notes?\b", r"\bspecifications?\b", r"\blegends?\b")):
        return "General"
    if _has_any_pattern(
        title,
        (
            r"\bframing\b",
            r"\bdeck\s+depression\b",
            r"\bslope\s+plans?\b",
            r"\bshear\s*walls?\b",
            r"\bshearwall\b",
            r"\bstair\b",
            r"\belevator\b",
        ),
    ):
        parts.append("Framing")
    if _has_any_pattern(title, (r"\bfoundation\b",)):
        if _has_any_pattern(title, (r"\bsections?\b", r"\bdetails?\b")):
            parts.append("Foundation")
        else:
            parts.append("Framing")
    if _has_any_pattern(title, (r"\bretaining\s+walls?\b", r"\blintels?\b", r"\bR\.?\s*C\.?\b", r"\breinforced\s+concrete\b")):
        parts.append("Details")
    if _has_any_pattern(title, (r"\bsections?\b",)):
        parts.append("Sections")
    if _has_any_pattern(title, (r"\belevations?\b",)):
        parts.append("Elevations")
    if _has_any_pattern(title, (r"\bdetails?\b",)):
        parts.append("Details")
    if not parts:
        parts.append("Framing")
    return "; ".join(dict.fromkeys(parts[:3]))


def _mechanical_coordination_subdiscipline(description: str, ocr_text: str = "") -> str:
    title = description or ""
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    parts: List[str] = []
    title_has_air_system = _has_any_pattern(title, (r"\bventilation\b", r"\bheating\b", r"\bHVAC\b"))
    if title_has_air_system:
        parts.append("HVAC")
        if _has_any_pattern(combined, (r"\bpneumatic\b", r"\bpneum\.?\b", r"\bpneum\.?\s+tub(?:e|ing)s?\b")):
            parts.append("Pneumatic")
    elif _has_any_pattern(title, (r"\bpneumatic\b", r"\bpneum\.?\b")):
        parts.append("Pneumatic")
    if _has_any_pattern(title, (r"\bdom(?:estic)?\.?\s+water\b", r"\bdomestic\b", r"\bsan(?:itary)?\b", r"\bstorm\b", r"\bplumbing\b")):
        parts.extend(["Plumbing", "Piping"])
    if _has_any_pattern(title, (r"\bmed(?:ical)?\.?\s+gas\b", r"\bpropane\s+gas\b", r"\bgas\b", r"\bpiping\b")):
        parts.append("Piping")
    if not parts:
        parts.append("Piping")
    return "; ".join(dict.fromkeys(parts[:3]))


def _site_title_subdiscipline(description: str) -> str:
    title = description or ""
    parts: List[str] = []
    if _has_any_pattern(title, (r"\bsite\s+details?\b",)):
        return "Services; Details"
    if _has_any_pattern(title, (r"\bsite\s+plans?\b", r"\bplot\s+(?:and\s+roof\s+)?plans?\b", r"\bplot\s+plans?\b", r"\bplan\s+C[-\s]?\d+\b")):
        parts.append("Site Plan")
    if _has_any_pattern(
        title,
        (
            r"\bparking\b",
            r"\butility\b",
            r"\bservices?\b",
        ),
    ):
        parts.append("Services")
    if not parts:
        parts.append("Site Plan")
    return "; ".join(dict.fromkeys(parts[:3]))


def _electrical_vendor_package_subdiscipline(description: str) -> str:
    title = description or ""
    if _has_any_pattern(
        title,
        (
            r"\bswitchboard\s+general\s+information\b",
            r"\bswitchboard\s+units?\s+information\b",
            r"\bprice\s+sheet\s+for\s+switchboards?\b",
            r"^\s*switchboards?\s*$",
        ),
    ):
        return "General"
    if _has_any_pattern(title, (r"\bsingle\s+line\b", r"\bone\s+line\b")):
        return "Single Line Diagrams"
    return "Power"


def _title_subdiscipline_for_discipline(
    discipline: str,
    description: str,
    ocr_text: str = "",
) -> str:
    key = str(discipline or "").strip().lower()
    if key == "architectural":
        return _architectural_title_subdiscipline(description, ocr_text)
    if key == "mechanical":
        return _mechanical_title_subdiscipline(description, ocr_text) or "General"
    if key == "electrical":
        return _electrical_title_subdiscipline(description, ocr_text)
    if key == "structural":
        return _structural_title_subdiscipline(description)
    if key == "site":
        return _site_title_subdiscipline(description)
    return "General"


def _architectural_prefix_title_protection_signal(
    *,
    description: str,
    expected_from_prefix: str,
    ocr_text: str,
) -> Tuple[str, str]:
    title = description or ""
    if str(expected_from_prefix or "").strip().lower() != "architectural":
        return "", ""
    if not _has_any_pattern(title, _ARCHITECTURAL_PREFIX_TITLE_PATTERNS):
        return "", ""
    # If the title itself names another discipline, allow the normal downstream
    # disambiguation to decide. OCR-only mentions stay secondary for A-sheets.
    if _has_any_pattern(title, _ARCHITECTURAL_PREFIX_EXPLICIT_OTHER_TITLE_PATTERNS):
        return "", ""
    return "architectural_prefix_title", _architectural_title_subdiscipline(title, ocr_text)


def _structural_detail_context_signal(
    *,
    description: str,
    drawing_number: str,
    ocr_text: str,
    expected_from_prefix: str,
) -> Tuple[str, str]:
    title = description or ""
    number = drawing_number or ""
    prefix = _drawing_prefix_value(number)
    combined = " ".join(part for part in [title, ocr_text] if part).strip()
    if not combined:
        return "", ""
    if _has_any_pattern(
        title,
        (
            r"\belectrical\b",
            r"\bpower\b",
            r"\blighting\b",
            r"\bmechanical\b",
            r"\bHVAC\b",
            r"\bplumbing\b",
            r"\bpiping\b",
            r"\bsite\s+plans?\b",
        ),
    ):
        return "", ""

    title_structural = _has_any_pattern(
        title,
        (
            r"\bstructural\b",
            r"\bframing\b",
            r"\bfoundation\b",
        ),
    )
    generic_detail_title = _has_any_pattern(
        title,
        (
            r"\bsections?\b",
            r"\bdetails?\b",
            r"\bisometric\s+views?\b",
            r"\bframing\b",
        ),
    )
    context_hits = _pattern_match_count(combined, _STRUCTURAL_STEEL_CONTEXT_PATTERNS)
    if title_structural and context_hits >= 1:
        return "structural_title_context", _structural_title_subdiscipline(title)
    if (
        prefix == "E"
        and str(expected_from_prefix or "").strip().lower() != "electrical"
        and generic_detail_title
        and context_hits >= 3
    ):
        return "structural_detail_context", _structural_title_subdiscipline(title)
    return "", ""


def _no_ocr_site_plot_override_allowed(
    prefix: str,
    title: str,
    prefix_to_primary: Optional[Dict[str, str]],
) -> bool:
    if not _has_any_pattern(title, _SITE_PLOT_TITLE_PATTERNS):
        return False
    if _has_any_pattern(title, _SITE_PLOT_EXCLUSION_PATTERNS):
        return False
    if _has_any_pattern(title, (r"^\s*site\s+plans?\s*$",)):
        return True
    if _has_any_pattern(title, (r"\bplot\s+(?:and\s+roof\s+)?plans?\b", r"\bplot\s+plans?\b", r"\bplan\s+C[-\s]?\d+\b")):
        return True
    if _has_any_pattern(title, (r"\bsite\s+plans?\b",)) and _has_any_pattern(
        title,
        (r"\bOBC\b", r"\bmatrix\b", r"\bbuilding\s+section\b"),
    ):
        return True
    if _has_any_pattern(title, (r"\bsite\s+plans?\b",)):
        configured_non_site_prefixes = set()
        effective_map = (
            {str(key).upper(): str(value) for key, value in prefix_to_primary.items()}
            if prefix_to_primary is not None
            else dict(PREFIX_TO_PRIMARY)
        )
        for configured_prefix, discipline in effective_map.items():
            if str(discipline or "").strip().lower() != "site":
                configured_non_site_prefixes.add(configured_prefix)
        return prefix not in configured_non_site_prefixes
    return True


def _title_discipline_override(
    *,
    description: str,
    drawing_number: str,
    ocr_text: str,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> Tuple[str, str, str]:
    title = description or ""
    number = drawing_number or ""
    combined = " ".join(part for part in [number, title, ocr_text] if part).strip()
    prefix = _drawing_prefix_value(number)
    expected_from_prefix = (
        _prefix_expected_primary(number, prefix_to_primary)
        if prefix_signal_enabled
        else ""
    )
    expected_key = str(expected_from_prefix or "").strip().lower()
    no_ocr = not str(ocr_text or "").strip()

    if _has_any_pattern(
        title,
        (
            r"\barchitectural\s+site\s+instruction\b",
            r"\bASI\b",
            r"\bequipment\s+closet\b",
        ),
    ):
        return (
            "Architectural",
            _architectural_title_subdiscipline(title, ocr_text),
            "architectural_site_instruction_title",
        )

    if no_ocr and _is_reference_drawing_number(number):
        if _has_any_pattern(title, (r"\bcover\s+(?:page|sheet)\b", r"\btitle\s+sheet\b", r"\bwander\s+cover\b")):
            return "Architectural", "Cover Page", "no_ocr_reference_sheet_title"
        if _has_any_pattern(title, (r"\bgeneral\s+notes?\b", r"\blegends?\b")):
            return "Architectural", "General", "no_ocr_reference_sheet_title"

    if no_ocr and _has_any_pattern(title, (r"\bwander\s+cover\b", r"\bpatient\s+wander\s+cover\b")):
        return "Architectural", "Cover Page", "no_ocr_cover_sheet_title"

    if no_ocr and _has_any_pattern(title, (r"\bductwork\b", r"\bduct\s+work\b")):
        return (
            "Mechanical",
            _mechanical_title_subdiscipline(title, ocr_text) or "HVAC",
            "no_ocr_ductwork_title",
        )

    if no_ocr and _has_any_pattern(
        title,
        (r"\bcontrol\s+schematics?\b", r"\bschematics?\s*(?:&|and)\s*control\b", r"\bschematics?\s*(?:&|and)\s*diagrams?\b"),
    ):
        return (
            "Mechanical",
            _mechanical_title_subdiscipline(title, ocr_text) or "Schematics",
            "no_ocr_mechanical_schematics_title",
        )

    if no_ocr and _no_ocr_site_plot_override_allowed(prefix, title, prefix_to_primary):
        return "Site", _site_title_subdiscipline(title), "no_ocr_site_plot_title"

    if (
        (
            (prefix in {"F", "FP"} and expected_key == "mechanical")
            or _has_any_pattern(title, _FIRE_PROTECTION_PATTERNS)
        )
        and not _has_any_pattern(title, _FIRE_ALARM_PATTERNS)
    ):
        return "Mechanical", _mechanical_title_subdiscipline(title, ocr_text) or "Life Safety", "fire_protection_title"

    architectural_reason, architectural_sub = _architectural_prefix_title_protection_signal(
        description=title,
        expected_from_prefix=expected_from_prefix,
        ocr_text=ocr_text,
    )
    if architectural_reason:
        return "Architectural", architectural_sub, architectural_reason

    if expected_key == "structural" and _has_any_pattern(title, _STRUCTURAL_PREFIX_TITLE_PATTERNS):
        return "Structural", _structural_title_subdiscipline(title), "structural_prefix_title"

    if expected_key == "mechanical" and _has_any_pattern(title, _MECHANICAL_PREFIX_TITLE_PATTERNS):
        return "Mechanical", _mechanical_title_subdiscipline(title, ocr_text) or "General", "mechanical_prefix_title"

    if expected_key == "mechanical" and _has_any_pattern(
        combined,
        _STRONG_MECHANICAL_CONTEXT_PATTERNS,
    ):
        return (
            "Mechanical",
            _mechanical_title_subdiscipline(title, ocr_text) or "HVAC",
            "mechanical_prefix_context",
        )

    if no_ocr and _has_any_pattern(combined, _MECHANICAL_EQUIPMENT_ACRONYM_PATTERNS):
        return "Mechanical", "HVAC", "no_ocr_mechanical_equipment_acronym"

    if (
        _has_any_pattern(title, _MECHANICAL_COORDINATION_PATTERNS)
        and _has_any_pattern(title, _MECHANICAL_COORDINATION_SYSTEM_PATTERNS)
    ):
        return "Mechanical", _mechanical_coordination_subdiscipline(title, ocr_text), "mechanical_coordination_title"

    if (
        prefix == "E"
        and _has_any_pattern(title, _SITE_TITLE_PATTERNS)
        and not _has_any_pattern(title, _FIRE_ALARM_PATTERNS)
        and not (
            _has_any_pattern(title, (r"\bplot\s+(?:and\s+roof\s+)?plans?\b", r"\bplot\s+plans?\b"))
            and _has_any_pattern(title, (r"\belectrical\b", r"\bpower\b"))
        )
    ):
        return "Site", _site_title_subdiscipline(title), "site_exterior_title"

    if prefix == "E" and _has_any_pattern(title, _ELECTRICAL_PREFIX_TITLE_PATTERNS):
        return "Electrical", _electrical_title_subdiscipline(title, ocr_text), "electrical_prefix_title"

    if no_ocr and expected_from_prefix and _has_any_pattern(
        title,
        _NO_OCR_PREFIX_REFERENCE_TITLE_PATTERNS,
    ):
        return (
            expected_from_prefix,
            _title_subdiscipline_for_discipline(expected_from_prefix, title, ocr_text),
            "no_ocr_prefix_reference_title",
        )

    if (
        _PAGE_OF_RE.match(number)
        and _has_any_pattern(title, _ELECTRICAL_VENDOR_PAGE_TITLES)
        and _has_any_pattern(combined, _ELECTRICAL_VENDOR_CONTEXT_PATTERNS)
    ):
        return "Electrical", _electrical_vendor_package_subdiscipline(title), "electrical_vendor_package_context"

    if no_ocr and _has_any_pattern(title, _GENERIC_ARCHITECTURAL_NO_OCR_PATTERNS) and not _has_any_pattern(
        title,
        _GENERIC_ARCHITECTURAL_EXCLUSION_PATTERNS,
    ):
        return (
            "Architectural",
            _architectural_title_subdiscipline(title, ocr_text),
            "no_ocr_architectural_title",
        )

    return "", "", ""


def _protected_prefix_discipline_reason(
    discipline: str,
    *,
    description: str,
    drawing_number: str,
    prefix_signal_enabled: bool,
    prefix_to_primary: Optional[Dict[str, str]],
) -> str:
    if not prefix_signal_enabled:
        return ""
    expected = _prefix_expected_primary(drawing_number, prefix_to_primary)
    if not expected or str(expected).strip().lower() != str(discipline or "").strip().lower():
        return ""
    expected_key = str(expected).strip().lower()
    architectural_reason, _architectural_sub = _architectural_prefix_title_protection_signal(
        description=description,
        expected_from_prefix=expected,
        ocr_text="",
    )
    if expected_key == "architectural" and architectural_reason:
        return "architectural_prefix_title"
    if (
        expected_key == "mechanical"
        and _has_any_pattern(description, _MECHANICAL_PREFIX_TITLE_PATTERNS)
    ):
        return "mechanical_prefix_title"
    if (
        expected_key == "structural"
        and _has_any_pattern(description, _STRUCTURAL_PREFIX_TITLE_PATTERNS)
    ):
        return "structural_prefix_title"
    return ""


def _append_unique_subs(target: List[str], values: Sequence[str]) -> None:
    seen = {sub.strip().lower() for sub in target if sub.strip()}
    for raw in values:
        sub = str(raw or "").strip()
        if not sub or sub.lower() in seen:
            continue
        target.append(sub)
        seen.add(sub.lower())


def _remove_subs(target: List[str], values: Sequence[str]) -> List[str]:
    blocked = {str(value or "").strip().lower() for value in values}
    return [sub for sub in target if sub.strip().lower() not in blocked]


def _title_has_explicit_controls(text: str) -> bool:
    return _has_any_pattern(
        text,
        (
            r"\bcontrols?\b",
            r"\bcontrol\s+wiring\b",
            r"\bcontrol\s+diagrams?\b",
            r"\bPLC\b",
        ),
    )


def _canonical_allowed_sub(
    sub_discipline: str,
    discipline: str,
    classifier: DrawingClassifier,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
    org_sub_lookup: Dict[str, Dict[str, str]],
) -> str:
    sub = _canonical_subdiscipline(sub_discipline, discipline, org_sub_lookup)
    if _subdiscipline_allowed(
        sub,
        discipline,
        classifier,
        org_valid_disciplines,
        org_valid_subs,
    ):
        return sub

    # Org-name reconciliation before dropping the candidate. Orgs frequently
    # use near-miss names ('Framing' vs 'Framing Plan') or fold specialized
    # low-voltage subs into a generic bucket ('Security' -> 'Systems').
    discipline_key = str(discipline or "").strip().lower()
    org_subs = org_sub_lookup.get(discipline_key, {})
    cand = str(sub or "").strip().lower()
    if org_valid_disciplines and org_subs and cand:
        # 1) Unique prefix match against the org's sub names (min 4 chars).
        if len(cand) >= 4:
            matches = sorted(
                {
                    canonical
                    for low, canonical in org_subs.items()
                    if low != cand and (low.startswith(cand) or cand.startswith(low))
                }
            )
            if len(matches) == 1 and _subdiscipline_allowed(
                matches[0], discipline, classifier, org_valid_disciplines, org_valid_subs
            ):
                return matches[0]
        # 2) Semantic fallback bucket the org actually defines.
        for fallback in _fallback_subs_map().get(cand, ()):
            canonical = org_subs.get(fallback)
            if canonical and _subdiscipline_allowed(
                canonical, discipline, classifier, org_valid_disciplines, org_valid_subs
            ):
                return canonical
    return ""


def _postprocess_subdiscipline_selection(
    *,
    selected: List[str],
    sheet_selected: List[str],
    classifier: DrawingClassifier,
    discipline: str,
    description: str,
    drawing_number: str,
    ocr_text: str,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
    org_sub_lookup: Dict[str, Dict[str, str]],
) -> Tuple[List[str], List[str]]:
    title = description or ""
    number = drawing_number or ""
    signal_text = title or ocr_text or ""
    combined = " ".join(part for part in [number, title, ocr_text] if part).strip()
    primary = str(discipline or "").strip()

    def allowed(sub: str) -> str:
        return _canonical_allowed_sub(
            sub,
            primary,
            classifier,
            org_valid_disciplines,
            org_valid_subs,
            org_sub_lookup,
        )

    def force(values: Sequence[str]) -> None:
        selected.clear()
        for value in values:
            sub = allowed(value)
            if sub:
                _append_unique_subs(selected, [sub])

    def add(values: Sequence[str]) -> None:
        for value in values:
            sub = allowed(value)
            if sub:
                _append_unique_subs(selected, [sub])

    selected = [
        allowed(sub)
        for sub in selected
        if allowed(sub)
    ]
    sheet_selected = [
        allowed(sub)
        for sub in sheet_selected
        if allowed(sub)
    ]
    selected = list(dict.fromkeys(sub for sub in selected if sub))
    sheet_selected = list(dict.fromkeys(sub for sub in sheet_selected if sub))

    electrical_low_voltage_title = primary.lower() == "electrical" and _has_any_pattern(
        signal_text,
        (
            *_LOW_VOLTAGE_COMMUNICATION_PATTERNS,
            *_LOW_VOLTAGE_SECURITY_PATTERNS,
            *_LOW_VOLTAGE_AUDIO_VISUAL_PATTERNS,
        ),
    )
    electrical_reference_title = primary.lower() == "electrical" and _has_any_pattern(
        signal_text,
        _ELECTRICAL_REFERENCE_TITLE_PATTERNS,
    )
    electrical_details_title = primary.lower() == "electrical" and _has_any_pattern(
        signal_text,
        (r"\bdetails?\b",),
    )
    electrical_explicit_broad_system_title = primary.lower() == "electrical" and _has_any_pattern(
        signal_text,
        (
            r"\bpower\b",
            r"\blighting\b",
            r"\bfire\s+alarm\b",
            r"\blife\s+safety\b",
            r"\bsystems?\b",
            r"\bsingle\s+line\b",
            r"\bone\s+line\b",
            r"\briser\b",
        ),
    )

    if primary.lower() == "electrical":
        if _has_any_pattern(
            signal_text,
            (
                r"\bswitchboard\s+general\s+information\b",
                r"\bswitchboard\s+units?\s+information\b",
                r"\bprice\s+sheet\s+for\s+switchboards?\b",
                r"^\s*switchboards?\s*$",
            ),
        ):
            force(["General"])
        elif _has_any_pattern(signal_text, (r"\bsingle\s+line\b", r"\bone\s+line\b")):
            force(["Single Line Diagrams"])
        elif _has_any_pattern(signal_text, (r"\briser\s+diagrams?\b", r"\briser\b")):
            if electrical_low_voltage_title and {
                sub.lower() for sub in selected
            }.intersection({"communications", "security", "audio visual"}):
                add(["Riser Diagrams"])
            else:
                force(["Riser Diagrams"])
        elif _has_any_pattern(
            signal_text,
            (
                r"\bvoice\s*/\s*data\b",
                r"\bvoice\s+data\b",
                r"\bcable\s+tray\b",
                r"\bnurse\s+call\b",
                r"\btelecom\b",
                r"\bcommunications?\s+systems?\b",
            ),
        ):
            add(["Communications"])

        if _has_any_pattern(signal_text, (r"\bfire\s+alarm\b", r"\blife\s+safety\b")):
            add(["Life Safety"])
            if _has_any_pattern(
                signal_text,
                (
                    r"\bcommunications?\b",
                    r"\bsecurity\b",
                    r"\bmiscellaneous\s+communication\b",
                    r"\bnurse\s+call\b",
                ),
            ):
                add(["Communications"])

        if _has_any_pattern(
            signal_text,
            (
                r"\belectrical\b.*\blayouts?\b",
                r"\belectrical\b.*\bdetails?\b",
                r"\bMRI\s+suite\b",
                r"\bCT\s+scan\s+suite\b",
                r"\bOR\s+suites?\b",
                r"\bradiograph(?:y|ic)\b",
                r"\bfluoroscopy\b",
                r"\bcysto\b",
            ),
        ) and not _has_any_pattern(
            signal_text,
            (
                r"\bvoice\s*/\s*data\b",
                r"\bcable\s+tray\b",
                r"\bnurse\s+call\b",
                r"\bfire\s+alarm\b",
                r"\blife\s+safety\b",
                r"\blighting\b",
            ),
        ):
            add(["Power"])
        is_electrical_reference_sheet = electrical_reference_title or _has_any_pattern(
            signal_text,
            (
                r"\belectrical\b.*\blegends?\b",
                r"\belectrical\b.*\bschedules?\b",
                r"\blegends?\b.*\bschedules?\b",
                r"\bdrawing\s+lists?\b",
                r"\bgeneral\s+notes?\b",
            ),
        )
        is_electrical_details_only_sheet = (
            electrical_details_title
            and not electrical_low_voltage_title
            and not electrical_explicit_broad_system_title
            and not _has_any_pattern(
                signal_text,
                (r"\bfloor\s+plans?\b", r"\bplans?\b", r"\blayouts?\b"),
            )
        )
        is_electrical_floor_plan = _has_any_pattern(
            signal_text,
            (r"\belectrical\b", r"\bfloor\s+plans?\b", r"\bplans?\b"),
        )
        if (
            is_electrical_reference_sheet
            and not electrical_low_voltage_title
            and not electrical_explicit_broad_system_title
        ):
            force(["General"])
        elif is_electrical_details_only_sheet:
            force(["Details"])
        elif is_electrical_floor_plan:
            if _has_any_pattern(
                combined,
                (
                    r"\blighting\b",
                    r"\blight(?:ing)?\s+fixtures?\b",
                    r"\bluminaires?\b",
                    r"\bpot\s+lights?\b",
                    r"\bexit\s+lights?\b",
                ),
            ):
                add(["Lighting"])
            if _has_any_pattern(
                combined,
                (
                    r"\bfire\s+alarm\b",
                    r"\balarm\s+(?:speaker|strobe)\b",
                    r"\bsmoke\s+detectors?\b",
                    r"\bexit\s+lights?\b",
                    r"\bemergency\s+(?:lights?|lighting|power)\b",
                    r"\blife\s+safety\b",
                ),
            ):
                add(["Life Safety"])
            if _has_any_pattern(
                combined,
                (
                    r"\bpower\b",
                    r"\belectrical\b",
                    r"\breceptacles?\b",
                    r"\bpanels?\b",
                    r"\bconduits?\b",
                    r"\bwiring\b",
                    r"\btransformers?\b",
                ),
            ):
                add(["Power"])
            if _title_has_demolition(signal_text):
                add(["Demolition"])
            if _has_any_pattern(
                combined,
                (
                    r"\bsystems?\b",
                    r"\bdata\s+(?:outlets?|cables?)\b",
                    r"\bcommunication\s+devices?\b",
                    r"\bsecurity\s+(?:camera|cameras|system)\b",
                    r"\boccupancy\s+sensors?\b",
                    r"\bx[-\s]?ray\s+in\s+use\b",
                    r"\bnurse\s+call\b",
                ),
            ):
                add(["Systems"])

    elif primary.lower() == "mechanical":
        if _has_any_pattern(signal_text, _FIRE_PROTECTION_PATTERNS) and not _has_any_pattern(signal_text, _FIRE_ALARM_PATTERNS):
            fire_parts = ["Life Safety"]
            if _has_any_pattern(signal_text, (r"\bplumbing\b",)):
                fire_parts.append("Plumbing")
            if _title_has_demolition(signal_text):
                fire_parts.append("Demolition")
            force(fire_parts)
        elif _has_any_pattern(
            signal_text,
            (r"\blegends?\b", r"\bdrawing\s+lists?\b", r"\bschedules?\b"),
        ) and not _has_any_pattern(
            signal_text,
            (
                r"\bfloor\s+plans?\b",
                r"\bplumbing\b",
                r"\bfire\s+protection\b",
                r"\bair\s+distribution\b",
                r"\bmedical\s+gas(?:es)?\b",
                r"\bmed\.?\s+gas\b",
            ),
        ):
            force(["General"])
        elif _has_any_pattern(signal_text, (r"\bcoordination\s+dwg\b", r"\bcoordination\s+drawing\b")) and _has_any_pattern(
            signal_text,
            (r"\bdom(?:estic)?\.?\s+water\b", r"\bdomestic\b", r"\bsan(?:itary)?\b", r"\bstorm\b"),
        ):
            force(["Plumbing", "Piping"])
        elif _has_any_pattern(signal_text, (r"\bcoordination\s+dwg\b", r"\bcoordination\s+drawing\b")) and _has_any_pattern(signal_text, (r"\bmedical\s+gas(?:es)?\b", r"\bmed\.?\s+gas\b")):
            force(["Piping"])
        elif _has_any_pattern(signal_text, (r"\bmedical\s+gas(?:es)?\b",)):
            med_parts = ["Medical Gases"]
            if _has_any_pattern(signal_text, (r"\bair\s+distribution\b", r"\bHVAC\b", r"\bventilation\b", r"\bair\b")):
                med_parts.insert(0, "HVAC")
            force(med_parts)
        elif _has_any_pattern(signal_text, (r"\bpneumatic\b", r"\bpneum\.?\b", r"\bpneum\.?\s+tub(?:e|ing)s?\b")):
            if _has_any_pattern(signal_text, (r"\bventilation\b", r"\bHVAC\b", r"\bair\b")):
                add(["HVAC", "Pneumatic"])
            else:
                add(["Pneumatic"])

        if _has_any_pattern(signal_text, (r"\bpiping\b", r"\bpipe\b")):
            add(["Piping"])
        if _has_any_pattern(
            combined,
            (r"\bcentral\s+utility\s+plant\b", r"\bCUP\b", r"\bcooling\s+tower\b"),
        ):
            add(["Piping"])
        if _has_any_pattern(signal_text, (r"\bHVAC\b", r"\bheating\b", r"\bcooling\b", r"\bventilation\b", r"\bair\s+handling\b", r"\bducts?\b")):
            add(["HVAC"])
        if _has_any_pattern(signal_text, (r"\bair\s+distribution\b",)):
            add(["HVAC"])
        if _title_has_demolition(signal_text):
            add(["Demolition"])

    elif primary.lower() == "site":
        if _has_any_pattern(
            signal_text,
            (
                r"\bunderground\s+services?\b",
                r"\bu\s*/\s*g\s+services?\b",
                r"\bsite\s+services?\b",
                r"\butility\b",
                r"\butilities\b",
                r"\bparking\s+control\b",
                r"\bpay\s+on\s+foot\b",
                r"\bpay\s+station\b",
            ),
        ):
            force(["Services"])
        elif _has_any_pattern(
            signal_text,
            (
                r"\bgrading\b",
                r"\bplanting\b",
                r"\blandscap(?:e|ing)\b",
                r"\bcourtyards?\b",
                r"\bhealing\s+gardens?\b",
                r"\bgardens?\b",
            ),
        ):
            force(["Landscaping"])
        if "site plan" in {sub.lower() for sub in selected} and "services" in {sub.lower() for sub in selected}:
            if not _has_any_pattern(signal_text, (r"\bservices?\b", r"\bsite\s+details?\b", r"\butility\b", r"\bparking\b")):
                selected = _remove_subs(selected, ["Services"])

    elif primary.lower() == "architectural":
        if _has_any_pattern(
            title,
            (
                r"^\s*general\s+information\s*$",
                r"^\s*general\s+notes?\s*$",
                r"^\s*specifications?\s*$",
                r"^\s*legends?\s*$",
                r"\bcover\s+sheet\s*[-:]\s*general\s+notes?\b",
                r"\bdrawing\s+conventions?\b",
                r"\bmaterials?\s+legends?\b",
            ),
        ) and not _has_any_pattern(
            title,
            (
                r"\bdemolition\b",
                r"\bdetails?\b",
                r"\bsections?\b",
                r"\belevations?\b",
                r"\bfloor\s+plans?\b",
                r"\bfinish\s+plans?\b",
                r"\breflected\s+ceiling\s+plans?\b",
            ),
        ):
            force(["General"])
        elif _has_any_pattern(
            signal_text,
            (
                r"\bgeneral\s+notes?\b",
                r"\babbreviations?\b",
                r"\bOBC\s+matrix\b",
            ),
        ):
            force(["General"])
        elif _has_any_pattern(signal_text, (r"\bexterior\s+elevations?\b", r"\bexterior\s+eelvations?\b")):
            force(["Exterior Elevations"])
        elif _has_any_pattern(signal_text, (r"\binterior\s+elevations?\b", r"\binterior\s+eelvations?\b")):
            force(["Interior Elevations"])
        elif _has_any_pattern(signal_text, (r"\breflected\s+ceiling\s+plans?\b", r"\bRCP\b", r"\bceiling\s+demolition\s+plans?\b")):
            add(["Reflected Ceiling Plan"])
        elif _has_any_pattern(signal_text, (r"\bfloor\s+plans?\b", r"\bfinish\s+plans?\b", r"\bwashroom\s+plans?\b", r"\bwall\s+protection\s+plans?\b")):
            add(["Floor Plan"])
        if _has_any_pattern(signal_text, (r"\bwashroom\b", r"\bfinish\s+plans?\b", r"\bmounting\s+heights?\b")):
            add(["Details"])
        if _has_any_pattern(signal_text, (r"\bwall\s+protection\s+plans?\b",)):
            add(["Life Safety"])
        if _title_has_demolition(signal_text):
            add(["Demolition"])

    elif primary.lower() == "structural":
        if _has_any_pattern(signal_text, (r"\bfoundation\s+plans?\b", r"\bfoundation\s+deck\b")):
            force(["Framing"])
        if _has_any_pattern(signal_text, (r"\bframing\b",)):
            add(["Framing"])

    title_sheet_additions: List[str] = []
    if _has_any_pattern(signal_text, (r"\bsingle\s+line\b", r"\bone\s+line\b")):
        title_sheet_additions.append("Single Line Diagrams")
    if _has_any_pattern(signal_text, (r"\briser\s+diagrams?\b", r"\briser\b")):
        title_sheet_additions.append("Riser Diagrams")
    if _has_any_pattern(signal_text, (r"\bexterior\s+elevations?\b", r"\bexterior\s+eelvations?\b")):
        title_sheet_additions.append("Exterior Elevations")
    elif _has_any_pattern(signal_text, (r"\binterior\s+elevations?\b", r"\binterior\s+eelvations?\b")):
        title_sheet_additions.append("Interior Elevations")
    elif _has_any_pattern(signal_text, (r"\belevations?\b", r"\beelvations?\b")):
        title_sheet_additions.append("Elevations")
    if _has_any_pattern(signal_text, (r"\bdetails?\b",)):
        title_sheet_additions.append("Details")
    if _has_any_pattern(signal_text, (r"\bsections?\b",)):
        selected_names = {sub.lower() for sub in selected}
        if primary.lower() in {"architectural", "structural"} or "framing" in selected_names:
            title_sheet_additions.append("Sections")
    if _has_any_pattern(signal_text, (r"\bschematics?\b", r"\bdiagrams?\b")):
        if not _has_any_pattern(signal_text, (r"\bsingle\s+line\b", r"\bone\s+line\b", r"\briser\b")):
            title_sheet_additions.append("Schematics")
    if primary.lower() == "mechanical" and _SK_DRAWING_NUMBER_RE.search(
        number
    ) and _has_any_pattern(signal_text, (r"\bpiping\b", r"\bpipe\b")):
        title_sheet_additions.append("Schematics")

    if title_sheet_additions:
        if selected and not all(sub.strip().lower() == "general" for sub in selected):
            add(title_sheet_additions)
        elif primary.lower() in {"architectural", "structural"}:
            add(title_sheet_additions)

    if (
        primary.lower() == "architectural"
        and not _has_any_pattern(signal_text, (r"\bmounting\s+heights?\b",))
        and _has_any_pattern(
        signal_text,
        (
            r"\bgeneral\s+notes?\b",
            r"\babbreviations?\b",
            r"\bOBC\s+matrix\b",
        ),
        )
    ):
        force(["General"])

    selected_lower = {sub.lower() for sub in selected}
    if "medical gases" in selected_lower:
        selected = _remove_subs(selected, ["Gases", "Piping"])
    if {"hvac", "pneumatic"}.issubset({sub.lower() for sub in selected}):
        selected = _remove_subs(selected, ["Services", "Piping"])
    if "hvac" in {sub.lower() for sub in selected} and "piping" in {sub.lower() for sub in selected}:
        explicit_piping_title = _has_any_pattern(
            signal_text,
            (
                r"\bpiping\b",
                r"\bpipe\b",
                r"\bchilled\s+water\b",
                r"\bhot\s+water\b",
                r"\bdom(?:estic)?\.?\s+water\b",
                r"\bsan(?:itary)?\b",
                r"\bstorm\b",
                r"\bmedical\s+gas\b",
                r"\bmed\.?\s+gas\b",
                r"\bsteam\b",
                r"\bcentral\s+utility\s+plant\b",
                r"\bCUP[-\s]",
            ),
        )
        is_mechanical_legend = primary.lower() == "mechanical" and _has_any_pattern(
            signal_text,
            (r"\bsymbol\s+legends?\b", r"\bdrawing\s+lists?\b"),
        )
        if not explicit_piping_title and not is_mechanical_legend:
            selected = _remove_subs(selected, ["Piping"])
        elif explicit_piping_title and not _has_any_pattern(
            signal_text,
            (
                r"\bHVAC\b",
                r"\bventilation\b",
                r"\bheating\b",
                r"\bair\s+handling\b",
                r"\bexhaust\b",
                r"\bsupply\s+air\b",
                r"\breturn\s+air\b",
            ),
        ):
            selected = _remove_subs(selected, ["HVAC"])
    if "communications" in {sub.lower() for sub in selected}:
        selected = _remove_subs(selected, ["Systems"])
    if "communications" in {sub.lower() for sub in selected} and _has_any_pattern(
        signal_text,
        (
            r"\bvoice\s*/\s*data\b",
            r"\bvoice\s+data\b",
            r"\bcable\s+tray\b",
            r"\bnurse\s+call\b",
            r"\bfire\s+alarm\b",
            r"\bmiscellaneous\s+communication\b",
        ),
    ):
        if not _has_any_pattern(
            signal_text,
            (r"\bpower\b", r"\bbreaker\b", r"\bpanel\b", r"\breceptacle\b", r"\bwiring\b"),
        ):
            selected = _remove_subs(selected, ["Power"])
    if primary.lower() == "electrical" and electrical_low_voltage_title:
        selected_names = {sub.lower() for sub in selected}
        patient_wander_title = _has_any_pattern(title, _PATIENT_WANDER_TITLE_PATTERNS)
        if selected_names.intersection({"communications", "security", "audio visual"}) and not patient_wander_title:
            selected = _remove_subs(selected, ["Systems"])
            if not _has_any_pattern(
                signal_text,
                (r"\bpower\b", r"\breceptacles?\b", r"\bpanels?\b", r"\bpanel\s+schedules?\b"),
            ):
                selected = _remove_subs(selected, ["Power"])
            if not _has_any_pattern(
                signal_text,
                (r"\blighting\b", r"\blight(?:ing)?\s+fixtures?\b", r"\bluminaires?\b"),
            ):
                selected = _remove_subs(selected, ["Lighting"])
            if not _has_any_pattern(
                signal_text,
                (r"\blife\s+safety\b", r"\bfire\s+alarm\b", r"\bemergency\b"),
            ):
                selected = _remove_subs(selected, ["Life Safety"])
    if {"power", "controls"}.issubset({sub.lower() for sub in selected}) and not _title_has_explicit_controls(signal_text):
        selected = _remove_subs(selected, ["Controls"])
    if {"framing", "foundation"}.issubset({sub.lower() for sub in selected}):
        if not _has_any_pattern(signal_text, (r"\bfoundation\s+details?\b", r"\bfooting\s+details?\b")):
            selected = _remove_subs(selected, ["Foundation"])
    if "exterior elevations" in {sub.lower() for sub in selected}:
        selected = _remove_subs(selected, ["Elevations"])
    if "interior elevations" in {sub.lower() for sub in selected}:
        selected = _remove_subs(selected, ["Elevations"])
    if (
        "interior elevations" in {sub.lower() for sub in selected}
        and _has_any_pattern(title, (r"\binterior\s+elevations?\b",))
        and not _has_any_pattern(title, (r"\bexterior\s+elevations?\b",))
    ):
        elevations = allowed("Elevations")
        if elevations:
            selected = [
                elevations if sub.strip().lower() == "interior elevations" else sub
                for sub in selected
            ]
            selected = list(dict.fromkeys(sub for sub in selected if sub))
    if (
        set(s.lower() for s in selected) <= {"general"}
        and _has_any_pattern(title, _DETAIL_SCHEDULE_TITLE_PATTERNS)
    ):
        details = allowed("Details")
        if details:
            selected = [details]
    # Generic rescue: when only "General" survived all per-discipline title-based
    # checks, re-examine the OCR text alone to find a more accurate sub-discipline.
    # Passing just `ocr_text` (not the combined title+OCR) avoids triggering
    # title-specific early-return logic (e.g. reference-sheet detection) that
    # was designed for short title strings, not OCR body text.
    # Applies to all disciplines via the shared dispatcher.
    # Skipped when the title itself identifies a reference/schedule/legend sheet:
    # for those drawings "General" is intentional, not a fallback.
    _rescue_blocked_title_patterns = (
        r"\bspecifications?\b",
        r"\blegends?\b",
        r"\bschedules?\b",
        r"\bgeneral\s+notes?\b",
        r"\bdrawing\s+lists?\b",
    )
    if (
        set(s.lower() for s in selected) <= {"general"}
        and ocr_text
        and not _has_any_pattern(title, _rescue_blocked_title_patterns)
    ):
        rescue_sub = _title_subdiscipline_for_discipline(primary, ocr_text)
        for raw in _split_subs(rescue_sub):
            sub = allowed(raw)
            if sub and sub.lower() not in {"general", "unknown", "none assigned"}:
                _append_unique_subs(selected, [sub])

    if any(sub.strip().lower() != "general" for sub in selected):
        selected = _remove_subs(selected, ["General"])
    if primary.lower() == "mechanical" and _has_any_pattern(
        signal_text,
        (r"\bsymbol\s+legends?\b", r"\bdrawing\s+lists?\b"),
    ) and {"hvac", "piping", "controls"}.issubset({sub.lower() for sub in selected}):
        selected = _remove_subs(selected, ["Controls"])
    if primary.lower() == "mechanical" and _has_any_pattern(
        signal_text,
        (r"\bsymbol\s+legends?\b", r"\bdrawing\s+lists?\b"),
    ):
        moved_sheet_types = [
            sub for sub in selected if sub.lower() in {"schematics", "details"}
        ]
        if moved_sheet_types:
            selected = _remove_subs(selected, moved_sheet_types)
            _append_unique_subs(sheet_selected, moved_sheet_types[:2])
    if primary.lower() in {"site", "structural"} and "floor plan" in {sub.lower() for sub in selected}:
        selected = _remove_subs(selected, ["Floor Plan"])
        _append_unique_subs(sheet_selected, ["Floor Plan"])
    if primary.lower() == "electrical" and "power" in {sub.lower() for sub in selected}:
        moved_sheet_types = [
            sub for sub in selected if sub.lower() in {"details", "floor plan"}
        ]
        if moved_sheet_types:
            selected = _remove_subs(selected, moved_sheet_types)
            _append_unique_subs(sheet_selected, moved_sheet_types[:2])
        if "controls" in {sub.lower() for sub in selected} and _has_any_pattern(
            signal_text,
            (r"\bcontrol\s+source\b", r"\bcontrol\s+power\s+source\b"),
        ):
            selected = _remove_subs(selected, ["Controls"])
    if primary.lower() == "site" and "services" in {sub.lower() for sub in selected}:
        if "details" in {sub.lower() for sub in selected} and not _has_any_pattern(
            signal_text,
            (r"\bsite\s+details?\b",),
        ):
            selected = _remove_subs(selected, ["Details"])
            _append_unique_subs(sheet_selected, ["Details"])

    preferred_order = {
        "Communications": 10,
        "Security": 10,
        "Audio Visual": 10,
        "Life Safety": 20,
        "Medical Gases": 10,
        "HVAC": 10,
        "Piping": 20,
        "Plumbing": 20,
        "Pneumatic": 30,
        "Power": 10,
        "Lighting": 10,
        "Systems": 30,
        "Demolition": 35,
        "Framing": 10,
        "Landscaping": 10,
        "Services": 10,
        "Floor Plan": 45,
        "Reflected Ceiling Plan": 45,
        "Single Line Diagrams": 40,
        "Riser Diagrams": 40,
        "Schematics": 50,
        "Details": 60,
        "Sections": 60,
        "Exterior Elevations": 40,
        "Interior Elevations": 40,
        "Elevations": 45,
    }
    selected = list(dict.fromkeys(sub for sub in selected if sub))
    original_pos = {sub: idx for idx, sub in enumerate(selected)}
    selected.sort(key=lambda sub: (preferred_order.get(sub, 35), original_pos.get(sub, 0)))
    sheet_selected = [
        sub for sub in sheet_selected if sub.lower() not in {x.lower() for x in selected}
    ]
    max_selected = 4 if primary.lower() == "electrical" else 3
    return selected[:max_selected], sheet_selected[:2]


def _add_ranked_sub_scores(
    scores: Counter,
    sources: Dict[str, Set[str]],
    sub_confidence: Dict[str, float],
    source: str,
    weight: float,
    *,
    min_pct: float = 1.0,
) -> None:
    for sub_discipline, pct in sub_confidence.items():
        pct = float(pct or 0.0)
        if pct < min_pct:
            continue
        sub = _SUBDISCIPLINE_ALIASES.get(str(sub_discipline).strip().lower(), str(sub_discipline).strip())
        scores[sub] += pct * weight
        sources[sub].add(source)


def _select_scored_subdisciplines(
    scores: Counter,
    threshold_pct: float,
    *,
    max_count: int = 2,
    close_margin_pct: float = 18.0,
) -> List[str]:
    confidence = _normalize_score_counter(scores)
    if not confidence:
        return []

    ordered = list(confidence.items())
    top_label, top_pct = ordered[0]
    specifics = [(sub, pct) for sub, pct in ordered if sub.strip().lower() != "general"]
    if specifics:
        top_specific, top_specific_pct = specifics[0]
        if top_label.strip().lower() == "general" and top_specific_pct < max(
            threshold_pct,
            top_pct - 10.0,
        ):
            return [top_label] if top_pct >= threshold_pct else []
        ordered = specifics

    if not ordered or ordered[0][1] < threshold_pct:
        return []

    selected = [ordered[0][0]]
    reference_pct = ordered[0][1]
    for sub_discipline, pct in ordered[1:]:
        if len(selected) >= max_count:
            break
        if pct >= reference_pct - close_margin_pct:
            selected.append(sub_discipline)
    return selected


def _valid_general_subdiscipline(
    discipline: str,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
) -> bool:
    return _taxonomy_allows_subdiscipline(
        "General",
        discipline,
        org_valid_disciplines,
        org_valid_subs,
    )


def _ocr_conclusive_subdisciplines(
    *,
    classifier: DrawingClassifier,
    discipline: str,
    ocr_text: str,
    threshold_pct: float,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
    org_sub_lookup: Dict[str, Dict[str, str]],
) -> List[str]:
    """
    OCR-only fallback for blank/General sub-discipline results.
    It only returns non-General sub-disciplines when OCR makes them clearly
    stronger than General and other candidates for the already-selected discipline.
    """
    if not ocr_text:
        return []

    rank_conf = _rank_subdisciplines_for_discipline(ocr_text, classifier, discipline)
    if not rank_conf:
        return []

    scores: Counter = Counter()
    for raw_sub, pct in rank_conf.items():
        sub = _canonical_subdiscipline(raw_sub, discipline, org_sub_lookup)
        if _subdiscipline_allowed(
            sub,
            discipline,
            classifier,
            org_valid_disciplines,
            org_valid_subs,
        ):
            scores[sub] += float(pct or 0.0)

    if not scores:
        return []

    # Pattern hits can reinforce OCR ranking, but avoid letting a few incidental
    # mentions override a strong General score.
    for raw_sub, _kind, count in _subdiscipline_pattern_hits(ocr_text):
        sub = _canonical_subdiscipline(raw_sub, discipline, org_sub_lookup)
        if not _subdiscipline_allowed(
            sub,
            discipline,
            classifier,
            org_valid_disciplines,
            org_valid_subs,
        ):
            continue
        if sub in scores or count >= 5:
            scores[sub] += min(20.0, count * 2.0)

    confidence = _normalize_score_counter(scores)
    ordered = list(confidence.items())
    if not ordered:
        return []

    top_sub, top_pct = ordered[0]
    if top_sub.strip().lower() == "general":
        return []

    second_pct = float(ordered[1][1]) if len(ordered) > 1 else 0.0
    margin = float(top_pct) - second_pct
    min_top = max(float(threshold_pct), 30.0)
    if top_pct < min_top:
        return []
    if margin < 10.0 and top_pct < 55.0:
        return []

    selected = [top_sub]
    for sub, pct in ordered[1:]:
        if len(selected) >= 3:
            break
        if sub.strip().lower() == "general":
            continue
        if pct >= max(float(threshold_pct), top_pct - 12.0):
            selected.append(sub)
    return selected


def _cap_ocr_only_subs(
    selected: List[str],
    description: str,
    sources_map: Dict[str, Set[str]],
    max_n: Optional[int],
) -> List[str]:
    """
    Keep at most ``max_n`` sub-disciplines that nothing but OCR supports.

    Anchored subs — named by the title (pattern hit), backed by
    title/priority evidence in ``sources_map``, or "General" — always stay.
    Generic OCR vocabulary (power, systems, fire alarm ...) appears on almost
    every sheet, so unanchored subs beyond the cap are dropped
    (highest-scoring first are kept; ``selected`` is score-ordered).
    Applies only when at least one anchored sub exists, so rows classified
    purely from OCR keep their subs. ``max_n`` None or negative disables.
    """
    if max_n is None or max_n < 0 or not selected:
        return selected
    title_hit_names = {
        str(hit_sub).strip().lower()
        for hit_sub, _kind, _count in _subdiscipline_pattern_hits(description or "")
    }

    def _is_anchored(sub: str) -> bool:
        low = sub.lower()
        if low == "general" or low in title_hit_names:
            return True
        if _title_mentions_sub_in_description(description, sub):
            return True
        evidence = sources_map.get(sub, set())
        return bool(evidence & {"title_hint", "priority_rank"})

    anchored = [sub for sub in selected if _is_anchored(sub)]
    if not anchored:
        return selected
    unanchored = [sub for sub in selected if sub not in anchored]
    if len(unanchored) <= max_n:
        return selected
    keep = set(unanchored[:max_n])
    dropped = [sub for sub in unanchored if sub not in keep]
    _logger.debug(
        "Discipline | ocr_only_subs_capped dropped=%r max=%d", dropped, max_n
    )
    return [sub for sub in selected if _is_anchored(sub) or sub in keep]


def _resolve_subdisciplines(
    *,
    classifier: DrawingClassifier,
    current: str,
    discipline: str,
    description: str,
    drawing_number: str,
    priority_text: str,
    ocr_text: str,
    threshold_pct: float,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
    org_sub_lookup: Dict[str, Dict[str, str]],
    subdiscipline_policy: str = "",
    ocr_only_subs_max: Optional[int] = None,
) -> Dict[str, str]:
    if not discipline or discipline in {"TBD", "Unknown"}:
        return {
            "sub_discipline": "",
            "candidate_scores": "",
            "sheet_type_candidates": "",
            "unresolved_reason": "",
            "filtered_invalid_subdisciplines": "",
        }
    if subdiscipline_policy == "equipment_package_blank":
        return {
            "sub_discipline": "",
            "candidate_scores": "",
            "sheet_type_candidates": "",
            "unresolved_reason": "",
            "filtered_invalid_subdisciplines": "",
        }
    if subdiscipline_policy == "trust_current":
        trusted: List[str] = []
        filtered_invalid: Set[str] = set()
        for raw_sub in _split_subs(current):
            if not raw_sub or raw_sub.lower() in {"unknown", "none assigned"}:
                continue
            sub = _canonical_allowed_sub(
                raw_sub,
                discipline,
                classifier,
                org_valid_disciplines,
                org_valid_subs,
                org_sub_lookup,
            )
            if sub:
                trusted.append(sub)
            elif raw_sub.lower() != "general":
                filtered_invalid.add(
                    _canonical_subdiscipline(raw_sub, discipline, org_sub_lookup)
                )

        selected, sheet_selected = _postprocess_subdiscipline_selection(
            selected=list(dict.fromkeys(trusted)),
            sheet_selected=[],
            classifier=classifier,
            discipline=discipline,
            description=description,
            drawing_number=drawing_number,
            ocr_text=ocr_text,
            org_valid_disciplines=org_valid_disciplines,
            org_valid_subs=org_valid_subs,
            org_sub_lookup=org_sub_lookup,
        )
        selected = _cap_ocr_only_subs(selected, description, {}, ocr_only_subs_max)
        return {
            "sub_discipline": "; ".join(selected),
            "candidate_scores": (
                "trusted_current:" + "; ".join(selected) if selected else ""
            ),
            "sheet_type_candidates": "; ".join(sheet_selected),
            "unresolved_reason": "",
            "filtered_invalid_subdisciplines": "; ".join(
                sorted(filtered_invalid, key=str.casefold)
            ),
        }

    scores: Counter = Counter()
    sources: Dict[str, Set[str]] = defaultdict(set)
    title_text = (description or "").strip()
    combined_text = " ".join(x for x in [description, ocr_text] if x).strip()
    for idx, sub_discipline in enumerate(_split_subs(current)):
        if not sub_discipline or sub_discipline.lower() in {"unknown", "none assigned"}:
            continue
        sub = _SUBDISCIPLINE_ALIASES.get(sub_discipline.strip().lower(), sub_discipline.strip())
        title_support = any(
            hit_sub.lower() == sub.lower()
            for hit_sub, _kind, _count in _subdiscipline_pattern_hits(title_text)
        )
        if sub.strip().lower() == "general":
            base = 30.0
        else:
            base = 50.0 if title_support else 18.0
        scores[sub] += max(10.0, base - (idx * 5.0))
        sources[sub].add("current")

    title_rank_text = advanced_clean_ocr_text(description) if description else ""
    if title_rank_text:
        _add_ranked_sub_scores(
            scores,
            sources,
            _rank_subdisciplines_for_discipline(title_rank_text, classifier, discipline),
            "priority_rank",
            0.65,
        )
    if ocr_text:
        _add_ranked_sub_scores(
            scores,
            sources,
            _rank_subdisciplines_for_discipline(ocr_text, classifier, discipline),
            "ocr_rank",
            1.0,
        )

    for sub_discipline, _kind, count in _subdiscipline_pattern_hits(title_text):
        scores[sub_discipline] += min(80.0, count * 28.0)
        sources[sub_discipline].add("title_hint")
    for sub_discipline, _kind, count in _subdiscipline_pattern_hits(combined_text):
        scores[sub_discipline] += min(120.0, count * 5.0)
        sources[sub_discipline].add("ocr_hint")

    valid_scores: Counter = Counter()
    valid_sources: Dict[str, Set[str]] = defaultdict(set)
    sheet_scores: Counter = Counter()
    unresolved: Set[str] = set()
    unresolved_title: Set[str] = set()
    filtered_invalid: Set[str] = set()
    for raw_sub, score in scores.items():
        sub = _canonical_allowed_sub(
            raw_sub,
            discipline,
            classifier,
            org_valid_disciplines,
            org_valid_subs,
            org_sub_lookup,
        )
        if sub:
            valid_scores[sub] += score
            valid_sources[sub].update(sources.get(raw_sub, set()))
            if _subdiscipline_kind(sub) == "sheet_type":
                sheet_scores[sub] += score
            continue
        sub = _canonical_subdiscipline(raw_sub, discipline, org_sub_lookup)

        source_names = sources.get(raw_sub, set())
        if (
            raw_sub.strip().lower() != "general"
            and "title_hint" in source_names
        ):
            unresolved.add(raw_sub)
            unresolved_title.add(raw_sub)
        elif raw_sub.strip().lower() != "general" and "ocr_hint" in source_names:
            filtered_invalid.add(raw_sub)
        elif raw_sub.strip().lower() != "general":
            filtered_invalid.add(raw_sub)

    system_scores = Counter(
        {
            sub: score
            for sub, score in valid_scores.items()
            if _subdiscipline_kind(sub) == "system"
        }
    )
    all_conf = _normalize_score_counter(valid_scores)
    general_pct = next(
        (pct for sub, pct in all_conf.items() if sub.strip().lower() == "general"),
        0.0,
    )
    if system_scores and general_pct:
        best_system_pct = max(
            (
                pct
                for sub, pct in all_conf.items()
                if sub in system_scores
            ),
            default=0.0,
        )
        if best_system_pct < max(threshold_pct, general_pct - 10.0):
            system_scores = Counter()

    if system_scores:
        selected = _select_scored_subdisciplines(
            system_scores,
            threshold_pct,
            max_count=3,
            close_margin_pct=25.0,
        )
    else:
        selected = _select_scored_subdisciplines(
            valid_scores,
            threshold_pct,
            max_count=3,
            close_margin_pct=25.0,
        )

    sheet_selected = _select_scored_subdisciplines(
        sheet_scores,
        max(8.0, threshold_pct * 0.5),
        max_count=2,
        close_margin_pct=25.0,
    )
    if selected:
        sheet_selected = [
            sub for sub in sheet_selected if sub.lower() not in {x.lower() for x in selected}
        ]
    if unresolved_title and selected:
        selected_is_sheet_only = all(
            _subdiscipline_kind(sub) == "sheet_type" for sub in selected
        )
        selected_has_title_support = any(
            "title_hint" in valid_sources.get(sub, set()) for sub in selected
        )
        if selected_is_sheet_only and not selected_has_title_support:
            selected = []
            sheet_selected = []

    selected_is_blank_or_general = (
        not selected
        or all(sub.strip().lower() == "general" for sub in selected)
    )
    if selected_is_blank_or_general:
        ocr_selected = _ocr_conclusive_subdisciplines(
            classifier=classifier,
            discipline=discipline,
            ocr_text=ocr_text,
            threshold_pct=threshold_pct,
            org_valid_disciplines=org_valid_disciplines,
            org_valid_subs=org_valid_subs,
            org_sub_lookup=org_sub_lookup,
        )
        if ocr_selected:
            selected = ocr_selected
            sheet_selected = [
                sub
                for sub in sheet_selected
                if sub.lower() not in {x.lower() for x in selected}
            ]
        elif not selected and _valid_general_subdiscipline(
            discipline,
            org_valid_disciplines,
            org_valid_subs,
        ):
            selected = ["General"]

    selected, sheet_selected = _postprocess_subdiscipline_selection(
        selected=selected,
        sheet_selected=sheet_selected,
        classifier=classifier,
        discipline=discipline,
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_text,
        org_valid_disciplines=org_valid_disciplines,
        org_valid_subs=org_valid_subs,
        org_sub_lookup=org_sub_lookup,
    )
    selected = _cap_ocr_only_subs(
        selected, description, valid_sources, ocr_only_subs_max
    )

    unresolved_reason = ""
    if unresolved and not selected:
        unresolved_reason = "subdiscipline_not_in_org_taxonomy:" + "; ".join(
            sorted(unresolved, key=str.casefold)
        )

    return {
        "sub_discipline": "; ".join(selected),
        "candidate_scores": _summarize_scores(
            _normalize_score_counter(valid_scores),
            limit=5,
        ),
        "sheet_type_candidates": "; ".join(sheet_selected),
        "unresolved_reason": unresolved_reason,
        "filtered_invalid_subdisciplines": "; ".join(
            sorted(filtered_invalid, key=str.casefold)
        ),
    }


def _secondary_discipline_evidence(
    primary: str,
    confidence: Dict,
    description: str,
) -> Dict[str, str]:
    candidates: list[str] = []
    score_parts: list[str] = []
    reason_parts: list[str] = []
    title_signals = _discipline_text_signals(description)
    for discipline, _ in sorted(title_signals.items(), key=lambda item: item[1], reverse=True):
        if discipline.lower() != str(primary).lower() and discipline not in candidates:
            candidates.append(discipline)
            reason_parts.append(f"title_signal:{discipline}")

    ordered = sorted(confidence.items(), key=lambda item: item[1], reverse=True)
    top_score = float(ordered[0][1]) if ordered else 0.0
    for discipline, score in ordered[1:]:
        score = float(score or 0.0)
        if discipline.lower() == str(primary).lower():
            continue
        if score >= 20.0 and (top_score - score) <= 22.0 and discipline not in candidates:
            candidates.append(discipline)
            reason_parts.append(f"confidence_close:{discipline}")
        if discipline in candidates:
            score_parts.append(f"{discipline}={score:.1f}%")

    return {
        "candidates": "; ".join(candidates[:3]),
        "candidate_scores": "; ".join(score_parts[:3]),
        "mixed_evidence": bool(candidates),
        "mixed_reason": "; ".join(reason_parts[:3]),
    }


def _secondary_subdiscipline_evidence(
    *,
    classifier: DrawingClassifier,
    primary: str,
    secondary_candidates: str,
    description: str,
    ocr_text: str,
    threshold_pct: float,
    org_valid_disciplines: Set[str],
    org_valid_subs: Dict,
    org_sub_lookup: Dict[str, Dict[str, str]],
) -> str:
    text = " ".join(part for part in [description, ocr_text] if part).strip()
    if not text or not secondary_candidates:
        return ""

    parts: List[str] = []
    for candidate in _split_subs(secondary_candidates):
        if not candidate or candidate.strip().lower() == str(primary or "").strip().lower():
            continue

        scores: Counter = Counter()
        title_text = advanced_clean_ocr_text(description)
        ocr_rank_text = advanced_clean_ocr_text(ocr_text)
        _add_ranked_sub_scores(
            scores,
            defaultdict(set),
            _rank_subdisciplines_for_discipline(title_text, classifier, candidate),
            "secondary_rank",
            1.0,
            min_pct=3.0,
        )
        if ocr_rank_text:
            _add_ranked_sub_scores(
                scores,
                defaultdict(set),
                _rank_subdisciplines_for_discipline(ocr_rank_text, classifier, candidate),
                "secondary_ocr_rank",
                0.2,
                min_pct=8.0,
            )
        for raw_sub, _kind, count in _subdiscipline_pattern_hits(description):
            sub = _canonical_subdiscipline(raw_sub, candidate, org_sub_lookup)
            if _subdiscipline_allowed(
                sub,
                candidate,
                classifier,
                org_valid_disciplines,
                org_valid_subs,
            ):
                scores[sub] += min(80.0, count * 25.0)
        for raw_sub, _kind, count in _subdiscipline_pattern_hits(ocr_text):
            sub = _canonical_subdiscipline(raw_sub, candidate, org_sub_lookup)
            if _subdiscipline_allowed(
                sub,
                candidate,
                classifier,
                org_valid_disciplines,
                org_valid_subs,
            ):
                scores[sub] += min(20.0, count * 2.0)

        valid_scores = Counter(
            {
                sub: score
                for sub, score in scores.items()
                if _subdiscipline_allowed(
                    sub,
                    candidate,
                    classifier,
                    org_valid_disciplines,
                    org_valid_subs,
                )
                and _subdiscipline_kind(sub) == "system"
            }
        )
        selected = _select_scored_subdisciplines(
            valid_scores,
            max(10.0, threshold_pct * 0.5),
            max_count=2,
            close_margin_pct=25.0,
        )
        selected_lower = {sub.lower() for sub in selected}
        if "piping" in selected_lower and "gases" in selected_lower:
            if not _has_any_pattern(description, (r"\bgas(?:es)?\b", r"\bhelium\b", r"\bnitrogen\b")):
                selected = _remove_subs(selected, ["Gases"])
        if selected:
            parts.append(f"{candidate}:{'; '.join(selected)}")

    return " | ".join(parts[:3])


def _log_final_result(result: Dict, stage: str) -> None:
    _logger.debug(
        "Discipline | final stage=%s discipline=%s sub=%s discipline_candidates=%s sub_candidates=%s sheet_type=%s secondary=%s secondary_subs=%s source=%s fallback=%s taxonomy_correction=%s site_signal=%s confidence=%s review=%s review_reason=%s rule_review=%s rule_reason=%s rule_rejected=%s",
        stage,
        result.get("discipline", ""),
        result.get("sub_discipline", ""),
        result.get("discipline_candidate_scores", ""),
        result.get("discipline_subdiscipline_candidate_scores", ""),
        result.get("discipline_sheet_type_candidates", ""),
        result.get("discipline_secondary_candidates", ""),
        result.get("discipline_secondary_subdiscipline_candidates", ""),
        result.get("discipline_source", ""),
        result.get("discipline_fallback_reason", ""),
        result.get("discipline_taxonomy_correction", ""),
        result.get("discipline_site_signal_status", ""),
        _summarize_scores(result.get("confidence", {})),
        result.get("discipline_needs_review", ""),
        result.get("discipline_review_reason", ""),
        result.get("rule_needs_review", ""),
        result.get("rule_reason", ""),
        result.get("discipline_rule_rejected_reason", ""),
    )


def build_default_config() -> Dict:
    return {
        "use_locked_discipline_rules": 1,
        "discipline_priority_include_site": 1,
        "discipline_threshold_pct": 35.0,
        "discipline_margin_threshold_pct": 10.0,
        "discipline_priority_min_top_confidence_pct": 35.0,
        "discipline_priority_min_margin_pct": 10.0,
        "sub_discipline_threshold_pct": 20.0,
        "discipline_site_description_late_weight": 0.25,
        "discipline_late_merge_ocr_min_top_pct": 0.0,
        "discipline_no_ocr_priority_last_resort": 1,
        "discipline_ocr_min_informative_ratio": 0.0,
        "discipline_ocr_only_subs_max": 0,
        "discipline_tbd_tie_break_secondary": 1,
        "discipline_priority_classify_top_confidence_pct": None,
        "discipline_priority_classify_margin_pct": None,
        "discipline_strip_title_block_noise_from_ocr": 1,
        "discipline_strip_row_metadata_from_ocr": 1,
        "discipline_row_metadata_min_chars": 12,
        "discipline_metadata_strip_values": None,
        "discipline_locked_rule_require_prefix_match": 1,
        "discipline_locked_rule_ocr_veto": 1,
        "discipline_ocr_veto_min_top_pct": None,
        "discipline_ocr_veto_min_margin_pct": None,
        "discipline_prefix_e_ambiguous_policy": "allow_locked",
        "discipline_enable_best_effort": 0,
        "discipline_tbd_max_top_pct": 20.0,
        "discipline_best_effort_min_top_pct": 25.0,
        "discipline_best_effort_min_margin_pct": 5.0,
    }


def classify_row(
    classifier: DrawingClassifier,
    site: str = "",
    description: str = "",
    drawing_number: str = "",
    ocr_text: str = "",
    config: Dict = None,
    rules_spec: Dict = None,
    discipline_metadata_strip_values: Optional[Sequence[str]] = None,
    org_taxonomy=None,  # OrgTaxonomyContext | None
    prefix_signal_enabled: bool = True,
    prefix_to_primary: Optional[Dict[str, str]] = None,   # DRAWING_PREFIX_MAPPINGS
    prefix_hints: Optional[Dict[str, str]] = None,        # optional hints from DRAWING_PREFIX_MAPPINGS
    audit_context: Optional[Dict] = None,
) -> Dict:
    cfg = build_default_config()
    if config:
        cfg.update(config)

    site = safe_text(site)
    description = safe_text(description)
    drawing_number = safe_text(drawing_number)
    ocr_text = safe_text(ocr_text)
    audit_context = audit_context or {}

    # Low-information OCR guard: dimension-soup OCR (mostly measurements and
    # part codes) misleads both discipline and sub-discipline selection.
    # When enabled and the ratio of real words falls below the floor, treat
    # the OCR as absent — title/description/prefix signals drive the row and
    # the no-OCR priority last resort applies.
    _min_info_ratio = float(
        cfg.get("discipline_ocr_min_informative_ratio", 0.0) or 0.0
    )
    if _min_info_ratio > 0 and ocr_text:
        _info_ratio = ocr_informative_ratio(ocr_text)
        if _info_ratio < _min_info_ratio:
            _logger.debug(
                "Discipline | ocr_low_info ratio=%.3f min=%.3f — treating OCR as absent",
                _info_ratio,
                _min_info_ratio,
            )
            ocr_text = ""

    # Org taxonomy boost parameters — derived once, used at each confidence call site
    _org_valid = frozenset(
        discipline
        for discipline in getattr(org_taxonomy, "valid_disciplines", frozenset())
        if _usable_taxonomy_discipline(discipline)
    )
    _org_valid_subs: dict = getattr(org_taxonomy, "valid_sub_disciplines", {})
    _org_sub_lookup = _build_org_sub_lookup(org_taxonomy)
    _boost_factor = float(cfg.get("org_taxonomy_boost_factor", 1.15))

    def _boost(confidence: Dict) -> Dict:
        if not _org_valid:
            return _normalize_confidence(confidence)
        from .discipline_late_merge import _apply_org_taxonomy_boost
        return _apply_org_taxonomy_boost(
            _normalize_confidence(confidence),
            _org_valid,
            _boost_factor,
        )

    def _filter_subs(sub_conf: Dict, discipline: str) -> Dict:
        """Keep only org-valid sub-disciplines when taxonomy is available."""
        if not _org_valid:
            return _normalize_confidence(sub_conf)
        valid = _org_valid_subs.get(discipline.lower())
        if not valid:
            return _normalize_confidence(sub_conf)
        boosted = {
            k: v * (_boost_factor if k.lower() in valid else 1.0)
            for k, v in sub_conf.items()
            if k.lower() in valid
        }
        return _normalize_confidence(boosted)

    def _org_thresholds(discipline: str, top_thresh: float, margin_thresh: float):
        """
        When the predicted discipline is in the org taxonomy, relax the admission
        thresholds proportionally to the boost factor.  Rationale: if confidence
        scores were boosted by boost_factor for org disciplines, the equivalent
        original-space threshold is threshold / boost_factor.
        Only applies when org_taxonomy is set and boost_factor > 1.
        """
        if _org_valid and _boost_factor > 1.0 and discipline in _org_valid:
            return top_thresh, margin_thresh
        return top_thresh, margin_thresh

    def _priority_confidence_for(text: str) -> Dict:
        primary_text = _primary_signal_text(text)
        base = classifier.discipline_score_counter_for_confidence(primary_text)
        softened = _apply_soft_discipline_signals(
            base,
            description=description,
            drawing_number=drawing_number,
            prefix_signal_enabled=prefix_signal_enabled,
            prefix_to_primary=prefix_to_primary,
        )
        softened = _add_confidence_priors(
            softened,
            sorted(_org_valid, key=str.casefold),
            prior_score=1.0,
        )
        return _boost(softened)

    priority_text_clean = ""
    ocr_for_discipline = ""
    rule_rejected_reason = ""
    no_confidence_stages: Set[str] = set()

    def _log_no_confidence(stage: str, text: str) -> None:
        if stage in no_confidence_stages:
            return
        no_confidence_stages.add(stage)
        if not str(text or "").strip():
            return
        _logger.warning(
            "Discipline | no_confidence stage=%s row=%s uid=%r drawing=%r description=%r text_len=%d text_sample=%r",
            stage,
            audit_context.get("row_number", ""),
            audit_context.get("uid", ""),
            _short_text(drawing_number, 80),
            _short_text(description, 140),
            len(text or ""),
            _short_text(text, 220),
        )

    def _ocr_confidence_for(text: str) -> Dict:
        primary_text = _primary_signal_text(text)
        base = classifier.discipline_score_counter_for_confidence(primary_text)
        if not base:
            _log_no_confidence("ocr", primary_text)
        return _boost(base)

    def _finalize_result(result: Dict, stage: str) -> Dict:
        result["confidence"] = _normalize_confidence(result.get("confidence", {}))
        result.setdefault("discipline_taxonomy_correction", "")
        result.setdefault("discipline_taxonomy_correction_unresolved", "")
        # TBD tie-break: an exact top-score tie (margin 0) means the row had
        # real evidence that split evenly. Promote the tied candidate backed
        # by title signals instead of returning TBD; the tie_break_secondary
        # fallback reason keeps the row flagged for review below.
        _tie_break_on = bool(
            int(cfg.get("discipline_tbd_tie_break_secondary", 1) or 0)
        )
        if _tie_break_on and str(result.get("discipline", "")) == "TBD":
            _conf = result.get("confidence", {}) or {}
            _top, _margin = confidence_metrics(_conf)
            if _conf and _top > 0 and _margin == 0.0:
                _promo = _secondary_discipline_evidence("TBD", _conf, description)
                _promoted = (_promo["candidates"].split(";")[0] or "").strip()
                if _promoted and float(_conf.get(_promoted, 0.0)) >= _top - 1e-6:
                    _logger.debug(
                        "Discipline | tbd_tie_break promoted=%s top=%.1f%%",
                        _promoted,
                        _top,
                    )
                    result["discipline"] = _promoted
                    result["discipline_fallback_reason"] = "tie_break_secondary"
        _promote_subdiscipline_primary(
            result,
            classifier=classifier,
            org_taxonomy=org_taxonomy,
            description=description,
            drawing_number=drawing_number,
            ocr_text=ocr_for_discipline,
            org_valid_disciplines=_org_valid,
            prefix_signal_enabled=prefix_signal_enabled,
            prefix_to_primary=prefix_to_primary,
        )
        discipline = result.get("discipline", "")
        if discipline and discipline not in {"TBD", "Unknown"}:
            sub_resolution = _resolve_subdisciplines(
                classifier=classifier,
                current=result.get("sub_discipline", ""),
                discipline=discipline,
                description=description,
                drawing_number=drawing_number,
                priority_text=priority_text_clean,
                ocr_text=ocr_for_discipline,
                threshold_pct=sub_discipline_threshold_pct,
                org_valid_disciplines=_org_valid,
                org_valid_subs=_org_valid_subs,
                org_sub_lookup=_org_sub_lookup,
                subdiscipline_policy=str(result.get("discipline_subdiscipline_policy", "") or ""),
                ocr_only_subs_max=_ocr_only_subs_max,
            )
            result["sub_discipline"] = sub_resolution["sub_discipline"]
            result["discipline_subdiscipline_candidate_scores"] = sub_resolution[
                "candidate_scores"
            ]
            result["discipline_sheet_type_candidates"] = sub_resolution[
                "sheet_type_candidates"
            ]
            result["discipline_subdiscipline_unresolved_reason"] = sub_resolution[
                "unresolved_reason"
            ]
            result["discipline_filtered_invalid_subdisciplines"] = sub_resolution[
                "filtered_invalid_subdisciplines"
            ]
        else:
            result["discipline_subdiscipline_candidate_scores"] = ""
            result["discipline_sheet_type_candidates"] = ""
            result["discipline_subdiscipline_unresolved_reason"] = ""
            result["discipline_filtered_invalid_subdisciplines"] = ""

        result["discipline_candidate_scores"] = _summarize_scores(
            result.get("confidence", {}),
            limit=5,
        )
        secondary = _secondary_discipline_evidence(
            discipline,
            result.get("confidence", {}),
            description,
        )
        result["discipline_secondary_candidates"] = secondary["candidates"]
        result["discipline_secondary_candidate_scores"] = secondary["candidate_scores"]
        result["discipline_secondary_subdiscipline_candidates"] = (
            _secondary_subdiscipline_evidence(
                classifier=classifier,
                primary=discipline,
                secondary_candidates=secondary["candidates"],
                description=description,
                ocr_text=ocr_for_discipline,
                threshold_pct=sub_discipline_threshold_pct,
                org_valid_disciplines=_org_valid,
                org_valid_subs=_org_valid_subs,
                org_sub_lookup=_org_sub_lookup,
            )
        )
        result["discipline_mixed_evidence"] = secondary["mixed_evidence"]
        result["discipline_mixed_reason"] = secondary["mixed_reason"]
        result["discipline_rule_rejected_reason"] = result.get(
            "rule_rejected_reason",
            rule_rejected_reason,
        )
        result["discipline_site_signal_status"] = str(
            site_signal_profile.get("status", "") or ""
        )
        result["discipline_site_signal_disciplines"] = str(
            site_signal_profile.get("signals", "") or ""
        )
        result["discipline_site_signal_subdisciplines"] = str(
            site_signal_profile.get("subsignals", "") or ""
        )

        top_score, margin_score = confidence_metrics(result.get("confidence", {}))
        review_reasons: List[str] = []
        if discipline in {"", "TBD", "Unknown"}:
            review_reasons.append("discipline_unresolved")
        if top_score and top_score < strict_top:
            review_reasons.append("top_confidence_below_threshold")
        if margin_score and margin_score < strict_margin:
            review_reasons.append("confidence_margin_below_threshold")
        if result.get("discipline_subdiscipline_unresolved_reason"):
            review_reasons.append(result["discipline_subdiscipline_unresolved_reason"])
        if result.get("discipline_taxonomy_correction_unresolved"):
            review_reasons.append(result["discipline_taxonomy_correction_unresolved"])
        if result.get("discipline_mixed_evidence"):
            review_reasons.append("mixed_discipline_evidence")
        fallback_reason = str(result.get("discipline_fallback_reason", "") or "")
        if "best_effort" in fallback_reason:
            review_reasons.append(fallback_reason)
        if fallback_reason in {"tie_break_secondary", "no_ocr_priority_last_resort"}:
            review_reasons.append(fallback_reason)
        if fallback_reason == "equipment_package_section_title":
            review_reasons.append(fallback_reason)

        result["discipline_needs_review"] = bool(review_reasons)
        result["discipline_review_reason"] = "; ".join(dict.fromkeys(review_reasons))
        _log_final_result(result, stage)
        return result

    strict_top = float(cfg["discipline_threshold_pct"])
    strict_margin = float(cfg["discipline_margin_threshold_pct"])
    best_effort_on = int(cfg.get("discipline_enable_best_effort", 0) or 0) == 1
    tbd_max_top = float(cfg.get("discipline_tbd_max_top_pct", 20.0) or 20.0)
    be_min_top = float(cfg.get("discipline_best_effort_min_top_pct", 25.0) or 25.0)
    be_min_margin = float(cfg.get("discipline_best_effort_min_margin_pct", 5.0) or 5.0)
    sub_discipline_threshold_pct = float(
        cfg.get("sub_discipline_threshold_pct", 20.0) or 20.0
    )
    try:
        _ocr_only_subs_max = int(cfg.get("discipline_ocr_only_subs_max", 0))
    except (TypeError, ValueError):
        _ocr_only_subs_max = 0
    if _ocr_only_subs_max < 0:
        _ocr_only_subs_max = None  # -1 disables the cap

    # Deployment-specific sub-discipline fallback map (see
    # _ORG_FALLBACK_SUBS_DEFAULT). A dict in config overrides the defaults;
    # anything else keeps them.
    global _org_fallback_subs_active
    _fallbacks_cfg = cfg.get("discipline_subdiscipline_fallbacks")
    if isinstance(_fallbacks_cfg, dict):
        _org_fallback_subs_active = {
            str(k).strip().lower(): tuple(
                str(v).strip().lower()
                for v in (val if isinstance(val, (list, tuple)) else [val])
                if str(v).strip()
            )
            for k, val in _fallbacks_cfg.items()
            if str(k).strip()
        }
    else:
        _org_fallback_subs_active = None
    prio_top: float = strict_top
    prio_margin: float = strict_margin
    _pt = cfg.get("discipline_priority_classify_top_confidence_pct")
    if _pt is not None:
        prio_top = float(_pt)
    _pm = cfg.get("discipline_priority_classify_margin_pct")
    if _pm is not None:
        prio_margin = float(_pm)

    _logger.debug(
        "Discipline | row_start context=%s uid=%r site=%r drawing=%r description=%r ocr_chars=%d",
        audit_context,
        audit_context.get("uid", ""),
        _short_text(site, 80),
        _short_text(drawing_number, 80),
        _short_text(description),
        len(ocr_text),
    )
    _logger.debug(
        "Discipline | parameters strict_top=%.1f strict_margin=%.1f priority_top=%.1f priority_margin=%.1f sub_top=%.1f best_effort=%s tbd_max=%.1f best_effort_top=%.1f best_effort_margin=%.1f late_weight=%.2f prefix_signal=%s org_db=%r org_boost=%.2f org_disciplines=%d meta_strip_count=%d",
        strict_top,
        strict_margin,
        prio_top,
        prio_margin,
        sub_discipline_threshold_pct,
        best_effort_on,
        tbd_max_top,
        be_min_top,
        be_min_margin,
        float(cfg.get("discipline_site_description_late_weight", 0.0) or 0.0),
        prefix_signal_enabled,
        getattr(org_taxonomy, "org_db", ""),
        _boost_factor,
        len(_org_valid),
        len(discipline_metadata_strip_values or []),
    )

    rules_spec = rules_spec or load_rules()
    rule_result = {
        "discipline": "Unknown",
        "sub_discipline": "",
        "raw_output": "",
        "needs_review": True,
        "reason": "rules_disabled",
    }
    if cfg["use_locked_discipline_rules"] == 1 and (description or drawing_number):
        rule_result = classify_rules(description, drawing_number, rules_spec)
    _logger.debug(
        "Discipline | locked_rule_result discipline=%s sub=%s needs_review=%s reason=%s",
        rule_result["discipline"],
        rule_result["sub_discipline"],
        rule_result["needs_review"],
        rule_result["reason"],
    )

    expected_from_prefix = (
        _prefix_expected_primary(drawing_number, prefix_to_primary)
        if prefix_signal_enabled
        else ""
    )
    priority_text = ""
    site_signal_profile: Dict[str, object] = {
        "include": False,
        "status": "not_evaluated",
        "signals": "",
        "subsignals": "",
    }

    cleaned_ocr = advanced_clean_ocr_text(ocr_text)
    strip_noise = int(cfg.get("discipline_strip_title_block_noise_from_ocr", 1) or 0) == 1
    strip_meta = int(cfg.get("discipline_strip_row_metadata_from_ocr", 1) or 0) == 1
    meta_min = int(cfg.get("discipline_row_metadata_min_chars", 12) or 12)
    meta_min = max(1, min(500, meta_min))
    meta_vals: List[str] = []
    if discipline_metadata_strip_values is not None:
        meta_vals = [str(x) for x in discipline_metadata_strip_values if x]
    elif cfg.get("discipline_metadata_strip_values"):
        meta_vals = [
            str(x) for x in (cfg.get("discipline_metadata_strip_values") or []) if x
        ]
    ocr_after_metadata = strip_discipline_metadata_substrings(
        cleaned_ocr,
        meta_vals,
        enabled=strip_meta,
        min_normalized_length=meta_min,
    )
    ocr_for_discipline = ocr_text_for_discipline_classification(
        ocr_after_metadata, enabled=strip_noise
    )
    ocr_confidence_for_gate: Dict = {}
    if ocr_for_discipline:
        ocr_confidence_for_gate = _ocr_confidence_for(ocr_for_discipline)
        _ocr_gate_top_label = next(iter(ocr_confidence_for_gate.keys())) if ocr_confidence_for_gate else "Unknown"
        _ocr_gate_top, _ = confidence_metrics(ocr_confidence_for_gate)
        _logger.debug(
            "Discipline | ocr_gate top=%s %.1f%%",
            _ocr_gate_top_label, _ocr_gate_top,
        )

    if cfg["discipline_priority_include_site"] == 1 and site:
        site_signal_profile = _site_signal_profile(
            site,
            description=description,
            ocr_text=ocr_for_discipline,
            ocr_confidence=ocr_confidence_for_gate,
            strict_top=strict_top,
            prefix_expected=expected_from_prefix,
        )
    _logger.debug(
        "Discipline | site_signal status=%s include=%s signals=%s sub_signals=%s shared_disciplines=%s shared_subdisciplines=%s site=%r",
        site_signal_profile.get("status", ""),
        site_signal_profile.get("include", False),
        site_signal_profile.get("signals", ""),
        site_signal_profile.get("subsignals", ""),
        site_signal_profile.get("shared_disciplines", ""),
        site_signal_profile.get("shared_subdisciplines", ""),
        _short_text(site, 120),
    )

    priority_parts = []
    if bool(site_signal_profile.get("include")):
        priority_parts.append(site)
    if description:
        priority_parts.append(description)
    drawing_signal = drawing_number_signal_text(
        drawing_number,
        enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
    )
    if drawing_signal:
        priority_parts.append(drawing_signal)
    _hint = drawing_prefix_support_hint(
        drawing_number,
        enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
        prefix_hints=prefix_hints,
    )
    if _hint:
        priority_parts.append(_hint)
    priority_text = " ".join(priority_parts).strip()

    priority_confidence = _priority_confidence_for(priority_text)
    priority_top, priority_margin = confidence_metrics(priority_confidence)
    priority_top_label = (
        next(iter(priority_confidence.keys())) if priority_confidence else "Unknown"
    )
    _logger.debug(
        "Discipline | priority top=%s %.1f%% margin=%.1f%% scores=%s text=%r",
        priority_top_label, priority_top, priority_margin, _summarize_scores(priority_confidence), _short_text(priority_text),
    )
    priority_text_clean = advanced_clean_ocr_text(priority_text) if priority_text else ""

    candidate_ok = False
    if rule_result["discipline"] not in {"Unknown", "", None} and not rule_result[
        "needs_review"
    ]:
        _rule_disc = rule_result["discipline"]
        _b_min_top, _ = _org_thresholds(
            _rule_disc,
            float(cfg["discipline_priority_min_top_confidence_pct"]),
            float(cfg["discipline_priority_min_margin_pct"]),
        )
        # For locked rules the rule itself resolves the tie, so no margin gate here.
        # Label match is relaxed when org taxonomy confirms the rule discipline is valid.
        _label_ok = (
            priority_top_label in {"Unknown", ""}
            or priority_top_label.lower() == _rule_disc.lower()
            or priority_margin < max(3.0, prio_margin * 0.5)
        )
        base_ok = priority_top >= _b_min_top and _label_ok
        if not base_ok:
            _logger.debug(
                "Discipline | locked_rule=%s rejected_base (priority_top=%.1f%% threshold=%.1f%% label_ok=%s)",
                _rule_disc, priority_top, _b_min_top, _label_ok,
            )
        if base_ok:
            _vtop = cfg.get("discipline_ocr_veto_min_top_pct")
            _vmarg = cfg.get("discipline_ocr_veto_min_margin_pct")
            veto_top = float(_vtop) if _vtop is not None else strict_top
            veto_margin = float(_vmarg) if _vmarg is not None else strict_margin
            _e_pol = str(
                cfg.get("discipline_prefix_e_ambiguous_policy") or "allow_locked"
            ).strip().lower()
            if _e_pol not in {"allow_locked", "reject_locked"}:
                _e_pol = "allow_locked"
            prefix_ok, prefix_reason = prefix_complements_locked_rule(
                drawing_number,
                str(rule_result["discipline"]),
                priority_confidence,
                require_prefix_match=int(
                    cfg.get("discipline_locked_rule_require_prefix_match", 1) or 0
                )
                == 1,
                e_ambiguous_policy=_e_pol,
                e_min_top_pct=float(cfg["discipline_priority_min_top_confidence_pct"]),
                e_min_margin_pct=float(cfg["discipline_priority_min_margin_pct"]),
                enabled=prefix_signal_enabled,
                prefix_to_primary=prefix_to_primary,
            )
            ocr_veto, ocr_veto_reason = ocr_vetoes_locked_rule(
                str(rule_result["discipline"]),
                ocr_confidence_for_gate,
                enabled=int(cfg.get("discipline_locked_rule_ocr_veto", 1) or 0) == 1,
                veto_min_top_pct=veto_top,
                veto_min_margin_pct=veto_margin,
            )
            protected_reason = _protected_prefix_discipline_reason(
                _rule_disc,
                description=description,
                drawing_number=drawing_number,
                prefix_signal_enabled=prefix_signal_enabled,
                prefix_to_primary=prefix_to_primary,
            )
            protected_soft = False
            if protected_reason and ocr_veto:
                _prot_top, _prot_margin = confidence_metrics(ocr_confidence_for_gate)
                protected_soft = _prot_top < max(70.0, strict_top + 25.0) or _prot_margin < max(35.0, strict_margin + 20.0)
                if protected_soft:
                    _logger.debug(
                        "Discipline | locked_rule=%s protected_from_ocr_veto reason=%s ocr_top=%.1f%% ocr_margin=%.1f%%",
                        _rule_disc,
                        protected_reason,
                        _prot_top,
                        _prot_margin,
                    )
                    ocr_veto = False
                    ocr_veto_reason = ""
            conflict_reason = _locked_rule_conflict_reason(
                _rule_disc,
                description=description,
                priority_confidence=priority_confidence,
                ocr_confidence=ocr_confidence_for_gate,
                strict_top=strict_top,
                strict_margin=strict_margin,
                prio_top=prio_top,
                prio_margin=prio_margin,
            )
            if (
                protected_reason
                and conflict_reason.startswith("rule_rejected_ocr_conflict")
            ):
                _prot_top, _prot_margin = confidence_metrics(ocr_confidence_for_gate)
                if _prot_top < max(70.0, strict_top + 25.0) or _prot_margin < max(35.0, strict_margin + 20.0):
                    _logger.debug(
                        "Discipline | locked_rule=%s protected_from_ocr_conflict reason=%s ocr_top=%.1f%% ocr_margin=%.1f%%",
                        _rule_disc,
                        protected_reason,
                        _prot_top,
                        _prot_margin,
                    )
                    conflict_reason = ""
            candidate_ok = prefix_ok and not ocr_veto
            rejection_reasons: List[str] = []
            if not prefix_ok and prefix_reason:
                rejection_reasons.append(prefix_reason)
            if ocr_veto and ocr_veto_reason:
                rejection_reasons.append(ocr_veto_reason)
            if conflict_reason:
                candidate_ok = False
                rejection_reasons.append(conflict_reason)
            if rejection_reasons:
                rule_rejected_reason = "|".join(dict.fromkeys(rejection_reasons))
            _logger.debug(
                "Discipline | locked_rule=%s base_ok=True prefix_ok=%s ocr_veto=%s conflict=%s rejected_reason=%s -> candidate_ok=%s",
                _rule_disc, prefix_ok, ocr_veto, conflict_reason, rule_rejected_reason, candidate_ok,
            )

    rule_meta = {
        "rule_needs_review": rule_result["needs_review"],
        "rule_reason": rule_result["reason"],
        "rule_rejected_reason": rule_rejected_reason,
    }

    equipment_package_reason = _equipment_package_signal(
        description,
        drawing_number,
        ocr_for_discipline,
    )
    org_allows_equipment = (
        not _org_valid
        or any(str(value).strip().lower() == "equipment" for value in _org_valid)
    )
    if equipment_package_reason and org_allows_equipment:
        equipment_confidence = dict(priority_confidence or {})
        equipment_confidence["Equipment"] = (
            max(equipment_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | equipment_package_override reason=%s drawing=%r description=%r",
            equipment_package_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Equipment",
            "sub_discipline": "",
            "discipline_subdiscipline_policy": "equipment_package_blank",
            "discipline_source": "equipment_package",
            "discipline_fallback_reason": equipment_package_reason,
            "confidence": equipment_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "equipment_package")
    if equipment_package_reason and not org_allows_equipment:
        _logger.debug(
            "Discipline | equipment_package_override_skipped reason=%s org_taxonomy_excludes_equipment",
            equipment_package_reason,
        )

    product_context_ocr = cleaned_ocr or ocr_for_discipline
    org_allows_electrical = (
        not _org_valid
        or any(str(value).strip().lower() == "electrical" for value in _org_valid)
    )
    electrical_sheet_reason = _clear_electrical_sheet_signal(
        description,
        drawing_number,
        product_context_ocr,
        expected_from_prefix=expected_from_prefix,
    )
    if electrical_sheet_reason and org_allows_electrical:
        electrical_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        electrical_confidence["Electrical"] = (
            max(electrical_confidence.values(), default=0.0) + 100.0
        )
        electrical_sub = _electrical_title_subdiscipline(
            description,
            product_context_ocr,
        )
        if (
            str(electrical_sub or "").strip().lower() == "general"
            and not _has_any_pattern(description, _ELECTRICAL_REFERENCE_TITLE_PATTERNS)
            and _pattern_match_count(
                product_context_ocr,
                _ELECTRICAL_PROTECTION_CONTEXT_PATTERNS,
            )
            >= 1
        ):
            electrical_sub = "Power"
        _logger.debug(
            "Discipline | electrical_sheet_protection reason=%s discipline=Electrical sub=%s drawing=%r description=%r",
            electrical_sheet_reason,
            electrical_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Electrical",
            "sub_discipline": electrical_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "title_override",
            "discipline_fallback_reason": electrical_sheet_reason,
            "confidence": electrical_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "electrical_sheet_protection")
    if electrical_sheet_reason and not org_allows_electrical:
        _logger.debug(
            "Discipline | electrical_sheet_protection_skipped reason=%s org_taxonomy_excludes_electrical",
            electrical_sheet_reason,
        )

    architectural_reason, architectural_sub = _architectural_prefix_title_protection_signal(
        description=description,
        expected_from_prefix=expected_from_prefix,
        ocr_text=ocr_for_discipline,
    )

    refrigeration_reason = _refrigeration_package_signal(product_context_ocr)
    if refrigeration_reason and not architectural_reason:
        refrigeration_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        refrigeration_confidence["Mechanical"] = (
            max(refrigeration_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Mechanical sub=HVAC drawing=%r description=%r",
            refrigeration_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Mechanical",
            "sub_discipline": "HVAC",
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": refrigeration_reason,
            "confidence": refrigeration_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_refrigeration")
    if refrigeration_reason and architectural_reason:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s architectural_prefix_title=%s",
            refrigeration_reason,
            architectural_reason,
        )

    woodwork_spec_reason, woodwork_spec_sub = _architectural_woodwork_spec_signal(
        description,
        product_context_ocr,
    )
    if woodwork_spec_reason:
        woodwork_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        woodwork_confidence["Architectural"] = (
            max(woodwork_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Architectural sub=%s drawing=%r description=%r",
            woodwork_spec_reason,
            woodwork_spec_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Architectural",
            "sub_discipline": woodwork_spec_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": woodwork_spec_reason,
            "confidence": woodwork_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_architectural_woodwork_spec")

    fabrication_reason = _fabrication_frame_signal(
        description,
        site,
        product_context_ocr,
    )
    if fabrication_reason and not architectural_reason:
        fabrication_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        fabrication_confidence["Structural"] = (
            max(fabrication_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Structural sub=Details drawing=%r description=%r",
            fabrication_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Structural",
            "sub_discipline": "Details",
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": fabrication_reason,
            "confidence": fabrication_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_fabrication_frame")
    if fabrication_reason and architectural_reason:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s architectural_prefix_title=%s",
            fabrication_reason,
            architectural_reason,
        )

    structural_context_reason, structural_context_sub = _structural_detail_context_signal(
        description=description,
        drawing_number=drawing_number,
        ocr_text=product_context_ocr,
        expected_from_prefix=expected_from_prefix,
    )
    org_allows_structural = (
        not _org_valid
        or any(str(value).strip().lower() == "structural" for value in _org_valid)
    )
    if structural_context_reason and org_allows_structural:
        structural_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        structural_confidence["Structural"] = (
            max(structural_confidence.values(), default=0.0) + 95.0
        )
        _logger.debug(
            "Discipline | structural_context_override reason=%s discipline=Structural sub=%s drawing=%r description=%r",
            structural_context_reason,
            structural_context_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Structural",
            "sub_discipline": structural_context_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": structural_context_reason,
            "confidence": structural_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_structural_context")
    if structural_context_reason and not org_allows_structural:
        _logger.debug(
            "Discipline | structural_context_override_skipped reason=%s org_taxonomy_excludes_structural",
            structural_context_reason,
        )

    csi_spec_reason, csi_spec_sub = _architectural_csi_spec_signal(
        description,
        drawing_number,
        product_context_ocr,
        prefix_signal_enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
    )
    if csi_spec_reason:
        csi_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        csi_confidence["Architectural"] = (
            max(csi_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Architectural sub=%s drawing=%r description=%r",
            csi_spec_reason,
            csi_spec_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Architectural",
            "sub_discipline": csi_spec_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": csi_spec_reason,
            "confidence": csi_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_architectural_csi_spec")

    millwork_component_reason = _architectural_millwork_component_signal(
        description,
        drawing_number,
        product_context_ocr,
        prefix_signal_enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
    )
    if millwork_component_reason:
        millwork_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        millwork_confidence["Architectural"] = (
            max(millwork_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Architectural sub=Millwork drawing=%r description=%r",
            millwork_component_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Architectural",
            "sub_discipline": "Millwork",
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": millwork_component_reason,
            "confidence": millwork_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_architectural_millwork")

    lighting_product_reason = _lighting_product_cut_sheet_signal(product_context_ocr)
    lighting_prefix_conflict = (
        bool(expected_from_prefix)
        and str(expected_from_prefix).strip().lower() != "electrical"
    )
    lighting_project_spec_conflict = _generic_project_specification_title(description)
    if (
        lighting_product_reason
        and org_allows_electrical
        and not lighting_prefix_conflict
        and not lighting_project_spec_conflict
    ):
        lighting_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        lighting_confidence["Electrical"] = (
            max(lighting_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Electrical sub=Lighting drawing=%r description=%r",
            lighting_product_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Electrical",
            "sub_discipline": "Lighting",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": lighting_product_reason,
            "confidence": lighting_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_lighting_product")
    if lighting_product_reason and not org_allows_electrical:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s org_taxonomy_excludes_electrical",
            lighting_product_reason,
        )
    if lighting_product_reason and lighting_prefix_conflict:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s prefix_expected=%s",
            lighting_product_reason,
            expected_from_prefix,
        )
    if lighting_product_reason and lighting_project_spec_conflict:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s generic_project_specification_title",
            lighting_product_reason,
        )

    plumbing_fixture_reason = _plumbing_fixture_product_signal(product_context_ocr)
    plumbing_prefix_conflict = (
        bool(expected_from_prefix)
        and str(expected_from_prefix).strip().lower() != "mechanical"
    )
    org_allows_mechanical = (
        not _org_valid
        or any(str(value).strip().lower() == "mechanical" for value in _org_valid)
    )
    if plumbing_fixture_reason and org_allows_mechanical and not plumbing_prefix_conflict:
        plumbing_confidence = dict(ocr_confidence_for_gate or priority_confidence or {})
        plumbing_confidence["Mechanical"] = (
            max(plumbing_confidence.values(), default=0.0) + 100.0
        )
        _logger.debug(
            "Discipline | full_ocr_context_override reason=%s discipline=Mechanical sub=Plumbing drawing=%r description=%r",
            plumbing_fixture_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Mechanical",
            "sub_discipline": "Plumbing",
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "full_ocr_context",
            "discipline_fallback_reason": plumbing_fixture_reason,
            "confidence": plumbing_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "full_ocr_plumbing_fixture")
    if plumbing_fixture_reason and not org_allows_mechanical:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s org_taxonomy_excludes_mechanical",
            plumbing_fixture_reason,
        )
    if plumbing_fixture_reason and plumbing_prefix_conflict:
        _logger.debug(
            "Discipline | full_ocr_context_override_skipped reason=%s prefix_expected=%s",
            plumbing_fixture_reason,
            expected_from_prefix,
        )

    # Architectural A-sheet protection runs immediately before low-voltage so
    # title-level architectural intent wins over OCR-only MEP/communication
    # mentions. Explicit non-architectural titles are skipped by the helper.
    org_allows_architectural = (
        not _org_valid
        or any(str(value).strip().lower() == "architectural" for value in _org_valid)
    )
    if architectural_reason and org_allows_architectural:
        architectural_confidence = dict(priority_confidence or ocr_confidence_for_gate or {})
        architectural_confidence["Architectural"] = (
            max(architectural_confidence.values(), default=0.0) + 95.0
        )
        _logger.debug(
            "Discipline | architectural_prefix_title_protection reason=%s discipline=Architectural sub=%s drawing=%r description=%r",
            architectural_reason,
            architectural_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Architectural",
            "sub_discipline": architectural_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "title_override",
            "discipline_fallback_reason": architectural_reason,
            "confidence": architectural_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "architectural_prefix_title_protection")
    if architectural_reason and not org_allows_architectural:
        _logger.debug(
            "Discipline | architectural_prefix_title_protection_skipped reason=%s org_taxonomy_excludes_architectural",
            architectural_reason,
        )

    # Low-voltage systems run here deliberately: after stronger product/context
    # overrides, but before generic title/priority/OCR fallback and late merge.
    # This preserves locked-rule metadata already computed above and prevents the
    # same evidence from firing again after fallback classification has started.
    low_voltage_signal = _low_voltage_sheet_signal(
        description=description,
        drawing_number=drawing_number,
        ocr_text=product_context_ocr,
        classifier=classifier,
        org_valid_disciplines=_org_valid,
        expected_from_prefix=expected_from_prefix,
    )
    if low_voltage_signal:
        lv_disc = low_voltage_signal["discipline"]
        lv_base_confidence = (
            ocr_confidence_for_gate
            if low_voltage_signal["discipline_source"] == "full_ocr_context"
            else priority_confidence
        ) or {}
        lv_confidence = dict(lv_base_confidence)
        lv_confidence[lv_disc] = max(lv_confidence.values(), default=0.0) + 95.0
        _logger.debug(
            "Discipline | low_voltage_system_override reason=%s discipline=%s sub=%s source=%s drawing=%r description=%r",
            low_voltage_signal["discipline_fallback_reason"],
            lv_disc,
            low_voltage_signal["sub_discipline"],
            low_voltage_signal["discipline_source"],
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": lv_disc,
            "sub_discipline": low_voltage_signal["sub_discipline"],
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": low_voltage_signal["discipline_source"],
            "discipline_fallback_reason": low_voltage_signal[
                "discipline_fallback_reason"
            ],
            "confidence": lv_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "low_voltage_system_override")

    override_disc, override_sub, override_reason = _title_discipline_override(
        description=description,
        drawing_number=drawing_number,
        ocr_text=ocr_for_discipline,
        prefix_signal_enabled=prefix_signal_enabled,
        prefix_to_primary=prefix_to_primary,
    )
    override_allowed = (
        not _org_valid
        or any(str(value).strip().lower() == override_disc.lower() for value in _org_valid)
    )
    if override_disc and override_allowed:
        override_confidence = dict(priority_confidence or {})
        override_confidence[override_disc] = (
            max(override_confidence.values(), default=0.0) + 90.0
        )
        _logger.debug(
            "Discipline | title_override reason=%s discipline=%s sub=%s drawing=%r description=%r",
            override_reason,
            override_disc,
            override_sub,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": override_disc,
            "sub_discipline": override_sub,
            "discipline_subdiscipline_policy": "trust_current",
            "discipline_source": "title_override",
            "discipline_fallback_reason": override_reason,
            "confidence": override_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "title_override")
    if override_disc and not override_allowed:
        _logger.debug(
            "Discipline | title_override_skipped reason=%s discipline=%s org_taxonomy_excludes_discipline",
            override_reason,
            override_disc,
        )

    mechanical_plant_reason = _mechanical_utility_plant_signal(
        description,
        drawing_number,
    )
    if mechanical_plant_reason and org_allows_mechanical:
        mechanical_confidence = dict(priority_confidence or {})
        mechanical_confidence["Mechanical"] = (
            max(mechanical_confidence.values(), default=0.0) + 80.0
        )
        _logger.debug(
            "Discipline | mechanical_title_override reason=%s drawing=%r description=%r",
            mechanical_plant_reason,
            _short_text(drawing_number, 80),
            _short_text(description),
        )
        result = {
            "discipline": "Mechanical",
            "sub_discipline": "Piping",
            "discipline_source": "title_override",
            "discipline_fallback_reason": mechanical_plant_reason,
            "confidence": mechanical_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "mechanical_title_override")
    if mechanical_plant_reason and not org_allows_mechanical:
        _logger.debug(
            "Discipline | mechanical_title_override_skipped reason=%s org_taxonomy_excludes_mechanical",
            mechanical_plant_reason,
        )

    if candidate_ok:
        rule_sub = rule_result["sub_discipline"]
        _generic = {"", "general"}
        if rule_sub.lower() in _generic and ocr_for_discipline:
            _aug_conf = _filter_subs(
                _rank_subdisciplines_for_discipline(
                    ocr_for_discipline, classifier, rule_result["discipline"]
                ),
                rule_result["discipline"],
            )
            _aug_sub = _select_subdisciplines(_aug_conf, sub_discipline_threshold_pct)
            if _aug_sub and _aug_sub.lower() not in _generic:
                rule_sub = _aug_sub
        result = {
            "discipline": rule_result["discipline"],
            "sub_discipline": rule_sub,
            "discipline_source": "locked_rules",
            "discipline_fallback_reason": "",
            "confidence": priority_confidence,
            **rule_meta,
        }
        return _finalize_result(result, "locked_rules")

    last_priority = None
    if priority_text_clean:
        pconf = _priority_confidence_for(priority_text_clean)
        pred_pri = next(iter(pconf.keys())) if pconf else "Unknown"
        ptop, pmarg = confidence_metrics(pconf)
        last_priority = (pred_pri, pconf, ptop, pmarg)
        _eff_prio_top, _eff_prio_margin = _org_thresholds(pred_pri, prio_top, prio_margin)
        pri_adm = decide_discipline_admission(
            pred_pri,
            ptop,
            pmarg,
            _eff_prio_top,
            _eff_prio_margin,
            best_effort_enabled=best_effort_on,
            tbd_max_top_pct=tbd_max_top,
            best_effort_min_top_pct=be_min_top,
            best_effort_min_margin_pct=be_min_margin,
        )
        _logger.debug(
            "Discipline | priority_classify top=%s %.1f%% margin=%.1f%% threshold=%.1f%% margin_threshold=%.1f%% admitted=%s best_effort=%s fallback=%s scores=%s",
            pred_pri, ptop, pmarg, _eff_prio_top, _eff_prio_margin, pri_adm.accepted, pri_adm.best_effort, pri_adm.fallback_reason, _summarize_scores(pconf),
        )
        if pri_adm.accepted:
            sub_s = ""
            if not pri_adm.best_effort:
                sub_conf = _filter_subs(
                    _rank_subdisciplines_for_discipline(priority_text_clean, classifier, pred_pri),
                    pred_pri,
                )
                sub_s = _select_subdisciplines(
                    sub_conf, sub_discipline_threshold_pct
                )
            result = {
                "discipline": pred_pri,
                "sub_discipline": sub_s,
                "discipline_source": "site_description",
                "discipline_fallback_reason": pri_adm.fallback_reason,
                "confidence": pconf,
                **rule_meta,
            }
            return _finalize_result(result, "priority_classify")

    if not cleaned_ocr:
        # No OCR at all: the priority (site+description) evidence is all we
        # have. Rather than discarding it as empty_source_text/TBD, promote
        # the priority top candidate as a reviewed best guess when it clears
        # the TBD ceiling. Confidence stays low, so the review flags applied
        # by _finalize_result still mark the row for human attention.
        last_resort_on = bool(
            int(cfg.get("discipline_no_ocr_priority_last_resort", 1) or 0)
        )
        if last_resort_on and last_priority is not None:
            lp_pred, lp_conf, lp_top, lp_margin = last_priority
            if lp_conf and lp_pred not in {"", "Unknown", "TBD"} and lp_top >= tbd_max_top:
                # Prefer the candidate whose name appears earliest in the
                # description: "ARCHITECTURAL SITE INSTRUCTION" names its
                # discipline up front even though 'site' also scores.
                promoted = lp_pred
                desc_lower = description.lower()
                best_pos = None
                for candidate in lp_conf.keys():
                    cand_lower = str(candidate).strip().lower()
                    if cand_lower in {"", "tbd", "unknown"}:
                        continue
                    match = re.search(
                        rf"\b{re.escape(cand_lower)}\b", desc_lower
                    )
                    if match and (best_pos is None or match.start() < best_pos):
                        best_pos = match.start()
                        promoted = candidate
                _logger.debug(
                    "Discipline | no_ocr_priority_last_resort promoted=%s top=%s %.1f%% margin=%.1f%%",
                    promoted,
                    lp_pred,
                    lp_top,
                    lp_margin,
                )
                result = {
                    "discipline": promoted,
                    "sub_discipline": "",
                    "discipline_source": "site_description",
                    "discipline_fallback_reason": "no_ocr_priority_last_resort",
                    "confidence": lp_conf,
                    **rule_meta,
                }
                return _finalize_result(result, "no_ocr_priority_last_resort")
        result = {
            "discipline": "TBD",
            "sub_discipline": "",
            "discipline_source": "full_ocr",
            "discipline_fallback_reason": "empty_source_text",
            "confidence": {},
            **rule_meta,
        }
        return _finalize_result(result, "empty_cleaned_ocr")

    if not ocr_for_discipline:
        result = {
            "discipline": "TBD",
            "sub_discipline": "",
            "discipline_source": "full_ocr",
            "discipline_fallback_reason": "empty_source_text",
            "confidence": {},
            **rule_meta,
        }
        return _finalize_result(result, "empty_filtered_ocr")

    # Reuse the confidence already computed at the top of this function for the OCR
    # veto gate — same text, same result, no need to classify a second time.
    oconf = ocr_confidence_for_gate if ocr_confidence_for_gate else _ocr_confidence_for(
        ocr_for_discipline
    )
    pred_o = next(iter(oconf.keys())) if oconf else "Unknown"
    otop, omarg = confidence_metrics(oconf)
    _eff_strict_top, _eff_strict_margin = _org_thresholds(pred_o, strict_top, strict_margin)
    ocr_adm = decide_discipline_admission(
        pred_o,
        otop,
        omarg,
        _eff_strict_top,
        _eff_strict_margin,
        best_effort_enabled=best_effort_on,
        tbd_max_top_pct=tbd_max_top,
        best_effort_min_top_pct=be_min_top,
        best_effort_min_margin_pct=be_min_margin,
    )
    ocr_confident = ocr_adm.accepted
    _logger.debug(
        "Discipline | ocr_classify top=%s %.1f%% margin=%.1f%% threshold=%.1f%% margin_threshold=%.1f%% admitted=%s best_effort=%s fallback=%s scores=%s ocr_text=%r",
        pred_o, otop, omarg, _eff_strict_top, _eff_strict_margin, ocr_confident, ocr_adm.best_effort, ocr_adm.fallback_reason, _summarize_scores(oconf), _short_text(ocr_for_discipline),
    )
    sub_ocr = ""
    if ocr_confident and not ocr_adm.best_effort:
        sc = _filter_subs(
            _rank_subdisciplines_for_discipline(ocr_for_discipline, classifier, pred_o),
            pred_o,
        )
        sub_ocr = _select_subdisciplines(sc, sub_discipline_threshold_pct)

    if ocr_confident:
        fb = (
            "priority_fallback"
            if not ocr_adm.best_effort
            else ocr_adm.fallback_reason
        )
        result = {
            "discipline": pred_o,
            "sub_discipline": sub_ocr,
            "discipline_source": "full_ocr",
            "discipline_fallback_reason": fb,
            "confidence": oconf,
            **rule_meta,
        }
    else:
        result = {
            "discipline": "TBD",
            "sub_discipline": "",
            "discipline_source": "full_ocr",
            "discipline_fallback_reason": ocr_adm.fallback_reason,
            "confidence": oconf,
            **rule_meta,
        }

    late_w = float(cfg.get("discipline_site_description_late_weight", 0.0) or 0.0)
    if late_w > 0:
        _guard_pct = float(cfg.get("discipline_late_merge_ocr_min_top_pct", 0.0) or 0.0)
        if _guard_pct > 0 and ocr_confident and otop >= _guard_pct:
            _logger.debug(
                "Discipline | late_merge_guard_skipped ocr_top=%.1f%% guard_pct=%.1f%% ocr_result=%s",
                otop, _guard_pct, pred_o,
            )
            late_w = 0.0
    if late_w > 0 and description and ocr_for_discipline:
        _logger.debug("Discipline | entering late_merge (weight=%.2f ocr_result=%s)", late_w, pred_o)
        sd_only_parts = []
        if bool(site_signal_profile.get("include")):
            sd_only_parts.append(site)
        sd_only_parts.append(description)
        site_description_only_text = advanced_clean_ocr_text(" ".join(sd_only_parts))
        merged = late_stage_merge_full_ocr_with_site_description(
            classifier,
            _primary_signal_text(ocr_for_discipline),
            _primary_signal_text(site_description_only_text),
            late_w,
            strict_top,
            strict_margin,
            sub_discipline_threshold_pct,
            sd_conclusive_top_pct=prio_top,
            sd_conclusive_margin_pct=prio_margin,
            discipline_enable_best_effort=int(cfg.get("discipline_enable_best_effort", 0) or 0),
            discipline_tbd_max_top_pct=float(cfg.get("discipline_tbd_max_top_pct", 20.0) or 20.0),
            discipline_best_effort_min_top_pct=float(
                cfg.get("discipline_best_effort_min_top_pct", 25.0) or 25.0
            ),
            discipline_best_effort_min_margin_pct=float(
                cfg.get("discipline_best_effort_min_margin_pct", 5.0) or 5.0
            ),
        )
        if merged is not None:
            fb = merged.get("fallback_reason", "")
            if merged["discipline_confident"]:
                fb = fb or "candidate_below_threshold_used_full_ocr_sd_merge"
            else:
                fb = fb or "late_stage_merge_below_threshold"
            result = {
                "discipline": merged["discipline"],
                "sub_discipline": merged["sub_discipline"],
                "discipline_source": merged["source"],
                "discipline_fallback_reason": fb,
                "confidence": merged["confidence"],
                **rule_meta,
            }
            _logger.debug(
                "Discipline | late_merge_result confident=%s source=%s confidence=%s",
                merged["discipline_confident"],
                merged["source"],
                _summarize_scores(merged["confidence"]),
            )
            return _finalize_result(result, "late_merge")

    return _finalize_result(result, "ocr_result")
