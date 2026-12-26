"""Settings for edde-agentic-vision-api: Azure endpoints, model prices, cost caps, paths.

Everything comes from ``.env`` in this folder (or the process environment). The rest of what a run reads is in
this folder too (mounted there in the container): ``credentials.json`` for Document Intelligence (ENDPOINT,
API_KEY, CUSTOM_MODEL_ID), ``config.ini``, ``lib/*.joblib`` and ``building_bifurcation/`` for the engine. EDDE's
modules vision calls (``field_corrections``, ``azure_analyze``, ...) and the EDDE server were copied here once
(scripts/port_edde.py, vision_engine/PORTED.md): nothing is imported from edde-api.
"""

import json
import os
import sys
from dataclasses import dataclass, field, replace
from typing import Optional

VISION_ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS_DIR = os.path.join(VISION_ROOT, "runs")
# The folder this one sits in, beside the sample datasets the bench and scoring scripts read
# (EDDE_DocNumber_Test, discipline_classification).
WORKSPACE_ROOT = os.path.dirname(VISION_ROOT)
# Where this folder lived until 2026-12-14 (<this>/edde-vision): only a name, for the Document Intelligence cache
# keys of the runs read there (edde_root.legacy_alias). Nothing is read from it.
LEGACY_EDDE_ROOT = os.path.join(WORKSPACE_ROOT, "edde-api")
LABELS_DIR = os.path.join(VISION_ROOT, "bench", "labels")

try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(VISION_ROOT, ".env"), override=False)
except ImportError:  # pragma: no cover
    pass

# edde-api as a reference for the comparison tools only (bench/, scripts/cost_study.py, read_pass_bench.py,
# run_kind_sample.py, port_engine.py, port_edde.py): EDDE's test drawings and outputs. Never on sys.path and never
# read by the service; EDDE_REFERENCE_ROOT (shell or .env) points it elsewhere.
EDDE_REFERENCE_ROOT = os.environ.get("EDDE_REFERENCE_ROOT", "").strip() or LEGACY_EDDE_ROOT

if VISION_ROOT not in sys.path:
    sys.path.insert(0, VISION_ROOT)


def _float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    try:
        return float(raw) if raw else default
    except ValueError:
        return default


def _int(name: str, default: int) -> int:
    return int(_float(name, default))


def _flag(name: str) -> bool:
    """An on/off switch: 1 / true / yes / on (any case) is on; anything else, or unset, is off."""
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


# gpt-5.6-terra, Global Standard, short context: CAD per 1M tokens (Azure's CAD retail list).
CAD_PER_M_INPUT = 2.8075
CAD_PER_M_CACHED_INPUT = 0.2807
CAD_PER_M_CACHE_WRITE = 3.5094
CAD_PER_M_OUTPUT = 16.845

# (cached input, input, output, cache write), CAD per 1M tokens, Global Standard, short context. Azure
# retail price list (prices.azure.com, currencyCode=CAD), meters "5.6 <model> ShortCo Cd Inp / Inp / Opt /
# Cd Wr Std Gl", read 2026-11-28. Which meter uncached input lands on depends on the API (Azure's bill by
# meter, learning/21): on /chat/completions the input rate (the runs of 2026-11-17 / 18: cache writes
# CA$0.01 of CA$25.18); on /responses the cache-write rate, every uncached token (2026-11-20: terra's
# 1,161,549 uncached tokens on responses = the CA$4.07 "Cd Wr" line; 2026-11-27: luna's 1,053,779 = CA$0.37).
MODEL_RATES = {
    "gpt-5.6-terra": (CAD_PER_M_CACHED_INPUT, CAD_PER_M_INPUT, CAD_PER_M_OUTPUT, CAD_PER_M_CACHE_WRITE),
    "gpt-5.6-luna": (0.0281, 0.2807, 1.6845, 0.3509),
}
APIS = ("chat", "responses")

# Document Intelligence in the Buildings pass (extract/classification.py, learning/22): a sheet with no text layer
# whose Buildings stayed blank sends its page once per file per run and is classified again with that page's text.
# The pass needs only the text, so since 2026-11-28 it asks Azure's Read model (meter "S0 Read Pages", C$2.1056 per
# 1,000 pages up to 1M a month on Azure's CAD list); on the 54 pages of the cost study its text gave the same
# Building as EDDE's custom model on 13 of 14 sheets (learning/21). EDDE_VISION_DOCINTEL_MODEL=custom goes back to
# EDDE's custom extraction model ("S0 Custom Pages", C$42.1125 per 1,000: 642 pages on 2026-11-27 were billed
# CA$27.04; EDDE's pricing note rounds it to C$41.40). No high-resolution add-on either way. Not in the vision
# ledger: run_extract prints it beside the ledger.
DOCINTEL_READ_CAD_PER_PAGE = 2.1056 / 1000
DOCINTEL_CUSTOM_CAD_PER_PAGE = 42.1125 / 1000
DOCINTEL_MODELS = {"read": DOCINTEL_READ_CAD_PER_PAGE, "custom": DOCINTEL_CUSTOM_CAD_PER_PAGE}


def _docintel_model(raw: str) -> str:
    """``read`` (default) or ``custom``; anything else is a configuration error."""
    name = (raw or "").strip().lower() or "read"
    if name not in DOCINTEL_MODELS:
        raise ValueError(f"EDDE_VISION_DOCINTEL_MODEL must be one of {sorted(DOCINTEL_MODELS)}, not {raw!r}")
    return name


def docintel_cad_per_page(model: str) -> float:
    """What one Buildings-pass page costs on ``model`` (``read`` / ``custom``)."""
    return DOCINTEL_MODELS[_docintel_model(model)]


DOCINTEL_MODEL = _docintel_model(os.environ.get("EDDE_VISION_DOCINTEL_MODEL", ""))
DOCINTEL_CAD_PER_PAGE = _float("EDDE_VISION_DOCINTEL_CAD_PER_PAGE", docintel_cad_per_page(DOCINTEL_MODEL))
# EDDE_VISION_DOCINTEL_ALL_SCANS=1: every sheet with no text layer goes to Read once, not only those whose Buildings
# stayed blank, so its discipline and the Document # check get the page's OCR text too (learning/28). Off by default.
DOCINTEL_ALL_SCANS = _flag("EDDE_VISION_DOCINTEL_ALL_SCANS")
# EDDE_VISION_SUMMARY_OCR (on unless 0 / false / no / off): a sheet with no usable text layer whose summary had
# nothing to check against (the Buildings pass did not need its Read text) gets one Read page, cached, for the
# summary check only; nothing else on the row uses it (test_1, 2026-12-22: 6 CRH scans; learning/44).
SUMMARY_OCR = os.environ.get("EDDE_VISION_SUMMARY_OCR", "1").strip().lower() not in ("0", "false", "no", "off")
# EDDE_VISION_SUMMARY_ROOMS (on unless 0 / false / no / off): a vector sheet whose room tags print names gets a
# sentence naming them after its summary (model3d.rooms.printed_room_names; learning/45). Printed names only.
# EDDE_VISION_SUMMARY_WORDS=1: a scan's first message lists its printed words (OCR, letters only) for the summary
# (text_digest.summary_words, learning/45); the page the Buildings pass reads anyway, through the same cache.
VISION_SUMMARY_WORDS = _flag("EDDE_VISION_SUMMARY_WORDS")
SUMMARY_ROOMS = os.environ.get("EDDE_VISION_SUMMARY_ROOMS", "1").strip().lower() not in ("0", "false", "no", "off")
# EDDE_VISION_OCR_HINT=1 (off by default): a sheet with no text layer goes to Document Intelligence Read before the
# vision read (the page the Buildings pass would send, same cache: billed once) and its text is given to the model as
# a hint (extract/text_digest.ocr_digest). Measured 2026-12-08 (learning/35): on 25 labelled scans it added nothing
# over the new prompt alone; on SO-20260397's hand-lettered sheets it pulled drawing numbers and revision marks toward
# Read's misreads (OE-1741 -> DE-1741, a mark "4b.1s").
VISION_OCR_HINT = _flag("EDDE_VISION_OCR_HINT")


@dataclass
class Rates:
    """CAD per 1M tokens as the ledger charges them.

    ``uncached_input`` is what Azure bills an uncached input token on the client's API: the plain input
    rate on chat, the cache-write rate on responses (``rates_for``). Reasoning tokens are part of
    ``completion_tokens`` and priced as output.
    """
    cached_input: float = CAD_PER_M_CACHED_INPUT
    uncached_input: float = CAD_PER_M_INPUT
    output: float = CAD_PER_M_OUTPUT


@dataclass
class VisionSettings:
    endpoint: str = ""
    key: str = ""
    deployment: str = ""
    model: str = ""  # the model behind the deployment (prices); default: the deployment name
    api: str = "chat"  # chat = /chat/completions; responses = /responses (tool steps keep reasoning)
    api_version: str = ""  # blank or "v1" = the /openai/v1/ API (openai.OpenAI client)
    rates: Rates = field(default_factory=Rates)
    rates_known: bool = True  # False: no CAD rates for this model, so a live client refuses to start
    max_completion_tokens: int = 4000  # includes reasoning tokens
    reasoning_effort: str = "low"  # blank = model default
    temperature: Optional[float] = None  # reasoning models refuse it; leave unset
    image_detail: str = "high"

    @property
    def configured(self) -> bool:
        return bool(self.endpoint and self.key and self.deployment)


@dataclass
class Caps:
    max_steps_per_task: int = 12
    max_cad_per_page: float = 0.50
    max_cad_total: float = 150.0
    tile_max_px: int = 2000
    # gpt-5.6-terra deployment limit: 204K tokens per minute since 2026-11-19 (60K before, when 102
    # of the 371 calls of the 167-sheet run waited on a 429); 429s are retried with backoff
    max_retries: int = 6


@dataclass
class Settings:
    vision: VisionSettings = field(default_factory=VisionSettings)
    caps: Caps = field(default_factory=Caps)


def rates_for(model: str, use_env: bool = True, api: str = "chat"):
    """``(Rates, known)`` for ``model`` called on ``api``: on responses an uncached input token is billed
    as a cache write. The ``AZURE_VISION_CAD_PER_M_*`` variables override each rate (``use_env``: the first
    model only, never a second deployment's)."""
    base = MODEL_RATES.get(model.strip().lower())
    cached, plain_input, output, cache_write = base or MODEL_RATES["gpt-5.6-terra"]
    uncached = cache_write if api.strip().lower() == "responses" else plain_input
    if not use_env:
        return Rates(cached_input=cached, uncached_input=uncached, output=output), base is not None
    env = {k: os.environ.get(f"AZURE_VISION_CAD_PER_M_{k}", "").strip()
           for k in ("CACHED_INPUT", "UNCACHED_INPUT", "OUTPUT")}
    rates = Rates(cached_input=_float("AZURE_VISION_CAD_PER_M_CACHED_INPUT", cached),
                  uncached_input=_float("AZURE_VISION_CAD_PER_M_UNCACHED_INPUT", uncached),
                  output=_float("AZURE_VISION_CAD_PER_M_OUTPUT", output))
    return rates, base is not None or all(env.values())


def with_deployment(s: Settings, deployment: str, api: str = "", model: str = "") -> Settings:
    """A copy of ``s`` for a second deployment (same endpoint, key, caps, effort): its own model,
    API (default: the first one's) and rates from ``MODEL_RATES`` (no env overrides)."""
    api = (api or s.vision.api).strip().lower()
    if api not in APIS:
        raise ValueError(f"api must be one of {APIS}, not {api!r}")
    model = (model or deployment).strip()
    rates, known = rates_for(model, use_env=False, api=api)
    vision = replace(s.vision, deployment=deployment.strip(), model=model, api=api, rates=rates,
                     rates_known=known)
    return replace(s, vision=vision)


def load_settings() -> Settings:
    temp = os.environ.get("AZURE_VISION_TEMPERATURE", "").strip()
    deployment = os.environ.get("AZURE_VISION_DEPLOYMENT", "").strip()
    model = os.environ.get("AZURE_VISION_MODEL", "").strip() or deployment
    api = (os.environ.get("AZURE_VISION_API", "").strip() or "chat").lower()
    if api not in APIS:
        raise ValueError(f"AZURE_VISION_API must be one of {APIS}, not {api!r}")
    rates, known = rates_for(model, api=api)
    vision = VisionSettings(
        endpoint=os.environ.get("AZURE_VISION_ENDPOINT", "").strip().rstrip("/"),
        key=os.environ.get("AZURE_VISION_KEY", "").strip(),
        deployment=deployment,
        model=model,
        api=api,
        rates=rates,
        rates_known=known,
        api_version=os.environ.get("AZURE_VISION_API_VERSION", "").strip(),
        max_completion_tokens=_int("AZURE_VISION_MAX_COMPLETION_TOKENS", 4000),
        reasoning_effort=os.environ.get("AZURE_VISION_REASONING_EFFORT", "low").strip(),
        temperature=float(temp) if temp else None,
        image_detail=os.environ.get("AZURE_VISION_IMAGE_DETAIL", "high").strip() or "high",
    )
    caps = Caps(
        max_steps_per_task=_int("EDDE_VISION_MAX_STEPS", 12),
        max_cad_per_page=_float("EDDE_VISION_MAX_CAD_PER_PAGE", 0.50),
        max_cad_total=_float("EDDE_VISION_MAX_CAD_TOTAL", 150.0),
        tile_max_px=_int("EDDE_VISION_TILE_MAX_PX", 2000),
        max_retries=_int("EDDE_VISION_MAX_RETRIES", 6),
    )
    return Settings(vision=vision, caps=caps)


def docintel_credentials() -> dict:
    """``credentials.json`` in this folder (ENDPOINT, API_KEY, CUSTOM_MODEL_ID), as EDDE's."""
    with open(os.path.join(VISION_ROOT, "credentials.json"), encoding="utf-8") as fh:
        return json.load(fh)
