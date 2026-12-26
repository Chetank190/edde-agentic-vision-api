"""Azure OpenAI client with image input, tool calling and a cost ledger.

Two APIs (``AZURE_VISION_API``), one interface: callers always pass chat-format ``messages`` and
get ``{"content", "tool_calls", "usage"}`` back.

- ``chat`` (default): ``/chat/completions``. gpt-5.6 refuses function tools together with a
  reasoning effort there, so every tool step runs with ``reasoning_effort="none"``.
- ``responses``: ``/responses``, where tool steps keep the configured reasoning effort. The
  messages are translated to input items here (``store=False``: nothing is kept on Azure), and
  each step's encrypted reasoning items are sent back before its function calls, as the API asks
  for a stateless tool loop.

The ledger is the guard rail for the trial credit: every call is priced in CAD from the token
usage Azure returns (cached input, other input, output including reasoning), and
``BudgetExceeded`` is raised *before* a call that would start past a cap (per page or per run).

Prompt caching: every call carries a ``prompt_cache_key``: ``f"{run_id}-{cache_scope}"`` when the
caller gives a scope (``run_task`` gives the task, so every sheet of a run shares one key and the
tools + system + task prefix is cached across sheets), else ``f"{run_id}-{page_key}"``. Callers only
ever append to ``messages``, so one sheet's steps also re-read each other's prefix from the cache.
"""

import hashlib
import json
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import Rates, Settings, VisionSettings


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Ledger:
    rates: Rates
    max_cad_total: float
    max_cad_per_page: float
    calls: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cad: float = 0.0
    page_cad: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_settings(cls, s: Settings) -> "Ledger":
        return cls(s.vision.rates, s.caps.max_cad_total, s.caps.max_cad_per_page)

    def price(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0,
              rates: Optional[Rates] = None) -> float:
        """``rates``: the calling client's model, when two models share this ledger (luna, then terra)."""
        cached = min(cached_tokens, prompt_tokens)
        r = rates or self.rates
        return (cached * r.cached_input + (prompt_tokens - cached) * r.uncached_input
                + completion_tokens * r.output) / 1e6

    def check(self, page_key: Optional[str] = None) -> None:
        if self.cad >= self.max_cad_total:
            raise BudgetExceeded(f"run cap reached: CA${self.cad:.4f} >= CA${self.max_cad_total}")
        if page_key and self.page_cad.get(page_key, 0.0) >= self.max_cad_per_page:
            raise BudgetExceeded(
                f"page cap reached for {page_key}: CA${self.page_cad[page_key]:.4f} >= CA${self.max_cad_per_page}")

    def charge(self, prompt_tokens: int, completion_tokens: int, page_key: Optional[str] = None,
               cached_tokens: int = 0, reasoning_tokens: int = 0, rates: Optional[Rates] = None) -> float:
        cad = self.price(prompt_tokens, completion_tokens, cached_tokens, rates)
        self.calls += 1
        self.input_tokens += prompt_tokens
        self.cached_tokens += min(cached_tokens, prompt_tokens)
        self.output_tokens += completion_tokens
        self.reasoning_tokens += reasoning_tokens
        self.cad += cad
        if page_key:
            self.page_cad[page_key] = self.page_cad.get(page_key, 0.0) + cad
        return cad

    def summary(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input_tokens, "cached_tokens": self.cached_tokens,
                "output_tokens": self.output_tokens, "reasoning_tokens": self.reasoning_tokens,
                "cad": round(self.cad, 5)}


def build_openai_client(v: VisionSettings):
    import openai

    if v.api_version and v.api_version.lower() != "v1":
        return openai.AzureOpenAI(azure_endpoint=v.endpoint, api_key=v.key,
                                  api_version=v.api_version, max_retries=0, timeout=180)
    base = v.endpoint.rstrip("/")
    if not base.endswith("/openai/v1"):
        base += "/openai/v1"
    return openai.OpenAI(base_url=base + "/", api_key=v.key, max_retries=0, timeout=180)


def image_part(data_url: str, detail: str = "high") -> dict:
    return {"type": "image_url", "image_url": {"url": data_url, "detail": detail}}


def cache_key(run_id: str, page_key: Optional[str]) -> str:
    key = f"{run_id}-{page_key or 'none'}"
    return key if len(key) <= 64 else f"{run_id[:20]}-{hashlib.sha1(key.encode()).hexdigest()[:24]}"


def _normalize(message) -> dict:
    """SDK message -> ``{"content": str, "tool_calls": [{"id", "name", "arguments"}]}``."""
    calls = []
    for tc in getattr(message, "tool_calls", None) or []:
        calls.append({"id": tc.id, "name": tc.function.name, "arguments": tc.function.arguments or "{}"})
    return {"content": message.content or "", "tool_calls": calls}


# -- Responses API: chat-format messages in, output items out ------------------------------

def _as_dict(obj) -> Any:
    """SDK object (pydantic), SimpleNamespace or dict -> plain JSON-able data."""
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_none=True)
    if isinstance(obj, dict):
        return {k: _as_dict(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_as_dict(v) for v in obj]
    if hasattr(obj, "__dict__"):
        return {k: _as_dict(v) for k, v in vars(obj).items() if v is not None}
    return obj


def response_tool(tool: dict) -> dict:
    """Chat tool ``{"type": "function", "function": {...}}`` -> flat Responses tool. ``strict`` is off:
    Responses defaults to strict schemas, which open ones (``"answer": {"type": "object"}``) fail."""
    fn = tool.get("function")
    if tool.get("type") != "function" or not fn:
        return tool
    out = {"type": "function", "name": fn["name"], "strict": False,
           "parameters": fn.get("parameters") or {"type": "object", "properties": {}}}
    if fn.get("description"):
        out["description"] = fn["description"]
    return out


def _input_part(part: dict) -> dict:
    if part.get("type") == "text":
        return {"type": "input_text", "text": part.get("text", "")}
    if part.get("type") == "image_url":
        img = part.get("image_url") or {}
        return {"type": "input_image", "image_url": img.get("url", ""), "detail": img.get("detail", "auto")}
    return part


def response_input(messages: List[dict], reasoning: Dict[str, List[dict]]) -> List[dict]:
    """Chat messages -> Responses input items. ``reasoning`` maps a step's first call id to the
    reasoning items that came with it; they go back right before that step's function calls."""
    items: List[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            content = m.get("content")
            items.append({"type": "function_call_output", "call_id": m["tool_call_id"],
                          "output": content if isinstance(content, str) else json.dumps(content)})
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                items.extend(reasoning.get(calls[0]["id"], []))
            if m.get("content"):  # an empty turn is left out (Responses has no null/empty-text case to keep)
                items.append({"role": "assistant", "content": m["content"]})
            for c in calls:
                items.append({"type": "function_call", "call_id": c["id"], "name": c["function"]["name"],
                              "arguments": c["function"]["arguments"]})
        else:
            content = m.get("content")
            if isinstance(content, list):
                content = [_input_part(p) for p in content]
            items.append({"role": role, "content": content})
    return items


def read_response(resp) -> Tuple[dict, List[dict]]:
    """Response -> (``{"content", "tool_calls"}``, reasoning items to send back)."""
    texts, calls, reasoning = [], [], []
    for item in getattr(resp, "output", None) or []:
        d = _as_dict(item)
        kind = d.get("type")
        if kind == "message":
            texts += [p.get("text", "") for p in d.get("content") or [] if p.get("type") == "output_text"]
        elif kind == "function_call":
            calls.append({"id": d["call_id"], "name": d["name"], "arguments": d.get("arguments") or "{}"})
        elif kind == "reasoning":
            reasoning.append(d)
    return {"content": "".join(texts), "tool_calls": calls}, reasoning


def _retry_after(exc) -> Optional[float]:
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    for name in ("retry-after-ms", "retry-after"):
        raw = headers.get(name)
        if raw:
            try:
                return float(raw) / (1000.0 if name.endswith("-ms") else 1.0)
            except ValueError:
                pass
    return None


def _retryable(exc) -> bool:
    try:
        import openai
    except ImportError:  # pragma: no cover
        return False
    if isinstance(exc, (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError,
                        openai.InternalServerError)):
        return True
    return getattr(exc, "status_code", None) in (429, 500, 502, 503, 504)


class VisionClient:
    """``complete(messages, tools)`` -> normalized message dict, charged to the ledger."""

    def __init__(self, settings: Settings, ledger: Optional[Ledger] = None, sdk_client=None,
                 run_id: Optional[str] = None, sleep: Callable[[float], None] = time.sleep):
        self.settings = settings
        self.ledger = ledger or Ledger.from_settings(settings)
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self._sleep = sleep
        if sdk_client is None:
            if not settings.vision.configured:
                raise RuntimeError("Azure vision deployment not configured: fill edde-vision/.env "
                                   "(AZURE_VISION_ENDPOINT, AZURE_VISION_KEY, AZURE_VISION_DEPLOYMENT)")
            if not settings.vision.rates_known:
                raise RuntimeError(
                    f"no CAD rates for model {settings.vision.model!r}, so the cost caps cannot work: set "
                    "AZURE_VISION_MODEL to a model in config.MODEL_RATES, or all three AZURE_VISION_CAD_PER_M_*")
            sdk_client = build_openai_client(settings.vision)
        self._sdk = sdk_client
        # Responses API: a step's first call id -> the encrypted reasoning items that came with it
        self._reasoning: Dict[str, List[dict]] = {}

    @property
    def detail(self) -> str:
        return self.settings.vision.image_detail

    @property
    def api(self) -> str:
        return self.settings.vision.api

    def _create(self, kwargs: Dict[str, Any]):
        """One request; 429 / 5xx / connection errors back off (Retry-After first) and retry."""
        attempts = max(1, self.settings.caps.max_retries + 1)
        send = self._sdk.responses.create if self.api == "responses" else self._sdk.chat.completions.create
        for attempt in range(attempts):
            try:
                return send(**kwargs), attempt
            except Exception as exc:
                if attempt == attempts - 1 or not _retryable(exc):
                    raise
                # the longer of Retry-After and the backoff: the limit is tokens per minute, and a short
                # Retry-After let 6 retries end inside 41 s while the window was still full (UHN-000120)
                backoff = min(60.0, 2.0 * 2 ** attempt)
                wait = max(_retry_after(exc) or 0.0, backoff)
                self._sleep(wait + random.uniform(0, 0.5))

    def complete(self, messages: List[dict], tools: Optional[List[dict]] = None,
                 page_key: Optional[str] = None, json_answer: bool = False,
                 cache_scope: Optional[str] = None) -> dict:
        """``page_key`` is what the call is charged to; ``cache_scope`` (default: the page) is what
        it is cached under."""
        self.ledger.check(page_key)
        key = cache_key(self.run_id, cache_scope or page_key)
        if self.api == "responses":
            kwargs = self._responses_kwargs(messages, tools, json_answer, key)
        else:
            kwargs = self._chat_kwargs(messages, tools, json_answer, key)
        start = time.time()
        resp, retries = self._create(kwargs)
        usage = getattr(resp, "usage", None)
        if self.api == "responses":
            pt = getattr(usage, "input_tokens", 0) or 0
            ct = getattr(usage, "output_tokens", 0) or 0
            cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
            reasoning = getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", 0) or 0
            out, items = read_response(resp)
            if items and out["tool_calls"]:
                self._reasoning[out["tool_calls"][0]["id"]] = items
            if getattr(resp, "status", "completed") == "incomplete":
                finish = getattr(getattr(resp, "incomplete_details", None), "reason", None) or "incomplete"
            else:
                finish = "tool_calls" if out["tool_calls"] else "stop"
        else:
            pt = getattr(usage, "prompt_tokens", 0) or 0
            ct = getattr(usage, "completion_tokens", 0) or 0
            cached = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
            reasoning = getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", 0) or 0
            out = _normalize(resp.choices[0].message)
            finish = resp.choices[0].finish_reason
        cad = self.ledger.charge(pt, ct, page_key, cached_tokens=cached, reasoning_tokens=reasoning,
                                 rates=self.settings.vision.rates)
        out["usage"] = {"prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct,
                        "reasoning_tokens": reasoning, "cad": round(cad, 6), "retries": retries,
                        "seconds": round(time.time() - start, 2), "finish_reason": finish, "api": self.api}
        return out

    def _chat_kwargs(self, messages, tools, json_answer, key) -> Dict[str, Any]:
        v = self.settings.vision
        kwargs: Dict[str, Any] = {"model": v.deployment, "messages": messages,
                                  "max_completion_tokens": v.max_completion_tokens, "prompt_cache_key": key}
        # gpt-5.6-terra rejects function tools together with a reasoning effort on
        # /v1/chat/completions ("use /v1/responses or set reasoning_effort to none").
        if tools:
            kwargs["reasoning_effort"] = "none"
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif v.reasoning_effort:
            kwargs["reasoning_effort"] = v.reasoning_effort
        if v.temperature is not None:
            kwargs["temperature"] = v.temperature
        if json_answer and not tools:
            kwargs["response_format"] = {"type": "json_object"}
        return kwargs

    def _responses_kwargs(self, messages, tools, json_answer, key) -> Dict[str, Any]:
        v = self.settings.vision
        kwargs: Dict[str, Any] = {"model": v.deployment, "input": response_input(messages, self._reasoning),
                                  "max_output_tokens": v.max_completion_tokens, "prompt_cache_key": key,
                                  "store": False}
        if v.reasoning_effort:
            kwargs["reasoning"] = {"effort": v.reasoning_effort}
            kwargs["include"] = ["reasoning.encrypted_content"]
        if tools:
            kwargs["tools"] = [response_tool(t) for t in tools]
            kwargs["tool_choice"] = "auto"
        if v.temperature is not None:
            kwargs["temperature"] = v.temperature
        if json_answer and not tools:
            kwargs["text"] = {"format": {"type": "json_object"}}
        return kwargs


def parse_json_answer(text: str) -> Optional[dict]:
    """First JSON object in ``text`` (models sometimes wrap it in prose or fences)."""
    if not text:
        return None
    try:
        val = json.loads(text)
        return val if isinstance(val, dict) else None
    except ValueError:
        pass
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        val = json.loads(text[start:i + 1])
                        if isinstance(val, dict):
                            return val
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None
