import copy
import json
import os
from types import SimpleNamespace

import pytest

import config
from agent import loop
from agent.client import BudgetExceeded, Ledger, VisionClient, cache_key, parse_json_answer
from agent.verify import verify_answer
from page_source import open_page


class FakeSDK:
    """Plays back scripted assistant turns; records every request."""

    def __init__(self, turns, prompt_tokens=1000, completion_tokens=100, cached_tokens=0,
                 reasoning_tokens=0, failures=()):
        self.turns = list(turns)
        self.requests = []
        self.pt, self.ct, self.cached, self.reasoning = prompt_tokens, completion_tokens, cached_tokens, reasoning_tokens
        self.failures = list(failures)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": copy.deepcopy(kwargs["messages"])})
        if self.failures:
            raise self.failures.pop(0)
        turn = self.turns.pop(0) if self.turns else {"content": "{}"}
        calls = [SimpleNamespace(id=f"call{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                 for i, (n, a) in enumerate(turn.get("calls", []))]
        msg = SimpleNamespace(content=turn.get("content"), tool_calls=calls or None)
        usage = SimpleNamespace(prompt_tokens=self.pt, completion_tokens=self.ct,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=self.cached),
                                completion_tokens_details=SimpleNamespace(reasoning_tokens=self.reasoning))
        return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="stop")], usage=usage)


class FakeResponsesSDK:
    """The /v1/responses side: plays back scripted turns as output items; records every request.

    A turn is ``{"text": str, "calls": [(name, args)], "reasoning": bool}``; call ids are unique
    across turns, as Azure's are.
    """

    def __init__(self, turns, input_tokens=1000, output_tokens=100, cached_tokens=0, reasoning_tokens=0,
                 status="completed", incomplete_reason=None):
        self.turns = list(turns)
        self.requests = []
        self.it, self.ot, self.cached, self.reasoning = input_tokens, output_tokens, cached_tokens, reasoning_tokens
        self.status, self.incomplete_reason = status, incomplete_reason
        self.responses = SimpleNamespace(create=self._create)
        self._n = 0

    def _create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        self._n += 1
        turn = self.turns.pop(0) if self.turns else {"text": "{}"}
        output = []
        if turn.get("reasoning"):
            output.append({"type": "reasoning", "id": f"rs_{self._n}", "summary": [],
                           "encrypted_content": f"enc{self._n}"})
        if turn.get("text") is not None:
            output.append({"type": "message", "role": "assistant", "id": f"msg_{self._n}",
                           "content": [{"type": "output_text", "text": turn["text"]}]})
        for i, (name, args) in enumerate(turn.get("calls", [])):
            output.append({"type": "function_call", "id": f"fc_{self._n}_{i}", "call_id": f"call_{self._n}_{i}",
                           "name": name, "arguments": json.dumps(args)})
        usage = SimpleNamespace(input_tokens=self.it, output_tokens=self.ot,
                                input_tokens_details=SimpleNamespace(cached_tokens=self.cached),
                                output_tokens_details=SimpleNamespace(reasoning_tokens=self.reasoning))
        details = SimpleNamespace(reason=self.incomplete_reason) if self.incomplete_reason else None
        return SimpleNamespace(output=output, usage=usage, status=self.status, incomplete_details=details)


RATES = config.Rates(cached_input=0.29, uncached_input=3.51, output=16.85)
STEP_CAD = (1000 * 3.51 + 100 * 16.85) / 1e6  # one FakeSDK call, nothing cached


def _settings(api="chat", **caps):
    s = config.Settings()
    s.vision.deployment = "fake"
    s.vision.rates = RATES
    s.vision.api = api
    for k, v in caps.items():
        setattr(s.caps, k, v)
    return s


def _rate_limit_error():
    import httpx
    import openai

    req = httpx.Request("POST", "https://example.invalid/openai/v1/chat/completions")
    resp = httpx.Response(429, request=req, headers={"retry-after": "7"})
    return openai.RateLimitError("rate limited", response=resp, body=None)


def test_config_rates_and_caps_are_cad():
    s = config.Settings()
    # terra on Azure's CAD retail list (meters "5.6 terra ShortCo Cd Inp / Inp / Cd Wr / Opt Std Gl")
    assert (config.CAD_PER_M_INPUT, config.CAD_PER_M_CACHED_INPUT,
            config.CAD_PER_M_CACHE_WRITE, config.CAD_PER_M_OUTPUT) == (2.8075, 0.2807, 3.5094, 16.845)
    # chat (the default API): uncached input at the plain input rate, as Azure bills it
    assert (s.vision.rates.cached_input, s.vision.rates.uncached_input, s.vision.rates.output) == (0.2807, 2.8075, 16.845)
    assert (s.caps.max_cad_per_page, s.caps.max_cad_total) == (0.50, 150.0)
    assert s.vision.reasoning_effort == "low" and s.vision.temperature is None


def test_rates_follow_the_model_behind_the_deployment(monkeypatch):
    for k in ("AZURE_VISION_MODEL", "AZURE_VISION_API", "AZURE_VISION_CAD_PER_M_CACHED_INPUT",
              "AZURE_VISION_CAD_PER_M_UNCACHED_INPUT", "AZURE_VISION_CAD_PER_M_OUTPUT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "gpt-5.6-terra")
    v = config.load_settings().vision
    assert (v.model, v.api, v.rates_known) == ("gpt-5.6-terra", "chat", True)
    assert (v.rates.cached_input, v.rates.uncached_input, v.rates.output) == (0.2807, 2.8075, 16.845)
    # luna: the cheapest of the 5.6 series, a tenth of terra (Azure retail prices, CAD, 2026-11-19)
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "gpt-5.6-luna")
    monkeypatch.setenv("AZURE_VISION_API", "Responses")
    v = config.load_settings().vision
    assert (v.model, v.api) == ("gpt-5.6-luna", "responses")
    # on /responses Azure bills uncached input as a cache write (0.3509, not 0.2807): learning/21
    assert (v.rates.cached_input, v.rates.uncached_input, v.rates.output) == (0.0281, 0.3509, 1.6845)
    # a deployment with its own name: AZURE_VISION_MODEL names the model, else no rates are known
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "my-luna")
    assert config.load_settings().vision.rates_known is False
    monkeypatch.setenv("AZURE_VISION_MODEL", "gpt-5.6-luna")
    assert config.load_settings().vision.rates.output == 1.6845
    monkeypatch.setenv("AZURE_VISION_CAD_PER_M_OUTPUT", "9.5")
    assert config.load_settings().vision.rates.output == 9.5
    monkeypatch.setenv("AZURE_VISION_API", "assistants")
    with pytest.raises(ValueError):
        config.load_settings()


def test_settings_for_a_second_deployment(monkeypatch):
    monkeypatch.setenv("AZURE_VISION_CAD_PER_M_OUTPUT", "9.5")  # the first model's override only
    s = config.Settings()
    s.vision.deployment, s.vision.model, s.vision.api = "gpt-5.6-luna", "gpt-5.6-luna", "responses"
    t = config.with_deployment(s, "gpt-5.6-terra", api="Chat")
    assert (t.vision.deployment, t.vision.model, t.vision.api, t.vision.rates_known) == \
        ("gpt-5.6-terra", "gpt-5.6-terra", "chat", True)
    assert (t.vision.rates.cached_input, t.vision.rates.uncached_input, t.vision.rates.output) == (0.2807, 2.8075, 16.845)
    assert t.caps is s.caps and s.vision.deployment == "gpt-5.6-luna"  # the original is untouched
    on_responses = config.with_deployment(s, "gpt-5.6-terra").vision  # API defaults to the first's
    assert (on_responses.api, on_responses.rates.uncached_input) == ("responses", 3.5094)
    assert config.with_deployment(s, "my-terra").vision.rates_known is False
    with pytest.raises(ValueError):
        config.with_deployment(s, "gpt-5.6-terra", api="assistants")


def test_responses_api_bills_uncached_input_as_a_cache_write(monkeypatch):
    """Azure's bill by meter (2026-11-20 and 11-27, learning/21): on /responses every uncached input token is on
    the "Cd Wr" (cache write) meter, on /chat on the "Inp" meter. Cached input and output are the same on both."""
    for k in ("AZURE_VISION_MODEL", "AZURE_VISION_CAD_PER_M_CACHED_INPUT",
              "AZURE_VISION_CAD_PER_M_UNCACHED_INPUT", "AZURE_VISION_CAD_PER_M_OUTPUT"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AZURE_VISION_DEPLOYMENT", "gpt-5.6-luna")
    monkeypatch.setenv("AZURE_VISION_API", "responses")
    assert config.load_settings().vision.rates.uncached_input == 0.3509
    monkeypatch.setenv("AZURE_VISION_API", "chat")
    assert config.load_settings().vision.rates.uncached_input == 0.2807
    for model, api, uncached in (("gpt-5.6-terra", "responses", 3.5094), ("gpt-5.6-terra", "chat", 2.8075),
                                 ("gpt-5.6-luna", "responses", 0.3509), ("gpt-5.6-luna", "chat", 0.2807)):
        rates, known = config.rates_for(model, use_env=False, api=api)
        assert known and rates.uncached_input == uncached
    monkeypatch.setenv("AZURE_VISION_API", "responses")
    monkeypatch.setenv("AZURE_VISION_CAD_PER_M_UNCACHED_INPUT", "0.5")  # an explicit override still wins
    assert config.load_settings().vision.rates.uncached_input == 0.5


def test_two_clients_share_one_ledger_at_their_own_rates():
    luna = _settings()
    luna.vision.rates = config.Rates(cached_input=0.0281, uncached_input=0.3509, output=1.6845)
    a = VisionClient(luna, sdk_client=FakeSDK([{"content": "ok"}]))
    b = VisionClient(_settings(), sdk_client=FakeSDK([{"content": "ok"}]), ledger=a.ledger)
    a.complete([{"role": "user", "content": "hi"}], page_key="p#0")
    b.complete([{"role": "user", "content": "hi"}], page_key="p#0")
    luna_cad = (1000 * 0.3509 + 100 * 1.6845) / 1e6
    assert a.ledger is b.ledger and a.ledger.calls == 2
    assert a.ledger.cad == pytest.approx(luna_cad + STEP_CAD)
    assert a.ledger.page_cad["p#0"] == pytest.approx(luna_cad + STEP_CAD)


def test_live_client_refuses_a_model_without_rates():
    s = _settings()
    s.vision.endpoint, s.vision.key, s.vision.rates_known = "https://x.invalid", "k", False
    with pytest.raises(RuntimeError, match="CAD rates"):
        VisionClient(s)


def test_ledger_prices_and_caps():
    led = Ledger(RATES, max_cad_total=0.02, max_cad_per_page=0.01)
    assert led.charge(1000, 100, "p") == pytest.approx(STEP_CAD)
    led.check("p")
    led.charge(1000, 100, "p")
    with pytest.raises(BudgetExceeded):
        led.check("p")


def test_ledger_prices_cached_input_and_counts_reasoning():
    led = Ledger(RATES, max_cad_total=10, max_cad_per_page=10)
    cad = led.charge(10000, 500, "p", cached_tokens=8000, reasoning_tokens=300)
    assert cad == pytest.approx((8000 * 0.29 + 2000 * 3.51 + 500 * 16.85) / 1e6)
    s = led.summary()
    assert (s["cached_tokens"], s["output_tokens"], s["reasoning_tokens"]) == (8000, 500, 300)


def test_request_carries_cache_key_and_reasoning_effort_not_temperature():
    sdk = FakeSDK([{"content": "ok"}], cached_tokens=600, reasoning_tokens=40)
    client = VisionClient(_settings(), sdk_client=sdk, run_id="run1")
    out = client.complete([{"role": "user", "content": "hi"}], page_key="UHN-000015.pdf#0")
    req = sdk.requests[0]
    assert req["prompt_cache_key"] == "run1-UHN-000015.pdf#0"
    assert req["reasoning_effort"] == "low" and "temperature" not in req
    assert out["usage"]["cached_tokens"] == 600 and out["usage"]["reasoning_tokens"] == 40
    assert len(cache_key("r" * 40, "x" * 80)) <= 64


def test_tool_calls_drop_reasoning_effort():
    sdk = FakeSDK([{"content": "ok"}])
    client = VisionClient(_settings(), sdk_client=sdk, run_id="run1")
    client.complete([{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "submit", "parameters": {}}}])
    assert sdk.requests[0]["reasoning_effort"] == "none"
    assert sdk.requests[0]["tools"][0]["function"]["name"] == "submit"


def test_rate_limit_is_retried_with_retry_after():
    waits = []
    sdk = FakeSDK([{"content": "ok"}], failures=[_rate_limit_error(), _rate_limit_error()])
    client = VisionClient(_settings(), sdk_client=sdk, sleep=waits.append)
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out["content"] == "ok" and out["usage"]["retries"] == 2 and len(sdk.requests) == 3
    assert all(7 <= w < 7.5 for w in waits)
    assert client.ledger.calls == 1


def test_short_retry_after_still_backs_off():
    # UHN-000120: a short Retry-After let 6 retries end inside 41 s while the token window was full
    import httpx
    import openai

    req = httpx.Request("POST", "https://example.invalid/openai/v1/chat/completions")
    short = lambda: openai.RateLimitError("rate limited", body=None,  # noqa: E731
                                          response=httpx.Response(429, request=req, headers={"retry-after": "1"}))
    waits = []
    sdk = FakeSDK([{"content": "ok"}], failures=[short() for _ in range(4)])
    client = VisionClient(_settings(), sdk_client=sdk, sleep=waits.append)
    client.complete([{"role": "user", "content": "hi"}])
    assert [int(w) for w in waits] == [2, 4, 8, 16]


def test_rate_limit_gives_up_after_max_retries():
    sdk = FakeSDK([], failures=[_rate_limit_error()] * 5)
    client = VisionClient(_settings(max_retries=2), sdk_client=sdk, sleep=lambda s: None)
    with pytest.raises(Exception):
        client.complete([{"role": "user", "content": "hi"}])
    assert len(sdk.requests) == 3 and client.ledger.calls == 0


def test_bad_request_is_not_retried():
    sdk = FakeSDK([], failures=[ValueError("bad"), ValueError("bad")])
    client = VisionClient(_settings(), sdk_client=sdk, sleep=lambda s: None)
    with pytest.raises(ValueError):
        client.complete([{"role": "user", "content": "hi"}])
    assert len(sdk.requests) == 1


TOOLS = [{"type": "function", "function": {"name": "submit", "description": "Submit.",
                                           "parameters": {"type": "object", "properties": {"answer": {"type": "object"}},
                                                          "required": ["answer"]}}}]


def test_responses_request_shape():
    sdk = FakeResponsesSDK([{"calls": [("submit", {"answer": {}})]}])
    client = VisionClient(_settings(api="responses"), sdk_client=sdk, run_id="run1")
    client.complete([{"role": "system", "content": "sys"},
                     {"role": "user", "content": [{"type": "text", "text": "look"},
                                                  {"type": "image_url", "image_url": {"url": "data:x", "detail": "high"}}]}],
                    tools=TOOLS, page_key="p#0", cache_scope="extract_all")
    req = sdk.requests[0]
    assert "messages" not in req and "reasoning_effort" not in req and "max_completion_tokens" not in req
    assert req["input"][0] == {"role": "system", "content": "sys"}
    assert req["input"][1]["content"] == [{"type": "input_text", "text": "look"},
                                          {"type": "input_image", "image_url": "data:x", "detail": "high"}]
    # flat function tools; strict off (Responses defaults to strict, which our open schemas fail)
    assert req["tools"] == [{"type": "function", "name": "submit", "description": "Submit.", "strict": False,
                             "parameters": TOOLS[0]["function"]["parameters"]}]
    # the point of the Responses API: tool steps keep their reasoning effort
    assert req["reasoning"] == {"effort": "low"} and req["include"] == ["reasoning.encrypted_content"]
    assert req["store"] is False and req["prompt_cache_key"] == "run1-extract_all"
    assert req["max_output_tokens"] == 4000 and req["tool_choice"] == "auto"


def test_responses_output_is_normalized_and_charged():
    sdk = FakeResponsesSDK([{"reasoning": True, "text": "zooming", "calls": [("view_tile", {"cells": "A1"})]}],
                           cached_tokens=600, reasoning_tokens=40)
    client = VisionClient(_settings(api="responses"), sdk_client=sdk)
    out = client.complete([{"role": "user", "content": "hi"}], tools=TOOLS, page_key="p#0")
    assert out["content"] == "zooming"
    assert out["tool_calls"] == [{"id": "call_1_0", "name": "view_tile", "arguments": '{"cells": "A1"}'}]
    u = out["usage"]
    assert (u["prompt_tokens"], u["cached_tokens"], u["completion_tokens"], u["reasoning_tokens"]) == (1000, 600, 100, 40)
    assert u["finish_reason"] == "tool_calls" and u["api"] == "responses"
    assert u["cad"] == pytest.approx((600 * 0.29 + 400 * 3.51 + 100 * 16.85) / 1e6)


def test_responses_json_answer_and_incomplete_reason():
    sdk = FakeResponsesSDK([{"text": '{"a": 1}'}], status="incomplete", incomplete_reason="max_output_tokens")
    client = VisionClient(_settings(api="responses"), sdk_client=sdk)
    out = client.complete([{"role": "user", "content": "Answer with JSON."}], json_answer=True)
    assert sdk.requests[0]["text"] == {"format": {"type": "json_object"}} and "tools" not in sdk.requests[0]
    assert out["usage"]["finish_reason"] == "max_output_tokens" and parse_json_answer(out["content"]) == {"a": 1}


def test_responses_run_task_replays_reasoning_and_tool_outputs(sheet, tmp_path):
    sdk = FakeResponsesSDK([
        {"reasoning": True, "calls": [("view_tile", {"cells": "I9:J10"}), ("pdf_text", {"cells": "I9:J10"})]},
        {"reasoning": True, "text": "", "calls": [("submit", {"answer": {"document_number": "A-101"}})]},
    ])
    client = VisionClient(_settings(api="responses"), sdk_client=sdk, run_id="run1")
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=5)
    assert res.status == "submitted" and res.answer["document_number"] == "A-101"
    assert res.cad == pytest.approx(2 * STEP_CAD)
    first, second = sdk.requests[0]["input"], sdk.requests[1]["input"]
    # append-only, so the cached prefix holds across steps
    assert second[:len(first)] == first
    tail = second[len(first):]
    # the step's reasoning goes back (encrypted, store=false) right before its function calls
    assert tail[0] == {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc1"}
    assert [t.get("call_id") for t in tail[1:3]] == ["call_1_0", "call_1_1"]
    assert all(t["type"] == "function_call" for t in tail[1:3])
    outputs = [t for t in tail if t.get("type") == "function_call_output"]
    assert [o["call_id"] for o in outputs] == ["call_1_0", "call_1_1"] and "A-101" in outputs[1]["output"]
    images = [t for t in tail if t.get("role") == "user"]
    assert any(part["type"] == "input_image" for part in images[0]["content"])


def test_responses_drop_an_empty_assistant_turn(sheet, tmp_path):
    # the chat path sends "" back (CNT-09128); a Responses input item with no text is just left out
    sdk = FakeResponsesSDK([{"text": ""}, {"calls": [("submit", {"answer": {"document_number": "A-101"}})]}])
    client = VisionClient(_settings(api="responses"), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=5)
    assert res.status == "submitted"
    assert not any(t.get("role") == "assistant" for t in sdk.requests[1]["input"])
    assert sdk.requests[1]["input"][-1] == {"role": "user", "content": "Call a tool, or call submit with your answer."}


def test_parse_cells():
    assert loop.parse_cells("A1") == pytest.approx([0, 0, 0.1, 0.1])
    assert loop.parse_cells("H9:J10") == pytest.approx([0.7, 0.8, 1.0, 1.0])
    with pytest.raises(ValueError):
        loop.parse_cells("K1")


def test_parse_json_answer_from_prose():
    assert parse_json_answer('Sure: ```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert parse_json_answer("nothing") is None


def test_title_block_task_runs_tools_and_submits(sheet, tmp_path):
    sdk = FakeSDK([
        {"calls": [("view_tile", {"cells": "I9:J10"}), ("pdf_text", {"cells": "I9:J10"})]},
        {"calls": [("submit", {"answer": {"document_number": "A-101", "title": None}})]},
    ])
    client = VisionClient(_settings(), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=5)
        assert verify_answer(res.answer, p)["document_number"] == "printed"
    assert res.status == "submitted" and res.steps == 2
    assert res.answer["document_number"] == "A-101"
    assert res.cad == pytest.approx(2 * STEP_CAD)
    # every step resends the same prefix, under one cache key, and only appends
    first, second = sdk.requests[0]["messages"], sdk.requests[1]["messages"]
    assert second[:len(first)] == first
    assert sdk.requests[0]["tools"] == sdk.requests[1]["tools"]
    assert sdk.requests[0]["prompt_cache_key"] == sdk.requests[1]["prompt_cache_key"]
    # the task text is in the system message; the sheet's first message ends with the overview + BEGIN
    assert "Task: read the title block" in first[0]["content"]
    assert first[1]["content"][-2]["type"] == "image_url" and first[1]["content"][-1]["text"] == loop.prompts.BEGIN
    # the second request carries the tile image and the pdf_text result
    tool_msgs = [m for m in second if m["role"] == "tool"]
    assert "A-101" in tool_msgs[1]["content"]
    assert any(isinstance(m["content"], list) and any(p.get("type") == "image_url" for p in m["content"])
               for m in second if m["role"] == "user")
    lines = open(tmp_path / "run" / "audit.jsonl", encoding="utf-8").read().splitlines()
    assert json.loads(lines[0])["event"] == "start" and json.loads(lines[-1])["status"] == "submitted"
    assert len(os.listdir(tmp_path / "run" / "images")) >= 2


def test_every_sheet_of_a_task_shares_one_cached_prefix_and_key(sheet, tmp_path):
    # tools + system + task text are the same tokens on every sheet, sent under one cache key per
    # task, so Azure reads them from the cache from the second sheet on (not only within a sheet)
    sdk = FakeSDK([{"calls": [("submit", {"answer": {"document_number": "A-101"}})]}] * 2)
    client = VisionClient(_settings(), sdk_client=sdk, run_id="run1")
    with open_page(sheet) as p:
        loop.run_task(client, p, "extract_all", str(tmp_path / "a"), max_steps=5, text_digest="GENERAL NOTES")
        loop.run_task(client, p, "extract_all", str(tmp_path / "b"), max_steps=5)
    a, b = sdk.requests
    assert a["messages"][0] == b["messages"][0] and a["tools"] == b["tools"]
    assert a["prompt_cache_key"] == b["prompt_cache_key"] == "run1-extract_all"
    # the evidence map is not asked for: the code measures evidence itself (extract/evidence.py)
    assert '"evidence"' not in loop.prompts.EXTRACT_ALL
    # the ledger still charges each call to its own page
    assert client.ledger.page_cad and all(k.endswith("#0") for k in client.ledger.page_cad)


def test_the_agent_is_not_shown_the_file_name(sheet, tmp_path):
    # STM-0219 / OLF-0114 / HA-0060 (scans): the agent wrote the file name, our filing ID, as the Document #;
    # STM-0219 prints LAYOUT # A11685 and no "STM-0219" anywhere (2026-11-28, learning/24). The file name is
    # not on the sheet, so the agent does not get it; the audit log still records it.
    sdk = FakeSDK([{"content": json.dumps({"document_number": "A-101"})}])
    client = VisionClient(_settings(), sdk_client=sdk, run_id="run1")
    with open_page(sheet) as p:
        loop.run_task(client, p, "extract_all", str(tmp_path / "a"), max_steps=5)
    sent = json.dumps(sdk.requests[0]["messages"])
    assert "sheet.pdf" not in sent and "Sheet:" in sent
    audit = open(os.path.join(str(tmp_path / "a"), "audit.jsonl"), encoding="utf-8").read()
    assert "sheet.pdf" in audit


def test_extract_prompt_reads_the_as_built_stamp_and_the_project_number_box():
    # UHN-000098: the agent gave the row's "Issued for Construction" as the stamp and missed the contractor's
    # AS-BUILT box; UHN-000109 / 114 / 115: it took the room "10-715" from the title "10-715 BAS UPGRADE"
    # instead of the PROJECT NUMBER box (232418). Both checked on the drawings, 2026-11-28.
    p = " ".join(loop.prompts.EXTRACT_ALL.split())
    assert "AS-BUILT stamp" in p and "general notes" in p.lower()
    assert "PROJECT NUMBER" in p and "10-715 BAS UPGRADE" in p
    # DMS-00202: a black filing sticker "DMS-00202" on the scan, the sheet's own number PAGE NO. 1; MEX-04104:
    # sticker "MEX-04104", sheet number AA-01 (learning/24)
    assert "filing sticker" in p and "DMS-00202" in p
    # Blue Imp layouts (learning/25): the number is the LAYOUT #, the title the large rotated view name at the
    # right edge ("PILE / CHANNEL"), the stamp "PRELIMINARY / NOT FOR CONSTRUCTION" both lines
    assert "LAYOUT #" in p and "rotated" in p and "whole wording" in p


def test_extract_prompt_issue_date_contractor_authors_and_wrapped_revision_rows():
    # Checked on the drawings, 2026-12-03 (SO-20260396 after QC, and UHN):
    # GEN-07272 prints DATE 2023/06/26 and DATE PRINTED 2024/02/07: the agent took DATE PRINTED (31 toh sheets);
    # UHN-000078 / 083 / 086: the ATCO plot stamp "2025-10-08 4:25:29 PM" became the issue date. A plot date is
    # not always a print stamp: UHN-000102's only title-block date is "Plot Date: JUNE 4, 2024", Echo's Creation
    # Date; a first version of this rule ("PLOT DATE is never the issue date") blanked it (live, 2026-12-03).
    p = " ".join(loop.prompts.EXTRACT_ALL.split())
    assert "time of day" in p and "issue date is DATE" in p and "DATE PRINTED / PRINT DATE / PLOT DATE box" in p
    # ... and naming PLOT DATE made the agent distrust a plot date that is the only one (UHN-000103 / 104 / 106:
    # "June 4, 2024 is labelled Plot Date", second live run): said outright
    assert "a PLOT DATE when that is the title block's only date" in p
    # GEN-07245..07264: Bradford's logo under CONTRACTOR was skipped (the prompt named architects, engineers and
    # consultants only); Echo credits contractors as authors in 47 of 71 orgs
    assert "contractor" in p and "CONTRACTOR label" in p and "the last one too" in p
    # GEN-07245 / 07248: row 10 "ISSUED FOR RECORD DRAWING AS PER" wraps to "PROVIDED AS-BUILTS BY CONTRACTOR";
    # the agent returned only the second line
    assert "wraps onto a second line" in p and "PROVIDED AS-BUILTS BY CONTRACTOR" in p


def test_symbol_count_marks_candidates_and_verifies(sheet, tmp_path):
    sdk = FakeSDK([
        {"calls": [("find_candidates", {"box": [0.1, 0.65, 0.65, 0.85]})]},
        {"calls": [("add_marks", {"label": "SYM", "candidate_ids": [1, 2, 3, 4, 5]})]},
        {"calls": [("remove_marks", {"mark_ids": [5]}), ("view_marks", {"box": [0, 0.5, 1, 1]})]},
        {"calls": [("submit", {"answer": {"item": "SYM", "count": 4}})]},
    ])
    client = VisionClient(_settings(), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "symbol_count", str(tmp_path / "run"), item="SYM", max_steps=6)
    assert res.status == "submitted"
    assert len(res.marks) == 4 and {m["label"] for m in res.marks} == {"SYM"}


def test_empty_reply_without_tools_is_sent_back_as_a_string(sheet, tmp_path):
    # CNT-09128, 2026-11-17: a 3-token reply with no text and no tool call was stored as
    # content=None; Azure refuses that on the next request ("expected a string, got null")
    sdk = FakeSDK([
        {"calls": [("view_tile", {"cells": "I9:J10"})]},
        {"content": ""},
        {"calls": [("submit", {"answer": {"document_number": "A-101"}})]},
    ])
    client = VisionClient(_settings(), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=5)
    assert res.status == "submitted"
    for req in sdk.requests:
        for m in req["messages"]:
            if m["role"] == "assistant" and not m.get("tool_calls"):
                assert isinstance(m["content"], str)


def test_coarse_tile_carries_a_note_and_a_sharp_one_does_not(sheet, tmp_path):
    with open_page(sheet) as p:
        coarse = loop.Session(p, str(tmp_path / "a"), tile_max_px=200).dispatch("view_tile", {})[0]
        sharp = loop.Session(p, str(tmp_path / "b")).dispatch("view_tile", {"cells": "I9:J10"})[0]
    assert coarse["dpi"] < loop.LOW_DPI and "smaller region" in coarse["note"]
    assert "note" not in sharp


def test_step_cap_stops_the_loop(sheet, tmp_path):
    sdk = FakeSDK([{"calls": [("view_tile", {"cells": "A1"})]}] * 10)
    client = VisionClient(_settings(), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=3)
    assert res.status == "max_steps" and len(sdk.requests) == 3


def test_page_budget_stops_the_loop(sheet, tmp_path):
    sdk = FakeSDK([{"calls": [("view_tile", {"cells": "A1"})]}] * 10)
    client = VisionClient(_settings(max_cad_per_page=0.01), sdk_client=sdk)
    with open_page(sheet) as p:
        res = loop.run_task(client, p, "title_block", str(tmp_path / "run"), max_steps=10)
    assert res.status == "budget" and len(sdk.requests) == 2


def test_unknown_tool_and_bad_args_are_reported_not_raised(sheet, tmp_path):
    with open_page(sheet) as p:
        s = loop.Session(p, str(tmp_path))
        assert "error" in s.dispatch("nope", {})[0]
        assert "error" in s.dispatch("view_tile", {"cells": "Z99"})[0]


def test_verify_marks_unprinted_values(sheet):
    with open_page(sheet) as p:
        v = verify_answer({"document_number": "A-999", "title": None}, p)
    assert v["document_number"] == "not_printed" and v["title"] == "empty"
