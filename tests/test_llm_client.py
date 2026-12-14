"""OpenRouter client: retry policy, preflight, forced routing, response checks. No network."""

import json

import httpx
import pytest

from frozen.llm.client import (
    MAX_BUDGET_WAITS,
    MAX_RETRIES,
    PREFLIGHT_POLL,
    PREFLIGHT_WAIT,
    OpenRouterChat,
    SelfHostedChat,
    UnsupportedParameters,
    backoff,
    classify,
    is_provider,
    missing_parameters,
    parse_body,
    required_parameters,
    self_hosted_body,
)

MODEL = "qwen/qwen3.7-flash"
PROVIDER = "alibaba"
MESSAGES = [{"role": "user", "content": "hi"}]


def ok_body(content="{}", model=MODEL, **message):
    return {"model": model, "provider": "Alibaba",
            "choices": [{"finish_reason": "stop",
                         "message": {"role": "assistant", "content": content, **message}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12,
                      "completion_tokens_details": {"reasoning_tokens": 3}, "cost": 1e-5}}


class Script:
    """MockTransport handler: answers each request with the next scripted item."""

    def __init__(self, *items):
        self.items = list(items)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def chat(script: Script, sleeps: list | None = None) -> OpenRouterChat:
    sleeps = [] if sleeps is None else sleeps
    return OpenRouterChat("k", transport=httpx.MockTransport(script), sleep=sleeps.append)


# --- classify / backoff -------------------------------------------------------

@pytest.mark.parametrize("outcome, verdict", [
    (429, "retry"), (502, "retry"), (503, "retry"), (504, "retry"),
    (400, "request"), (413, "request"), (422, "request"),
    (401, "infra"), (402, "infra"), (404, "infra"), (500, "infra"),
    (httpx.ConnectError("x"), "retry"), (httpx.RemoteProtocolError("x"), "retry"),
    (httpx.ReadTimeout("x"), "timeout"), (httpx.ConnectTimeout("x"), "timeout"),
    (httpx.PoolTimeout("x"), "timeout"),
    (ValueError("x"), "infra"),
])
def test_classify(outcome, verdict):
    assert classify(outcome) == verdict


def test_backoff_honours_retry_after_seconds_capped_else_triples_from_5s():
    assert backoff(1, "7") == 7.0
    assert backoff(1, "9999") == 120.0
    assert backoff(1, "Wed, 21 Oct 2026 07:28:00 GMT") == 5.0  # dates fall back
    assert [backoff(n, None) for n in (1, 2, 3, 4)] == [5.0, 15.0, 45.0, 120.0]


# --- retry loop ---------------------------------------------------------------

def test_503_then_200_succeeds_after_one_retry():
    script = Script(httpx.Response(503), httpx.Response(200, json=ok_body("hello")))
    sleeps = []
    out = chat(script, sleeps)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error is None and out.content == "hello"
    assert len(script.requests) == 2 and sleeps == [5.0]


def test_429_waits_for_retry_after():
    script = Script(httpx.Response(429, headers={"retry-after": "5"}),
                    httpx.Response(200, json=ok_body()))
    sleeps = []
    chat(script, sleeps)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert sleeps == [5.0]


def test_retries_run_out_as_infra():
    script = Script(*[httpx.Response(503, text="busy")] * (MAX_RETRIES + 1))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "infra" and "503" in out.error
    assert len(script.requests) == MAX_RETRIES + 1


def test_connection_error_is_retried():
    script = Script(httpx.ConnectError("reset"), httpx.Response(200, json=ok_body()))
    assert chat(script)(MESSAGES, model=MODEL, provider=PROVIDER).error is None


BUDGET_402 = '{"error":{"code":402,"message":"in_flight_budget_exhausted"}}'


def test_in_flight_budget_402_is_waited_out_beyond_the_retry_limit():
    script = Script(*[httpx.Response(402, text=BUDGET_402, headers={"retry-after": "3"})]
                    * (MAX_RETRIES + 2), httpx.Response(200, json=ok_body()))
    sleeps = []
    assert chat(script, sleeps)(MESSAGES, model=MODEL, provider=PROVIDER).error is None
    assert sleeps == [3.0] * (MAX_RETRIES + 2)


def test_in_flight_budget_waits_run_out_as_infra():
    script = Script(*[httpx.Response(402, text=BUDGET_402)] * (MAX_BUDGET_WAITS + 1))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "infra" and len(script.requests) == MAX_BUDGET_WAITS + 1


def test_other_402_fails_at_once():
    script = Script(httpx.Response(402, text='{"error":{"message":"weight_exceeds_budget"}}'))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "infra" and len(script.requests) == 1


def test_timeout_is_never_retried():
    script = Script(httpx.ReadTimeout("slow"), httpx.Response(200, json=ok_body()))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "timeout"
    assert len(script.requests) == 1


@pytest.mark.parametrize("status", [400, 413, 422])
def test_an_invalid_request_is_the_callers_fault_and_never_retried(status):
    script = Script(httpx.Response(status, text="Input should be a valid dictionary"))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "request" and "valid dictionary" in out.error
    assert len(script.requests) == 1


def test_other_4xx_is_infra_at_once_with_the_body():
    script = Script(httpx.Response(404, text="No endpoints found"))
    out = chat(script)(MESSAGES, model=MODEL, provider=PROVIDER)
    assert out.error_kind == "infra" and "No endpoints found" in out.error
    assert len(script.requests) == 1


# --- request body -------------------------------------------------------------

def test_pinned_provider_is_the_only_one_and_require_parameters_is_forced():
    script = Script(httpx.Response(200, json=ok_body()))
    chat(script)(MESSAGES, model=MODEL, provider=PROVIDER, temperature=0,
                 tools=[{"type": "function"}])
    sent = json.loads(script.requests[0].content)
    assert sent == {"model": MODEL, "temperature": 0, "tools": [{"type": "function"}],
                    "messages": MESSAGES,
                    "provider": {"only": [PROVIDER], "allow_fallbacks": False,
                                 "require_parameters": True}}


# --- response checks ----------------------------------------------------------

def test_parse_body_keeps_reply_tool_calls_reasoning_and_who_served_it():
    call = {"id": "c1", "type": "function", "function": {"name": "craft", "arguments": "{}"}}
    out = parse_body(ok_body(None, tool_calls=[call], reasoning="hmm"), MODEL, PROVIDER)
    assert out.error is None
    assert out.tool_calls == (call,) and out.reasoning == "hmm" and out.content is None
    assert (out.provider, out.model, out.finish_reason) == ("Alibaba", MODEL, "stop")


@pytest.mark.parametrize("body, needle", [
    ({"model": MODEL, "choices": []}, "no choices"),
    ({"error": {"code": 502, "message": "upstream"}}, "upstream"),
    (ok_body(model="qwen/other"), "served model"),
    ({**ok_body(), "provider": "DeepInfra"}, "pinned 'alibaba'"),
    ({**ok_body(), "choices": [{"error": {"message": "boom"}, "message": {}}]}, "boom"),
    ([], "not a JSON object"),
])
def test_bad_200_bodies_are_infra(body, needle):
    out = parse_body(body, MODEL, PROVIDER)
    assert out.error_kind == "infra" and needle in out.error


# --- preflight ----------------------------------------------------------------

ALIBABA = {"provider_name": "Alibaba", "tag": "alibaba", "supported_parameters": [
    "reasoning", "max_tokens", "temperature", "response_format", "tools", "tool_choice"]}


@pytest.mark.parametrize("params, needed", [
    ({"model": MODEL, "temperature": 0}, {"temperature"}),
    ({"model": MODEL, "response_format": {"type": "json_object"}}, {"response_format"}),
    ({"model": MODEL, "response_format": {"type": "json_schema", "json_schema": {}}},
     {"response_format", "structured_outputs"}),
    ({"model": MODEL, "tools": [], "tool_choice": "required", "reasoning": {"effort": "medium"}},
     {"tools", "tool_choice", "reasoning"}),
    ({"model": MODEL, "provider": PROVIDER}, set()),
    # no endpoint lists cache_control, so needing it would fail every Anthropic preflight
    ({"model": MODEL, "cache_control": {"type": "ephemeral", "ttl": "1h"}}, set()),
])
def test_required_parameters(params, needed):
    assert required_parameters(params) == needed


def test_missing_parameters_needs_one_endpoint_with_everything():
    other = {"supported_parameters": ["structured_outputs", "response_format"]}
    assert missing_parameters({"response_format", "temperature"}, [ALIBABA, other]) is None
    # Split across endpoints isn't enough: require_parameters routes to a single one.
    assert missing_parameters({"structured_outputs", "temperature"}, [ALIBABA, other]) in (
        {"structured_outputs"}, {"temperature"})
    assert missing_parameters({"temperature"}, []) == {"temperature"}


def endpoints_response(*endpoints):
    return httpx.Response(200, json={"data": {"endpoints": list(endpoints)}})


def test_check_supported_rejects_json_schema_without_structured_outputs():
    script = Script(endpoints_response(ALIBABA))
    with pytest.raises(UnsupportedParameters, match="structured_outputs"):
        chat(script).check_supported(
            {"model": MODEL, "provider": PROVIDER,
             "response_format": {"type": "json_schema", "json_schema": {}}})
    assert script.requests[0].url.path == f"/api/v1/models/{MODEL}/endpoints"


def test_check_supported_accepts_json_object():
    script = Script(endpoints_response(ALIBABA))
    chat(script).check_supported(
        {"model": MODEL, "provider": PROVIDER, "temperature": 0,
         "response_format": {"type": "json_object"}})


def test_check_supported_looks_only_at_the_pinned_provider():
    other = {"provider_name": "DeepInfra", "tag": "deepinfra/bf16",
             "supported_parameters": ["temperature", "tools", "reasoning"]}
    script = Script(endpoints_response(other, {**ALIBABA, "supported_parameters": []}))
    with pytest.raises(UnsupportedParameters, match="temperature"):
        chat(script).check_supported({"model": MODEL, "provider": PROVIDER, "temperature": 0})
    script = Script(endpoints_response(other))
    with pytest.raises(UnsupportedParameters, match="no endpoint from provider 'alibaba'"):
        chat(script).check_supported({"model": MODEL, "provider": PROVIDER, "temperature": 0})
    script = Script(endpoints_response(other))  # a variant tag still counts as its provider
    chat(script).check_supported({"model": MODEL, "provider": "deepinfra", "temperature": 0})


@pytest.mark.parametrize("served, provider, ok", [
    ("Alibaba", "alibaba", True),
    ("Amazon Bedrock", "amazon-bedrock", True),
    ("DeepInfra", "alibaba", False),
    (None, "alibaba", False),
])
def test_is_provider_matches_served_name_to_slug(served, provider, ok):
    assert is_provider(served, provider) is ok


def test_credits_left_is_bought_minus_used():
    script = Script(httpx.Response(200, json={"data": {"total_credits": 35, "total_usage": 33.25}}))
    assert chat(script).credits_left() == 1.75
    assert script.requests[0].url.path.endswith("/credits")


# --- our own vLLM server (ADR-0016) ---------------------------------------------

LFM = "liquid/lfm-3-1.7b"


def vllm_body(**message):
    """What vLLM returns: no provider, reasoning under `reasoning_content`, no cost."""
    return {"model": LFM, "choices": [{"finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "reasoning_content": "think",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "inventory", "arguments": "{}"}}],
                **message}}],
            "usage": {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}}


def test_self_hosted_body_drops_routing_maps_effort_and_caps_like_liquid():
    params = {"model": LFM, "provider": "self", "temperature": 0, "tools": [],
              "reasoning": {"effort": "medium"}}
    body = self_hosted_body(MESSAGES, params)
    assert body == {"model": LFM, "temperature": 0, "tools": [], "reasoning_effort": "medium",
                    "max_tokens": 8192, "messages": MESSAGES}
    assert self_hosted_body(MESSAGES, {**params, "max_tokens": 100})["max_tokens"] == 100


def test_self_hosted_call_reads_vllm_reply_and_prices_it_at_liquid_rates():
    """The real call path: preflight against /models, then one chat call."""
    script = Script(httpx.Response(200, json={"data": [{"id": LFM}]}),
                    httpx.Response(200, json=vllm_body()))
    client = SelfHostedChat("k", base_url="http://gpu/v1", transport=httpx.MockTransport(script))
    client.check_supported({"model": LFM, "provider": "self"})
    c = client(MESSAGES, model=LFM, provider="self", reasoning={"effort": "medium"})
    assert c.error is None and c.provider == "self" and c.reasoning == "think"
    assert c.tool_calls[0]["function"]["name"] == "inventory"
    assert c.usage["cost"] == pytest.approx(0.28)  # 1M in at $0.08 + 1M out at $0.20
    sent = json.loads(script.requests[1].content)
    assert "provider" not in sent and sent["reasoning_effort"] == "medium"


def test_self_hosted_preflight_fails_when_the_model_isnt_served():
    script = Script(httpx.Response(200, json={"data": [{"id": "LiquidAI/LFM3-1.7B"}]}))
    client = SelfHostedChat("k", base_url="http://gpu/v1", transport=httpx.MockTransport(script))
    with pytest.raises(UnsupportedParameters, match="not served"):
        client.check_supported({"model": LFM, "provider": "self"})


def test_self_hosted_still_rejects_a_different_served_model():
    script = Script(httpx.Response(200, json={**vllm_body(), "model": "other"}))
    client = SelfHostedChat("k", base_url="http://gpu/v1", transport=httpx.MockTransport(script))
    assert client(MESSAGES, model=LFM, provider="self").error_kind == "infra"


# --- our own server: a pod outage is waited out, not fatal -------------------------------

def self_hosted(script: Script, sleeps: list) -> SelfHostedChat:
    return SelfHostedChat("k", base_url="http://gpu/v1", transport=httpx.MockTransport(script),
                          sleep=sleeps.append)


SERVED = httpx.Response(200, json={"data": [{"id": LFM}]})


def test_self_hosted_preflight_waits_out_a_pod_outage():
    """The 2026-12-14 outage: the RunPod proxy answered 404 for a while, then the pod was back."""
    script = Script(httpx.Response(404, text="Not Found"), httpx.ConnectError("refused"),
                    httpx.ReadTimeout("slow"), httpx.Response(502), SERVED)
    sleeps = []
    self_hosted(script, sleeps).check_supported({"model": LFM, "provider": "self"})
    assert sleeps == [PREFLIGHT_POLL] * 4


def test_self_hosted_preflight_gives_up_after_the_wait():
    polls = int(PREFLIGHT_WAIT / PREFLIGHT_POLL)
    script = Script(*[httpx.Response(404)] * (polls + 1))
    sleeps = []
    with pytest.raises(httpx.HTTPStatusError, match="404"):
        self_hosted(script, sleeps).check_supported({"model": LFM, "provider": "self"})
    assert sum(sleeps) == PREFLIGHT_WAIT and len(script.requests) == polls + 1


def test_self_hosted_preflight_fails_at_once_on_a_bad_key():
    sleeps = []
    with pytest.raises(httpx.HTTPStatusError, match="401"):
        self_hosted(Script(httpx.Response(401)), sleeps).check_supported(
            {"model": LFM, "provider": "self"})
    assert sleeps == []


def test_self_hosted_call_retries_a_proxy_404_but_openrouter_does_not():
    sleeps = []
    script = Script(httpx.Response(404, text="Not Found"), httpx.Response(200, json=vllm_body()))
    assert self_hosted(script, sleeps)(MESSAGES, model=LFM, provider="self").error is None
    assert sleeps == [5.0]
    once = Script(httpx.Response(404, text="Not Found"))
    assert chat(once)(MESSAGES, model=MODEL, provider=PROVIDER).error_kind == "infra"
    assert len(once.requests) == 1
