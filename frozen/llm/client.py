"""Our own OpenRouter chat client (ADR-0008).

It lives in `frozen/`, so the Meta Agent can't change timeouts, retries, routing or the
checks on what served a call. The caller picks the model and its provider (for the Task
Runner, the runner pins both: `frozen.runner.episode.TASK_RUNNER_MODEL` and
`TASK_RUNNER_PROVIDER`), the messages and the request parameters.

Every call either uses exactly the parameters asked for or fails with a clear reason:
- one provider is pinned on every request (`provider.only`, no fallbacks), so speed and
  behaviour don't change with OpenRouter's routing; `provider.require_parameters` is forced
- `check_supported` fails before a run if the pinned provider's endpoints don't support the
  parameters
- the served model and provider must be the requested ones
- a timeout is never retried; 429, 502-504 and connection errors are retried up to
  `MAX_RETRIES` times with a growing wait (5 s, 15 s, 45 s, 2 min: about 3.5 min in all), so a
  short outage or a rate limit doesn't end a run
- 402 `in_flight_budget_exhausted` (too much in flight for the account balance) is waited out,
  up to `MAX_BUDGET_WAITS` times: it clears as other calls finish. Other 402s fail.
- 400, 413 and 422 say the request itself is invalid (a malformed message, too long a
  context): error kind `request`, never retried. The caller built that request, so for the
  Task Runner it's the harness's fault, not infra. Every other failure is `infra`.

Failures don't raise: the call returns a `Completion` with `error_kind` set, so the
harness can map it to a run status without importing anything from `frozen/`.

`SelfHostedChat` is the same client for our own vLLM server (ADR-0016): provider `self`, no
OpenRouter routing, cost priced at Liquid's OpenRouter rates so it stays comparable. On our
own server a 404 is retried too (the RunPod proxy answers 404 while the pod is unreachable),
and its preflight waits up to `PREFLIGHT_WAIT` for the server instead of failing at once, so
a short pod outage doesn't end a session.
"""

import logging
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import httpx
from langfuse import get_client

log = logging.getLogger(__name__)

OPENROUTER_URL = "https://openrouter.ai/api/v1"
REQUEST_TIMEOUT = 120.0  # seconds to wait for a reply; a timeout ends the run as a model failure
CONNECT_TIMEOUT = 10.0
MAX_RETRIES = 4
RETRY_STATUSES = frozenset({429, 502, 503, 504})
REQUEST_STATUSES = frozenset({400, 413, 422})  # the request is invalid: the caller's fault
MAX_BACKOFF = 120.0
FIRST_BACKOFF = 5.0
MAX_BUDGET_WAITS = 20
BUDGET_EXHAUSTED = "in_flight_budget_exhausted"

ErrorKind = Literal["timeout", "infra", "request"]


@dataclass(frozen=True)
class Completion:
    """One model call: the reply, or why there isn't one."""

    content: str | None = None
    finish_reason: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    reasoning: str | None = None
    error: str | None = None
    error_kind: ErrorKind | None = None
    provider: str | None = None  # who actually served it
    model: str | None = None  # the model actually served
    usage: dict[str, Any] = field(default_factory=dict)


class UnsupportedParameters(Exception):
    """No endpoint of the model's pinned provider supports every parameter we would send."""


def classify(outcome: int | BaseException, body: str = "",
             retry: frozenset[int] = RETRY_STATUSES,
             ) -> Literal["retry", "wait", "timeout", "request", "infra"]:
    """What to do after a failed attempt: an HTTP status code (with its body) or the exception
    raised. `wait` is for the in-flight spending budget, which has its own, longer allowance.
    `retry` is the statuses worth another attempt."""
    if outcome == 402 and BUDGET_EXHAUSTED in body:
        return "wait"
    if isinstance(outcome, httpx.TimeoutException):
        return "timeout"  # checked first: httpx timeouts are also TransportErrors
    if isinstance(outcome, httpx.TransportError):
        return "retry"
    if isinstance(outcome, int) and outcome in retry:
        return "retry"
    if isinstance(outcome, int) and outcome in REQUEST_STATUSES:
        return "request"
    return "infra"


def backoff(attempt: int, retry_after: str | None) -> float:
    """Seconds to wait before retry number `attempt` (1-based): `Retry-After` seconds if given,
    else 5 s tripling each time; both capped at `MAX_BACKOFF`."""
    if retry_after is not None:
        try:
            return min(max(float(retry_after), 0.0), MAX_BACKOFF)
        except ValueError:
            pass  # an HTTP date; fall back to exponential
    return min(FIRST_BACKOFF * 3.0 ** (attempt - 1), MAX_BACKOFF)


def required_parameters(params: Mapping[str, Any]) -> set[str]:
    """OpenRouter `supported_parameters` names that the request parameters need."""
    needed: set[str] = set()
    for key, value in params.items():
        if key in ("model", "provider", "cache_control"):  # cache_control isn't listed per endpoint
            continue
        if key == "response_format":
            needed.add("response_format")
            if value.get("type") == "json_schema":
                needed.add("structured_outputs")
        else:
            needed.add(key)  # temperature, max_tokens, seed, tools, tool_choice, reasoning, ...
    return needed


def missing_parameters(needed: set[str], endpoints: list[dict[str, Any]]) -> set[str] | None:
    """None if some endpoint supports all of `needed`, else what the closest one lacks."""
    gaps = [needed - set(e.get("supported_parameters") or ()) for e in endpoints]
    if any(not gap for gap in gaps):
        return None
    return min(gaps, key=len) if gaps else needed


def serves(endpoint_tag: str, provider: str) -> bool:
    """Whether an endpoint (its OpenRouter `tag`, e.g. `deepinfra/bf16`) belongs to `provider`
    (a slug, e.g. `deepinfra`)."""
    return endpoint_tag.split("/")[0] == provider


def is_provider(served_name: str | None, provider: str) -> bool:
    """Whether the provider name in a response (e.g. `Amazon Bedrock`) is the slug we pinned
    (`amazon-bedrock`)."""
    return served_name is not None and served_name.lower().replace(" ", "-") == provider


def parse_body(body: Any, requested_model: str, requested_provider: str,
               check_provider: bool = True) -> Completion:
    """A 200 response body -> Completion. Missing choices or a different model or provider is
    infra. Our own server names no provider, so `check_provider=False` skips that check."""
    if not isinstance(body, dict):
        return Completion(error=f"response is not a JSON object: {body!r}", error_kind="infra")
    provider, model = body.get("provider"), body.get("model")
    usage = body.get("usage") or {}
    choices = body.get("choices") or []
    if not choices:
        return Completion(error=f"no choices in response: {body.get('error', body)!r}",
                          error_kind="infra", provider=provider, model=model, usage=usage)
    if model != requested_model:
        return Completion(error=f"served model {model!r}, requested {requested_model!r}",
                          error_kind="infra", provider=provider, model=model, usage=usage)
    if check_provider and not is_provider(provider, requested_provider):
        return Completion(error=f"served by {provider!r}, pinned {requested_provider!r}",
                          error_kind="infra", provider=provider, model=model, usage=usage)
    choice = choices[0]
    if choice.get("error"):
        return Completion(error=f"provider error: {choice['error']!r}", error_kind="infra",
                          provider=provider, model=model, usage=usage)
    message = choice.get("message") or {}
    return Completion(
        content=message.get("content"),
        finish_reason=choice.get("finish_reason"),
        tool_calls=tuple(message.get("tool_calls") or ()),
        reasoning=message.get("reasoning") or message.get("reasoning_content"),  # vLLM: either
        provider=provider or requested_provider,
        model=model,
        usage=usage,
    )


def request_body(messages: list[dict], params: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON we POST. `params["provider"]` is a provider slug; only that provider may serve
    the call, and it must support every parameter."""
    provider = {"only": [params["provider"]], "allow_fallbacks": False,
                "require_parameters": True}
    return {**params, "messages": messages, "provider": provider}


class OpenRouterChat:
    """Callable chat client: `chat(messages, model=..., provider=..., temperature=..., ...)
    -> Completion`. `provider` is an OpenRouter provider slug, e.g. `liquid`."""

    retry_statuses = RETRY_STATUSES

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OPENROUTER_URL,
        timeout: float = REQUEST_TIMEOUT,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        key = api_key or os.environ["OPENROUTER_API_KEY"]
        self._http = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT),
            transport=transport,
        )
        self._sleep = sleep

    def check_supported(self, params: Mapping[str, Any]) -> None:
        """Raise UnsupportedParameters unless some endpoint of `params["model"]` from the pinned
        `params["provider"]` takes them all."""
        model, provider = params["model"], params["provider"]
        response = self._http.get(f"/models/{model}/endpoints")
        response.raise_for_status()
        endpoints = [e for e in response.json()["data"]["endpoints"]
                     if serves(e.get("tag") or "", provider)]
        if not endpoints:
            raise UnsupportedParameters(f"{model}: no endpoint from provider {provider!r}")
        needed = required_parameters(params)
        missing = missing_parameters(needed, endpoints)
        if missing is not None:
            raise UnsupportedParameters(
                f"{model} on {provider}: no endpoint supports {sorted(needed)}; "
                f"missing {sorted(missing)}")

    def credits_left(self) -> float:
        """Dollars left on the account (credits bought minus used). Raises on an HTTP error."""
        response = self._http.get("/credits")
        response.raise_for_status()
        data = response.json()["data"]
        return float(data["total_credits"]) - float(data["total_usage"])

    def __call__(self, messages: list[dict], **params: Any) -> Completion:
        model = params["model"]
        langfuse = get_client()
        with langfuse.start_as_current_observation(
            name="chat", as_type="generation", model=model, input=messages,
            model_parameters={k: v for k, v in params.items()
                              if k != "model" and isinstance(v, (str, int, float, bool))},
            metadata={k: v for k, v in params.items()
                      if k != "model" and not isinstance(v, (str, int, float, bool))},
        ) as generation:
            completion = self._send(self._body(messages, params), model, params["provider"])
            generation.update(
                output={"content": completion.content, "tool_calls": list(completion.tool_calls),
                        "reasoning": completion.reasoning},
                usage_details=_usage_details(completion.usage),
                cost_details={"total": completion.usage["cost"]} if "cost" in completion.usage else None,
                metadata={"provider": completion.provider, "served_model": completion.model,
                          "finish_reason": completion.finish_reason},
                **({"level": "ERROR", "status_message": completion.error} if completion.error else {}),
            )
        return completion

    def _body(self, messages: list[dict], params: Mapping[str, Any]) -> dict[str, Any]:
        return request_body(messages, params)

    def _parse(self, body: Any, model: str, provider: str) -> Completion:
        return parse_body(body, model, provider)

    def _send(self, body: dict[str, Any], model: str, provider: str) -> Completion:
        """POST with the retry policy. Returns after success, a timeout, or a final failure."""
        attempt = waits = 0
        while True:
            try:
                response = self._http.post("/chat/completions", json=body)
            except httpx.TransportError as e:
                verdict, error, retry_after = (classify(e, retry=self.retry_statuses),
                                               f"{type(e).__name__}: {e}", None)
            else:
                if response.status_code == 200:
                    try:
                        return self._parse(response.json(), model, provider)
                    except ValueError as e:
                        return Completion(error=f"invalid JSON body: {e}", error_kind="infra")
                verdict = classify(response.status_code, response.text, self.retry_statuses)
                error = f"HTTP {response.status_code}: {response.text[:500]}"
                retry_after = response.headers.get("retry-after")

            if verdict == "timeout":
                return Completion(error=error, error_kind="timeout")
            if verdict == "request":
                return Completion(error=error, error_kind="request")
            if verdict == "wait":
                if waits >= MAX_BUDGET_WAITS:
                    return Completion(error=error, error_kind="infra")
                waits += 1
                wait = backoff(waits, retry_after)
                log.warning("in-flight budget exhausted; wait %d/%d, %.1fs", waits,
                            MAX_BUDGET_WAITS, wait)
                self._sleep(wait)
                continue
            if verdict == "infra" or attempt >= MAX_RETRIES:
                return Completion(error=error, error_kind="infra")
            attempt += 1
            wait = backoff(attempt, retry_after)
            log.warning("retry %d/%d in %.1fs after %s", attempt, MAX_RETRIES, wait, error)
            self._sleep(wait)


# --- our own vLLM server (ADR-0016) ----------------------------------------------------

SELF = "self"  # the provider name for our own server
SELF_RETRY_STATUSES = RETRY_STATUSES | {404}  # the RunPod proxy's answer while the pod is unreachable
PREFLIGHT_WAIT = 3600.0  # seconds the preflight waits for our server to come back before failing
PREFLIGHT_POLL = 60.0  # seconds between preflight attempts while it's away


def server_away(outcome: int | BaseException) -> bool:
    """Whether a preflight failure means our server is unreachable for now (worth waiting for):
    any connection error or timeout, a 404 from the proxy, or a 5xx. Anything else (401, a
    bad key) won't fix itself. Pure."""
    if isinstance(outcome, httpx.TransportError):
        return True
    return outcome == 404 or 500 <= outcome < 600
# Liquid's endpoint on OpenRouter for liquid/lfm-3-1.7b, read 2026-12-09: replies are capped at
# 8192 tokens (that cap is what makes cut-offs), and tokens cost $0.08 / $0.20 per million.
LIQUID_MAX_TOKENS = 8192
LIQUID_PRICE_PER_TOKEN = {"prompt": 0.08e-6, "completion": 0.20e-6}


def self_hosted_body(messages: list[dict], params: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON we POST to vLLM. OpenRouter's `provider` goes; its `reasoning.effort` becomes
    OpenAI's `reasoning_effort`; `max_tokens` defaults to Liquid's cap. Pure."""
    body = {k: v for k, v in params.items() if k not in ("provider", "reasoning")}
    effort = (params.get("reasoning") or {}).get("effort")
    if effort is not None:
        body["reasoning_effort"] = effort
    body.setdefault("max_tokens", LIQUID_MAX_TOKENS)
    return {**body, "messages": messages}


def liquid_cost(usage: Mapping[str, Any]) -> float:
    """What the call would have cost on Liquid via OpenRouter. Pure."""
    return (usage.get("prompt_tokens", 0) * LIQUID_PRICE_PER_TOKEN["prompt"]
            + usage.get("completion_tokens", 0) * LIQUID_PRICE_PER_TOKEN["completion"])


class SelfHostedChat(OpenRouterChat):
    """`OpenRouterChat` for our own vLLM server: `TASK_RUNNER_URL` (ending in /v1) and
    `TASK_RUNNER_KEY` from the environment. vLLM must serve the model under its OpenRouter id
    (`--served-model-name liquid/lfm-3-1.7b`), so the served-model check still holds."""

    retry_statuses = SELF_RETRY_STATUSES

    def __init__(self, api_key: str | None = None, *, base_url: str | None = None, **kw: Any):
        super().__init__(api_key or os.environ["TASK_RUNNER_KEY"],
                         base_url=base_url or os.environ["TASK_RUNNER_URL"], **kw)

    def check_supported(self, params: Mapping[str, Any]) -> None:
        """Raise UnsupportedParameters unless the server serves `params["model"]`. vLLM takes
        every parameter we send; whether it honours them is checked by the parity probe.
        While the server is away (`server_away`) it tries again every `PREFLIGHT_POLL` s, for
        up to `PREFLIGHT_WAIT` s, then raises the last error."""
        waited = 0.0
        while True:
            try:
                response = self._http.get("/models")
                response.raise_for_status()
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                outcome = e.response.status_code if isinstance(e, httpx.HTTPStatusError) else e
                if not server_away(outcome) or waited >= PREFLIGHT_WAIT:
                    raise
                log.warning("preflight: server away (%s); waited %.0f of %.0f s, again in %.0f s",
                            outcome if isinstance(outcome, int) else type(outcome).__name__,
                            waited, PREFLIGHT_WAIT, PREFLIGHT_POLL)
                self._sleep(PREFLIGHT_POLL)
                waited += PREFLIGHT_POLL
        served = {m["id"] for m in response.json()["data"]}
        if params["model"] not in served:
            raise UnsupportedParameters(f"{params['model']} not served; server has {sorted(served)}")

    def credits_left(self) -> float:
        raise NotImplementedError("our own server has no credits; it's billed by the hour")

    def _body(self, messages: list[dict], params: Mapping[str, Any]) -> dict[str, Any]:
        return self_hosted_body(messages, params)

    def _parse(self, body: Any, model: str, provider: str) -> Completion:
        completion = parse_body(body, model, provider, check_provider=False)
        if completion.usage and "cost" not in completion.usage:
            return replace(completion, usage={**completion.usage, "cost": liquid_cost(completion.usage)})
        return completion


def chat_for(provider: str) -> OpenRouterChat:
    """The Task Runner's client for a provider: our own server for `self`, else OpenRouter."""
    return SelfHostedChat() if provider == SELF else OpenRouterChat()


def _usage_details(usage: Mapping[str, Any]) -> dict[str, int]:
    """OpenRouter usage -> Langfuse usage_details."""
    out = {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens"),
           "total": usage.get("total_tokens"),
           "reasoning": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")}
    return {k: v for k, v in out.items() if isinstance(v, int)}
