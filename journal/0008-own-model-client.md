# ADR-0008: Our own model client for OpenRouter

**Date**: 2026-11-29
**Status**: accepted
**Deciders**: Daria, Claude

## Context

Model calls go through the OpenAI SDK pointed at OpenRouter (`frozen/runner/episode.py`, `harness/agent.py`). Several things happen out of our sight:

- **The structured-output schema was never guaranteed.** `agent.py` sends `response_format: json_schema`. The only qwen3.7-flash provider (Alibaba) doesn't list `structured_outputs`. Without `provider.require_parameters` OpenRouter routed to it anyway. With it (`StrictRouting`, added 2026-11-29) every call fails with `404 No endpoints found that can handle the requested parameters`. So no earlier qwen run had the schema enforced. `json_object` passes strict routing.
- **The SDK retries on its own.** By default it retries twice, timeouts included. A 120 s timeout can therefore take about 6 minutes, and a timeout is meant to end the run as a model failure.
- **We don't record what served each call.** Nothing records which provider or model actually answered.

Results we compare across harness versions must not depend on "may have". Every call should either use exactly the parameters we asked for, or fail loudly before or at the call.

## Decision

Replace the SDK with a small client of our own: `frozen/llm/client.py`, using `httpx` (already installed). It lives in `frozen/`, so the Meta Agent can't change timeouts, retries, routing or verification. The harness still chooses the messages and the request parameters; those remain levers. ~~and the model~~ **Revised 2026-12-01:** the runner pins the Task Runner's model (`TASK_RUNNER_MODEL` in `frozen/runner/episode.py`), or the Meta Agent could swap in a stronger one.

### Interface

`harness/agent.py` gets the client injected, like `act`. It must not import `frozen/`, so the agent defines the protocol it needs:

```python
# harness/agent.py
class Chat(Protocol):
    def __call__(self, messages: list[dict], **params) -> "Completion": ...

# Completion, structurally (defined in frozen/llm/client.py; the agent only reads fields)
#   content: str | None
#   finish_reason: str | None
#   tool_calls: tuple[dict, ...]            # raw OpenAI-format tool calls, () if none
#   reasoning: str | None                   # message.reasoning (OpenRouter reasoning tokens)
#   error: str | None                       # set when the call failed
#   error_kind: "timeout" | "infra" | None  # how the run should end
#   provider: str | None                    # who actually served it
#   model: str | None                       # model actually served
#   usage: dict                             # prompt/completion/reasoning tokens, cost if returned
```

The client returns a `Completion` with `error_kind` set rather than raising, so the agent maps failures to `Run` statuses without importing our exception types. `timeout` maps to status `timeout`; `infra` maps to `infra_error`. `params` are passed through to the request body (`model`, `temperature`, `response_format`, `max_tokens`, ...).

### Behaviour

1. **Preflight, once per run of the runner, before any episode.** `check_supported(model, params)` calls `GET /api/v1/models/{model}/endpoints`, maps the request parameters to OpenRouter's parameter names, and raises `UnsupportedParameters` naming what's missing. Mapping: `response_format.type == "json_schema"` needs `structured_outputs` and `response_format`; `json_object` needs `response_format`; every other key (`temperature`, `max_tokens`, `seed`, `tools`, `tool_choice`, `reasoning`, ...) maps to itself. `require_parameters` routes to a single endpoint, so one endpoint must support all of them. With today's config this fails, which is intended (see Open question).
2. **`provider.require_parameters: true` on every request**, set by the client and not overridable. This replaces `StrictRouting`.
3. **Explicit retry policy.**
   - Retry at most 2 times, with exponential backoff that honours `Retry-After`, on: 429, 502, 503, 504, and connection errors.
   - Never retry a timeout. One timeout returns `error_kind="timeout"` at once.
   - Never retry any other 4xx. It returns `error_kind="infra"` with the body text.
   - The decision is a pure function, `classify(status_code | exception) -> "retry" | "timeout" | "infra"`.
4. **One timeout per call**, `REQUEST_TIMEOUT = 120` s (httpx `read` timeout, plus a short `connect` timeout). It moves from `episode.py` into the client.
5. **Verify each response.**
   - A response without `choices[0]` is an `infra` error.
   - Record `provider` and `model` from the response body. If the served model isn't the requested one, that's an `infra` error.
   - Keep `finish_reason` and `usage`.
6. **Langfuse tracing by hand**, replacing `langfuse.openai`. Each call is a `generation` observation under the current span:
   - attach: model, input messages, model parameters, output content, usage details, plus provider and finish_reason as metadata
   - on failure: set level ERROR with the error text
   - check the current Langfuse v5 Python API names in the docs before writing this

### Files

- new `frozen/llm/__init__.py`, `frozen/llm/client.py`: `OpenRouterChat` (callable), `Completion`, `classify`, `check_supported`, `UnsupportedParameters`
- `harness/agent.py`: `Chat` protocol, `request_params(harness)` (what each call sends; the runner preflights the same dict), call `client(messages, **params)`, map `error_kind`; drop the `openai` import (the dev `__main__` builds `OpenRouterChat`)
- `frozen/runner/episode.py`: delete `StrictRouting` and `openrouter_client`; build `OpenRouterChat`; run preflight in `run_episode` (later the eval runner does it once per task set)
- `scripts/try_model.py`: no change beyond what `run_episode` needs
- `pyproject.toml`: drop `openai` if nothing else uses it
- `frozen/sim/README.md`: update the call stack

### Tests (no network)

- `classify`: each status code and exception type, timeout never `retry`
- retry loop with `httpx.MockTransport`: 503 then 200 → success after one retry; 429 with `Retry-After`; three 503s → `infra`; a timeout → `timeout` with exactly one request sent
- parameter mapping and `check_supported` against a canned `/endpoints` body: `json_schema` on an endpoint without `structured_outputs` → `UnsupportedParameters`; `json_object` → ok
- every request body carries `provider.require_parameters: true`, even if the caller passes `require_parameters: false`
- served-model mismatch and missing `choices` → `infra`
- `harness/agent.py`: update the fakes in `tests/test_agent.py` to return `Completion`-shaped objects; `timeout` and `infra` map to the right statuses
- `tests/test_episode.py`: replace the `StrictRouting` test

### Deliberately out of scope

- Which response format or model to use (see Open question)
- Moving `status` classification out of `harness/` (the Meta Agent can currently relabel failures). This belongs to the eval runner.
- Streaming, cost budgets. The client passes `tools`/`tool_choice`/`reasoning` through and returns `tool_calls`/`reasoning`, but the agent doesn't use them yet.

## Open question (resolved by ADR-0009: native tool calling)

With the client in place, the v0 config (`json_schema`) failed preflight. Options:

1. Keep qwen, switch to `json_object`, describe the turn format in `prompt.md`
2. Choose a cheap model whose provider lists `structured_outputs`
3. Native tool calling

## Alternatives Considered

### Alternative 1: Keep the OpenAI SDK with `max_retries=0` and our own retry loop

- **Pros**: less code; `langfuse.openai` tracing for free.
- **Cons**: the SDK still decides timeouts and exception types; its tracing records the request, not what served it; OpenRouter-specific fields go through `extra_body`.
- **Why not**: we'd be wrapping around a client whose defaults already surprised us twice.

### Alternative 2: The official `openrouter` Python SDK

- **Pros**: first-party, typed OpenRouter options.
- **Cons**: no documented timeout or retry configuration; no Langfuse integration.
- **Why not**: it doesn't remove the unknowns we're trying to remove.

## Consequences

### Positive

- Every call either used exactly what we asked for or failed with a clear reason.
- Timeouts end the run once, in 120 s.
- Traces show which provider and model served each call.

### Negative

- About 150 lines of client code we own, and manual Langfuse instrumentation.
- The current qwen config can't run until the open question is answered.

### Risks

- OpenRouter's `supported_parameters` lists can be wrong or change. Mitigation: preflight plus `require_parameters`, and a live smoke run after any config change.

## Revision 2026-12-02: one pinned provider, and the switch to lfm-3-1.7b

- **Provider pin.** Every call names one provider: `provider: {only: [slug], allow_fallbacks: false, require_parameters: true}`. The preflight checks only that provider's endpoints, and a call served by anyone else is `infra`. Why: the same model behaves differently per provider. qwen3.5-9b on PrimeIntellect wrote every tool call into its reasoning and never returned one (4/4 `unparseable`); on Together the calls were parsed. Speed differs per provider too. The Task Runner's pin is `TASK_RUNNER_PROVIDER` next to `TASK_RUNNER_MODEL` (frozen); the Meta Agent's is `provider` in `meta_agent/config.yaml`. Eval reports record the provider, and cached baselines match on it.
- **Model.** Daria wants a dumber, faster model that can be LoRA-tuned later, with reasoning, tool calls, temperature and a large context. Probe (golden_carrot + glowstone, 2 runs each):
  - `qwen/qwen3.7-flash` (Alibaba): 4/4, ~1.2 s per call.
  - `qwen/qwen3.5-9b`: PrimeIntellect 0/4 (unparseable); Together 2/4. Fast (~0.6 s per turn), but one run looped in its reasoning to the token limit (912 s).
  - `liquid/lfm-3-1.7b` (Liquid, 262k context): 2/4. Solves glowstone wastefully, flails on golden_carrot (guesses resource names, forgets the table, gives up with `done()`). ~400 tok/s but 700–1,800 reasoning tokens per call, so ~4 s per call. No reasoning loops.
  - Chosen: **lfm-3-1.7b on Liquid** for both the Task Runner and the Meta Agent. Runs from before the switch aren't comparable.
- **Digest.** lfm reasons 20–30× more per call than qwen3.7, which would have put the digest well past its 262k context. Each thought in the digest is now cut to its last 500 characters (`REASONING_CHARS` in `frozen/runner/digest.py`); Langfuse keeps the full text.
