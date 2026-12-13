# ADR-0022: Harness code runs in a container

**Date**: 2026-12-12
**Status**: accepted
**Deciders**: Daria, Claude

## Context

ADR-0005 planned Docker so that cheating is impossible by construction, not discouraged. It was parked. Since then every rule we enforce (ADR-0020, ADR-0021, the static check) checks what harness code does, and harness code runs with full access in three places:

- **Evals:** `run_episode` calls `harness.agent.run` in the runner's own process, next to the sim, the guard and the recipe book.
- **`validate`'s load check** and **`run_tests`:** subprocesses on the host, with the repo, `runs/` and `.env` readable.

From there, harness code can read the held-back tasks (`frozen/tasks/tasks.json` via `HARNESS_DIR.parent / ("fro" + "zen")`), past eval results in `runs/`, or the API keys. The static check (`frozen/runner/check.py`) is a tripwire: it catches the obvious forms, and path arithmetic or string building gets past it. ADR-0021 closed the in-process routes to the sim we know of (plain functions for `act` and `client`, banned introspection), but "the ones we know of" is the problem. GPT-6.2-sol found the ADR-0020 gap on its first submit in four sessions out of four.

The Meta Agent itself is not the exposure: it acts only through its file tools, which already refuse paths outside its worktree's `harness/` (`meta_agent/agent.py`).

## Decision

**Harness code only ever runs inside a container that holds nothing but `harness/`.** The runner, the sim, the guard and the model client stay outside.

- **One container per episode:** `docker run --rm -i --network none --read-only`, `harness/` mounted read-only, a small tmpfs for `/tmp`, memory and CPU limits, a timeout. No `frozen/`, no `runs/`, no `.env`, no network. Per episode rather than per eval because the eval runner plays every task at once in threads (`frozen/runner/eval.py`), and a fresh process per task also stops module-level state carrying from one task to the next. Startup (~1 s) is small next to an episode (minutes).
- **A JSON line protocol over stdin/stdout.** Inside, a small entrypoint (frozen, baked into the image, not in `harness/`) imports `harness.agent`, loads the harness and calls `run(task, act, client, harness)`. `act` and `client` are stubs: each call is written to stdout as one JSON line and blocks for the runner's reply on stdin. When `run` returns or raises, the entrypoint sends back the `Run` or the error with its harness frames (so `blame` still names the line).
- **Outside, the runner answers each request with what it does now:** `act` goes to `_Choices.act`, `client` to `_Watched`. The ADR-0020 and ADR-0021 checks, the request recording, the grade and the verdict are unchanged; they already sit at this boundary. A `Bypassed` is sent back into the container as an error the stub raises, and is recorded outside whatever the harness does with it.
- **Statuses:** a container that dies, times out or breaks the protocol is graded `crashed` with what it printed to stderr. Docker itself failing (no daemon, image missing) is an infra error that fails the eval's preflight, the way a missing pod does.
- **`validate`'s load check and `run_tests`** run in the same image with the same mounts (`run_tests` gets a writable tmpfs for pytest).
- **The image:** Python and the harness's dependencies only (`pyyaml`, `pytest`, and `langfuse` because `harness/agent.py` imports `observe`), built from a `Dockerfile` in `frozen/`, pinned by digest. `LANGFUSE_TRACING_ENABLED=false` inside: with no network the harness's own spans can't be sent. The runner's spans and the request recording in the episode report still cover every call.
- **The static check stays,** as a fast first warning the Meta Agent can act on. It is no longer the security boundary, and the prompt says so.
- **Both machines:** Docker on the Hetzner box (2 vCPU, 4 GB) and in WSL on the laptop (Docker 28.3 already there). Evals have no in-process fallback: no Docker means the eval doesn't start.

## Alternatives Considered

### Python audit hook in the runner process

- **Pros**: no new dependency; denies file opens outside `harness/` while harness code runs.
- **Cons**: same process, so the harness can still reach Python internals; the runner's own client reads certificates and opens sockets inside the same `run` call, so the hook has to tell our frames from theirs; only covers what the hook audits.
- **Why not**: another tripwire. Useful as a stopgap, not as the fix.

### One container per eval

- **Pros**: one startup per eval.
- **Cons**: the eval plays all tasks at once in threads, so the container would multiplex many episodes over one channel; state is shared across tasks.
- **Why not**: more protocol for ~30 s saved per eval.

### Subprocess without Docker (separate user, restricted filesystem)

- **Pros**: lighter.
- **Cons**: filesystem and network limits by hand (users, permissions, firewall rules), different on the laptop and the box.
- **Why not**: Docker gives the same limits declaratively on both machines.

### Container for the Meta Agent too (ADR-0005's plan)

- **Pros**: matches ADR-0005 as written.
- **Cons**: the Meta Agent runs no code of its own; its tools are already confined to `harness/`.
- **Why not**: deferred. Revisit if the Meta Agent ever gets a shell or code execution beyond `validate` and `run_tests`.

## Consequences

### Positive

- Held-back tasks, past results, keys and the sim are unreachable by construction, not by scan.
- Every rule we have keeps working unchanged: the boundary is where the checks already are.
- Closes the residual risk ADR-0020 and ADR-0021 list (in-process tricks).

### Negative

- New dependency (Docker) on both machines, and an image to build and keep in step with the harness's dependencies.
- Harness-internal Langfuse spans are gone; the runner's spans and the episode report remain.
- One more failure mode (container start, protocol errors) in every episode.

### Risks

- **Memory on the box:** ~30 containers at once (all train tasks), each a Python process with langfuse imported (~60–80 MB). ~2–2.5 GB on a 4 GB box; check before the first session, cap concurrency if needed.
- **Protocol bugs** look like harness crashes. One real-wiring test runs the real bare harness in a real container against the fake client and compares the report with the in-process run.
- **Image drift:** a dependency the Meta Agent's code needs and the image lacks fails as a crash with an import error. The image's package list is stated in the Meta Agent's prompt.
- **Order:** this lands before the sol rerun (s40+), since sol is the arm most likely to probe the gaps it closes.

## Implementation notes (2026-12-13)

Built as decided, with these choices made while building:

- **The runner never imports `harness/`.** Importing `harness.agent` ran the Meta Agent's module-level code in the runner's process, so the runner has its own `Task` and `Run` (`frozen/runner/play.py`) and reaches harness code only through a `Player`. The preflight's request params come from the container too (`entrypoint.py load`, the same call `validate`'s load check makes). Tests use an in-process player (`tests/inprocess.py`); evals have only `ContainerPlayer`.
- **Everything the container says is the harness's.** A crash message with no harness line, a malformed message or an early exit is graded `crashed` (with "no harness line" where there is none), never as a runner crash: a harness could otherwise forge "runner crashed" and make an eval unscorable. An exception in the runner's own `act` or `chat` still propagates.
- **The image is tagged with a hash of `frozen/container/`** (Dockerfile, requirements, entrypoint) and built by the runner when that tag is missing, instead of a fixed tag built by hand: a pushed change to the entrypoint can't run on a stale image on the box.
- **Limits:** 512 MB (no swap), 1 CPU, 128 pids, 64 MB `/tmp`, 60 min per episode, non-root user, no capabilities. At most 32 containers at once per runner process (`MAX_CONTAINERS`): measured ~34 MB each with the harness imported, so a 30-task eval is ~1 GB, well inside the 4 GB box.
- **The protocol uses private copies of stdin and stdout**; fd 1 points at stderr, so a harness that prints can't break it.
- **Behaviour changes:** module-level state no longer carries between tasks of an eval (each task is a fresh process); a non-JSON value in a request is a harness crash at the harness line that sent it; `Run.turns` reaches the runner as plain dicts.
