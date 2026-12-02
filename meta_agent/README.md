# Meta Agent

The improver: reads how the Task Runner played and edits `harness/` to make it play better. Design and rules in `journal/0010-v0-meta-agent-iteration.md`.

This directory is ours, not the Meta Agent's. Its file tools only reach `harness/`, so it can't change its own prompt, tools or config.

## Files

- `prompt.md`: system prompt. The game, how a change is scored, what it receives, its levers, the rules, how to finish.
- `agent.py`: the tool loop (`run`) and the file tools (`FileTools`), confined to `harness/` (symlinks resolved, `__pycache__` refused, 200k chars per file).
- `config.yaml`: model, temperature, reasoning effort, `max_turns`.

## One attempt

The first message is the **history** (earlier attempts this session: note, files changed, train metrics before/after, kept or reverted) plus the **digest** of the current harness's latest train run (`frozen/runner/digest.py`).

Each turn is one model call carrying the whole conversation so far. The model answers with tool calls:

| Tool | Does |
| --- | --- |
| `list_files()` | every file in `harness/` with its size |
| `read_file(path)` | a file's text |
| `write_file(path, content)` | create or overwrite with the full content |
| `delete_file(path)` | remove a file |
| `validate()` | `.json`/`.yaml` parse, static check, `agent.py` imports and loads; no task played |
| `submit(note)` | end the attempt; the note goes into the history |

An attempt ends on `submit` (`submitted`), after `max_turns` calls (`no_submit`, edits discarded) or when a model call fails (`error`). A reply without a tool call gets a nudge. The Meta Agent can't run code, but `validate` (`frozen.runner.check.validate`, injected like the client) catches a change that won't load before it submits. File tools refuse paths starting with `harness/`.

## Around it

`frozen/runner/improve.py` runs one iteration: baselines, digest, this agent, check (paths, data files parse, static tripwire, the harness loads), train and gate evals at the same time (gate counts only if train passes), then commit to `meta/<session>` or revert. The Meta Agent learns only the outcome; for a gate rejection, not even the numbers.

```
uv run python scripts/improve.py --session s1        # one iteration; run again for the next
uv run python scripts/improve.py --session s2 -n 3   # three in a row
```

Outputs land in `runs/meta/<session>/`: `history.jsonl`, `it<n>.first_message.md`, `it<n>.diff`. Traces are in the Langfuse session `meta-<session>-it<n>`.
