# scripts

Dev tools for poking at the system by hand. None of them are part of the eval.

| Script | What it does |
| --- | --- |
| `try_model.py` | Runs the task agent once on one target and prints each turn. `--model` swaps the OpenRouter model without editing `harness/config.yaml`. Traced in Langfuse. |

```
uv run python scripts/try_model.py golden_carrot
uv run python scripts/try_model.py golden_carrot --model anthropic/claude-sonnet-5.5
```

Needs `OPENROUTER_API_KEY` and the Langfuse vars in `.env` (see `.env.example`).
