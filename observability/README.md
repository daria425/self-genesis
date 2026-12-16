# Observability

Our own dashboard for the experiment. It answers the questions we kept asking ("is the session done?", "how are the scores?", "is the pod still billing?", "does the box need cleaning?") and lets us read each episode's trace without Langfuse.

It only reads. It never starts, stops, deletes or cleans anything.

## Running it

It's meant to run **on the box**, where the runs and logs are. It binds to `127.0.0.1` only, and ufw lets nothing but SSH in, so you reach it over an SSH tunnel and the keys never leave the box.

```bash
# once: start it on the box in a background tmux session
ssh genesis@<server-ip> 'cd self-genesis && tmux new -d -s obs "~/.local/bin/uv run python -m observability.server"'

# each time you want to look: open the tunnel, then http://localhost:8765
ssh -N -L 8765:localhost:8765 genesis@<server-ip>
```

Handy alias for the laptop: `alias obs='ssh -N -L 8765:localhost:8765 genesis@<server-ip>'`.

**On the laptop** it works the same way over the laptop's own `runs/` (after an rsync):

```bash
uv run python -m observability.server        # --port 9000 to change port
```

Restart it after pulling new dashboard code: `tmux kill-session -t obs`, then start it again. Code changes need a restart; new runs and `.env` changes don't.

### Keys

It reads `.env` in the repo root **fresh on every poll**, so a new pod's `TASK_RUNNER_URL` shows up without a restart.

| Variable | Used for | Without it |
| --- | --- | --- |
| `TASK_RUNNER_URL`, `TASK_RUNNER_KEY` | pod id (parsed from the URL), whether vLLM answers `/v1/models` | GPU card says "no endpoint" |
| `RUNPOD_API_KEY` | pod status, GPU, $/h, uptime, other pods, balance, hours of credit left (GraphQL `myself`) | GPU card shows only the vLLM check |
| `OPENROUTER_API_KEY` | Meta Agent credit left (`/api/v1/credits`) | credit card shows the error |

A read-only RunPod key is enough. The browser never sees a key: it only gets the JSON the server builds.

## What it shows

Pages are hash routes, so every view has a URL you can bookmark or share.

### Overview (`#/`), refreshes every 30 s

- **Alerts** at the top:
  - the newest session **died**: there's no live `improve.py` process and no closing event in `progress.md`
  - a running session's log has been **stalled** for 15 min
  - **a pod is billing** but no session is running
  - a session is running but the **endpoint is down**
  - RunPod credit is **under 6 h**
  - **cleanup worth doing**: disk over 70%, more than 1 GB of Docker reclaimable, or worktrees of finished sessions
- **Lane:**
  - the newest `runs/improve-*.log`: which session, its state, and how long since the last log line
  - what it's doing now: the Meta Agent working towards submit N (its last tool call), or an eval with episodes done out of expected, and how many succeeded
  - tmux sessions and a log tail
- **GPU pod:** the pod id from `TASK_RUNNER_URL`, the vLLM check with its latency, the pod's RunPod status, cost and uptime, the balance, any other pods, and "not on RunPod: deleted" when the URL points at a pod that's gone.
- **Box:** disk, memory, load, uptime, size of `runs/` (re-measured every 10 min), Docker containers and reclaimable space, session worktrees.
- **OpenRouter:** credit left and used.
- **Sessions chart:** the best submit's train (blue) and held-back (orange) success for each session. Hover for the numbers, click to open the session.
- **Sessions table:** state, start time, submits, baseline, best submit with train and held-back success / efficiency / invalid, and the last event (cut to 90 characters).
- **Recent runs:** the 25 newest run folders in `runs/`.

### Session (`#/s/<session>`)

- every row of `progress.md` with its outcome and scores
- links to that submit's train and gate evals (from `history.jsonl`; the baseline's from `baseline.json`)
- the files the submit changed, and its diff
- the Meta Agent's full note and the gate's reasons
- the events (ended, paused, resumed, out of turns) in full, with other diffs (`stuck*.diff`) at the bottom

### Eval (`#/e/<run_id>`)

- the summary: success, efficiency, invalid, waste, lookups, model calls, cost, statuses
- success by tag
- every episode as a sortable row (click a header), with its error

### Episode (`#/e/<run_id>/<task>`)

- the grade, model usage, the harness status and the solver's optimal plan
- the **timeline**: each model call (finish reason, reasoning tokens, cost, reasoning, and what it was sent) placed between the sim actions it led to, using `actions_before`; failed actions are marked red
- "Sent" is shown as the report stores it: how many messages were the same as on the call before, plus the new ones, and the tools only when they changed. A harness that rebuilds its messages every call will show everything as new.

Runs from before 2026-12-12 have no `request` on their model calls, so their "sent" part is empty.

## Where each number comes from

| Shown | Source |
| --- | --- |
| session state | `pgrep -af scripts/improve.py` (running) and the last event in `progress.md` (`ended`, `paused`; nothing or `resumed` with no process means died) |
| eval progress | the newest improve log: `eval train\|gate (…)` lines start a round, `eval …: N tasks` lines add to the expected count, `episode …: status=` lines are counted. Train and gate run together and their episode lines don't say which eval they belong to, so the count covers both |
| scores | `progress.md` (overview), `history.jsonl` (session page), the eval report `runs/<run_id>/*.json` (eval and episode pages) |
| best | the last `new_best` row, which is what the gate keeps |
| box | `shutil.disk_usage`, `/proc/meminfo`, `os.getloadavg`, `docker system df`, `~/self-genesis-sessions/` |

Langfuse's "No active span" warnings are left out of the log tail.

## Code

| File | What |
| --- | --- |
| `collect.py` | pure parsers (`parse_progress`, `parse_log`, `session_summary`, `episode_detail`, `cleanup_reasons`, `pod_id`), unit tested in `tests/test_observability.py`, plus the `read_*`/`probe_*` functions that do the I/O |
| `server.py` | Python's built-in threaded HTTP server: `/` serves the page, `/api/status`, `/api/session/<s>`, `/api/session/<s>/diff/<file>`, `/api/eval/<run_id>`, `/api/episode/<run_id>/<task>`. Probes are cached: GPU 60 s, OpenRouter 5 min, `runs/` size 10 min. Eval reports (~10 MB each) are cached by mtime, 8 at a time |
| `index.html` | the whole page: plain JS and an SVG chart, nothing to install and no build step |

It needs nothing beyond the project's existing dependencies (`python-dotenv` for `.env`). Path parts in API URLs must match `[\w.:-]+`, so nothing outside `runs/` can be read.

## Not built yet

- actions (delete the pod, clean up worktrees, rerun): it only shows, and we decide
- push alerts or notifications
- the Meta Agent's own conversation (`conversation.json`, `reasoning.jsonl`) on the session page
- running as a systemd service so it survives a box reboot (tmux doesn't)
