#!/usr/bin/env bash
# Does a harness's lead carry over to worlds lfm hasn't seen? (ADR-0018, first use)
# Bare harness vs a session's best, in base / renamed / changed, every bucket, REPS times.
#   bash scripts/worlds_eval.sh 024fc8f [reps]     # 024fc8f = s59 submit 5
#   bash scripts/worlds_eval.sh 024fc8f 3 3        # only rep 3, the three worlds side by side
# Reports: runs/w-<world>-<arm>-r<n>/<bucket>.json. A report already there is skipped, so a
# stopped batch resumes. Needs the Task Runner pod.
# One eval at a time leaves the GPU idle while it waits on its slowest episode, so with ONLY_REP
# the worlds run as three lanes at once, WORKERS (default 8) episodes per eval, to fit the box's 4 GB.
# POD_ID=<id>: delete that RunPod pod when the batch ends, so it stops billing (needs RUNPOD_MASTER_KEY
# in .env). Leave it out when another batch still uses the pod.
# MODEL=<name>: play with that model from the server (e.g. a fine-tuned lfm) instead of plain lfm;
# its reports go to runs/w-<world>-<arm>-<name>-r<n>/, beside plain lfm's.
# ARMS=bare: play only the bare harness. Default: "bare <harness commit>", both.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"  # uv, also in a bare tmux shell
BEST=${1:?usage: worlds_eval.sh <harness commit> [reps]}
REPS=${2:-3}
ONLY_REP=${3:-}
MODEL=${MODEL:-}
ARMS=${ARMS:-bare $BEST}
TAG=${MODEL:+-${MODEL//\//_}}  # "" for plain lfm
if [ -n "${POD_ID:-}" ]; then bash scripts/delete_pod.sh --check || exit 1; fi  # don't start what can't clean up

lane() {  # rep world [eval.py args]: every arm in ARMS and every bucket of one world, one eval at a time
  local rep=$1 world=$2; shift 2
  for arm in $ARMS; do
    for bucket in train gate held_out; do
      id="w-$world-$arm$TAG-r$rep"
      if [ -f "runs/$id/$bucket.json" ]; then echo "skip $id/$bucket"; continue; fi
      extra=("$@")
      [ "$arm" != bare ] && extra+=(--harness "$arm")
      [ -n "$MODEL" ] && extra+=(--model "$MODEL")
      echo "=== $(date -u +%H:%M) $id $bucket"
      uv run python scripts/eval.py "$bucket" --world "$world" --run-id "$id" "${extra[@]}" \
        || echo "!!! $id $bucket failed"
    done
  done
}

if [ -n "$ONLY_REP" ]; then
  for world in base renamed changed; do
    lane "$ONLY_REP" "$world" --workers "${WORKERS:-8}" > "runs/worlds-eval$TAG-r$ONLY_REP-$world.log" 2>&1 &
  done
  wait
else
  for rep in $(seq 1 "$REPS"); do
    for world in base renamed changed; do lane "$rep" "$world"; done
  done
fi
echo "=== done $(date -u +%H:%M)"

if [ -n "${POD_ID:-}" ]; then exec bash scripts/delete_pod.sh "$POD_ID"; fi
