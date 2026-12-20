#!/usr/bin/env bash
# Does a harness's lead carry over to worlds lfm hasn't seen? (ADR-0018, first use)
# Bare harness vs a session's best, in base / renamed / changed, every bucket, REPS times.
#   bash scripts/worlds_eval.sh 024fc8f [reps]     # 024fc8f = s59 submit 5
#   bash scripts/worlds_eval.sh 024fc8f 3 3        # only rep 3, the three worlds side by side
# Reports: runs/w-<world>-<arm>-r<n>/<bucket>.json. A report already there is skipped, so a
# stopped batch resumes. Needs the Task Runner pod.
# One eval at a time leaves the GPU idle while it waits on its slowest episode, so with ONLY_REP
# the worlds run as three lanes at once, WORKERS (default 8) episodes per eval, to fit the box's 4 GB.
# POD_ID=<id>: delete that RunPod pod when the batch ends, so it stops billing (needs RUNPOD_API_KEY
# in .env). Leave it out when another batch still uses the pod.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"  # uv, also in a bare tmux shell
BEST=${1:?usage: worlds_eval.sh <harness commit> [reps]}
REPS=${2:-3}
ONLY_REP=${3:-}

lane() {  # rep world [eval.py args]: every arm and bucket of one world, one eval at a time
  local rep=$1 world=$2; shift 2
  for arm in bare "$BEST"; do
    for bucket in train gate held_out; do
      id="w-$world-$arm-r$rep"
      if [ -f "runs/$id/$bucket.json" ]; then echo "skip $id/$bucket"; continue; fi
      extra=("$@")
      [ "$arm" != bare ] && extra+=(--harness "$arm")
      echo "=== $(date -u +%H:%M) $id $bucket"
      uv run python scripts/eval.py "$bucket" --world "$world" --run-id "$id" "${extra[@]}" \
        || echo "!!! $id $bucket failed"
    done
  done
}

if [ -n "$ONLY_REP" ]; then
  for world in base renamed changed; do
    lane "$ONLY_REP" "$world" --workers "${WORKERS:-8}" > "runs/worlds-eval-r$ONLY_REP-$world.log" 2>&1 &
  done
  wait
else
  for rep in $(seq 1 "$REPS"); do
    for world in base renamed changed; do lane "$rep" "$world"; done
  done
fi
echo "=== done $(date -u +%H:%M)"

if [ -n "${POD_ID:-}" ]; then
  key=$(grep -E '^RUNPOD_API_KEY=' .env | cut -d= -f2- | tr -d "\"'")
  gql() { curl -sS -H "Content-Type: application/json" -H "Authorization: Bearer $key" \
            -d "{\"query\":\"$1\"}" https://api.runpod.io/graphql; }
  for try in 1 2 3; do
    gql "mutation { podTerminate(input: {podId: \\\"$POD_ID\\\"}) }" > /dev/null
    pods=$(gql "{ myself { pods { id } } }")
    if [[ "$pods" == *'"pods"'* && "$pods" != *"$POD_ID"* ]]; then echo "=== pod $POD_ID deleted"; exit 0; fi
    sleep 30
  done
  echo "!!! pod $POD_ID NOT deleted, it is still billing: $pods"
  exit 1
fi
