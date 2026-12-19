#!/usr/bin/env bash
# Does a harness's lead carry over to worlds lfm hasn't seen? (ADR-0018, first use)
# Bare harness vs a session's best, in base / renamed / changed, every bucket, REPS times.
#   bash scripts/worlds_eval.sh 024fc8f [reps]     # 024fc8f = s59 submit 5
# Reports: runs/w-<world>-<arm>-r<n>/<bucket>.json. A report already there is skipped, so a
# stopped batch resumes. Runs one eval at a time (the box has 4 GB). Needs the Task Runner pod.
set -uo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"  # uv, also in a bare tmux shell
BEST=${1:?usage: worlds_eval.sh <harness commit> [reps]}
REPS=${2:-3}

for rep in $(seq 1 "$REPS"); do
  for world in base renamed changed; do
    for arm in bare "$BEST"; do
      for bucket in train gate held_out; do
        id="w-$world-$arm-r$rep"
        if [ -f "runs/$id/$bucket.json" ]; then echo "skip $id/$bucket"; continue; fi
        extra=()
        [ "$arm" != bare ] && extra=(--harness "$arm")
        echo "=== $(date -u +%H:%M) $id $bucket"
        uv run python scripts/eval.py "$bucket" --world "$world" --run-id "$id" "${extra[@]}" \
          || echo "!!! $id $bucket failed"
      done
    done
  done
done
echo "=== done $(date -u +%H:%M)"
