#!/usr/bin/env bash
# Copy a training run off its pod as it goes, then delete the pod once every file is verified.
#   bash scripts/fetch_training.sh <pod id> <host> <port> <folder on the pod> <local folder>
# Run on the box, in tmux. The pod folder holds what train_lora.py writes (epoch-*/, log.jsonl) plus
# train.log, whose last line must be "FINISHED exit <code>". A crashed run is copied and its pod
# deleted too: it has nothing left to do. Copies that don't verify keep the pod, and are retried.
# KEEP_POD=1: do everything except delete (to rehearse).
set -uo pipefail
cd "$(dirname "$0")/.."
POD=${1:?pod id} HOST=${2:?host} PORT=${3:?port} FROM=${4:?folder on the pod} TO=${5:?local folder}
KEY="$HOME/.ssh/pod_ed25519"
on_pod() { ssh -n -i "$KEY" -o ConnectTimeout=15 -o ServerAliveInterval=15 -p "$PORT" "root@$HOST" "$1"; }
copy() { scp -qr -i "$KEY" -o ConnectTimeout=15 -P "$PORT" "root@$HOST:$FROM/$1" "$TO/"; }
say() { echo "$(date -u +%FT%TZ) $*"; }

verified() {  # every file on the pod is here with the same content (checked file by file)
  local sums
  sums=$(on_pod "cd $FROM && find . -type f -exec sha256sum {} +") && [ -n "$sums" ] \
    && (cd "$TO" && sha256sum --check --quiet <<< "$sums")
}

if [ -z "${KEEP_POD:-}" ]; then bash scripts/delete_pod.sh --check || exit 1; fi
mkdir -p "$TO"
say "watching $FROM on $POD"
while true; do
  copy train.log 2>/dev/null; copy log.jsonl 2>/dev/null
  # an epoch's line is logged only after its adapter is fully saved
  for n in $(grep -o '"epoch": [0-9]*' "$TO/log.jsonl" 2>/dev/null | grep -o '[0-9]*$'); do
    [ -d "$TO/epoch-$n" ] || { copy "epoch-$n" && say "epoch-$n copied"; }
  done
  if tail -1 "$TO/train.log" 2>/dev/null | grep -q '^FINISHED'; then
    say "$(tail -1 "$TO/train.log")"
    copy '*'
    if verified; then
      say "all files verified"
      if [ -n "${KEEP_POD:-}" ]; then say "KEEP_POD set, pod kept"; exit 0; fi
      exec bash scripts/delete_pod.sh "$POD"
    fi
    say "!!! copies don't match, pod kept; trying again"
  fi
  sleep "${EVERY:-60}"
done
