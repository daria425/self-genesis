#!/usr/bin/env bash
# Delete a RunPod pod so it stops billing, and confirm it's gone.
#   bash scripts/delete_pod.sh <pod id>
#   bash scripts/delete_pod.sh --check     # can the key delete? Deletes nothing.
# Batches run --check before they start and the delete at their end:
#   bash scripts/delete_pod.sh --check && { some_batch; bash scripts/delete_pod.sh <pod id>; }
# Uses RUNPOD_MASTER_KEY in .env (write access, used only here); RUNPOD_API_KEY can only read.
set -uo pipefail
cd "$(dirname "$0")/.."
POD_ID=${1:?usage: delete_pod.sh <pod id> | --check}
key=$(grep -E '^RUNPOD_MASTER_KEY=' .env | tail -1 | cut -d= -f2- | tr -d "\"' \r")
if [ -z "$key" ]; then echo "!!! no RUNPOD_MASTER_KEY in .env, pods can't be deleted"; exit 1; fi
gql() { curl -sS --max-time 30 -H "Content-Type: application/json" -H "Authorization: Bearer $key" \
          -d "{\"query\":\"$1\"}" https://api.runpod.io/graphql 2>&1; }
terminate() { gql "mutation { podTerminate(input: {podId: \\\"$1\\\"}) }"; }

if [ "$POD_ID" = --check ]; then
  # RunPod lists the account's keys by their first characters, with permissions R or RW. Trying a
  # delete on a made-up pod id tells nothing: it answers "not found" to a read-only key too.
  reply=$(gql "{ myself { apiKeys { id permissions } } }")
  perms=$(KEY="$key" python3 -c '
import json, os, sys
keys = json.load(sys.stdin)["data"]["myself"]["apiKeys"]
print(next(k["permissions"] for k in keys if k["id"] and os.environ["KEY"].startswith(k["id"])))
' <<< "$reply" 2>/dev/null)
  if [ "$perms" = RW ]; then echo "=== RUNPOD_MASTER_KEY can delete pods"; exit 0; fi
  echo "!!! RUNPOD_MASTER_KEY can't be confirmed to delete pods: permissions '${perms:-unknown}', need RW"
  exit 1
fi

for try in 1 2 3; do
  reply=$(terminate "$POD_ID")
  pods=$(gql "{ myself { pods { id } } }")
  if [[ "$pods" == *'"pods"'* && "$pods" != *"$POD_ID"* ]]; then echo "=== pod $POD_ID deleted"; exit 0; fi
  echo "delete try $try failed: $reply"
  [ "$try" -lt 3 ] && sleep 30
done
echo "!!! pod $POD_ID NOT confirmed deleted, it may still be billing: $pods"
exit 1
