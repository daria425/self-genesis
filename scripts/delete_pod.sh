#!/usr/bin/env bash
# Delete a RunPod pod so it stops billing, and confirm it's gone (RUNPOD_API_KEY in .env).
#   bash scripts/delete_pod.sh <pod id>
# Batches run it at their end: some_batch; bash scripts/delete_pod.sh <pod id>
set -uo pipefail
cd "$(dirname "$0")/.."
POD_ID=${1:?usage: delete_pod.sh <pod id>}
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
