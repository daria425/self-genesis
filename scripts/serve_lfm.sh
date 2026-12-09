#!/usr/bin/env bash
# Serve the Task Runner's model on a rented GPU (ADR-0016). Run on the GPU pod, with
# vLLM >= 0.34.0 (native LFM3 support), e.g. the vllm/vllm-openai:v0.34.0 image.
#   VLLM_API_KEY=<a long random string> bash serve_lfm.sh
# Then set TASK_RUNNER_URL=https://<pod address>/v1 and TASK_RUNNER_KEY=<the same key> in .env.
#
# - served under its OpenRouter id, so reports, traces and the served-model check match
# - parsers from Liquid's vLLM guide: qwen3 reasoning, qwen3_coder tool calls
# - max-model-len 65536: Liquid's quickstart uses 4096, too short for a 100-call episode
# - no --enforce-eager (CUDA graphs on: faster for ~50 parallel episodes)
# - no --trust-remote-code: 0.34 supports LFM3 natively, so no code from the model repo runs
# - the key comes from VLLM_API_KEY (vLLM reads it), so it never shows in the arguments
set -euo pipefail
: "${VLLM_API_KEY:?set VLLM_API_KEY}"
exec vllm serve LiquidAI/LFM3-1.7B \
  --served-model-name liquid/lfm-3-1.7b \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --max-model-len 65536 \
  --gpu-memory-utilization 0.9
