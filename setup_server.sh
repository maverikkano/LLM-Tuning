#!/usr/bin/env bash
# Run this script on the AMD cloud GPU instance to install deps and start vLLM.
# Usage:
#   bash setup_server.sh mistralai/Mistral-7B-Instruct-v0.3
#
# The script expects HF_TOKEN to be exported in the environment for gated models.

set -euo pipefail

MODEL="${1:-mistralai/Mistral-7B-Instruct-v0.3}"
PORT="${PORT:-8000}"
API_KEY="${VLLM_API_KEY:-token-placeholder}"

echo "==> Installing vLLM (ROCm build)"
pip install --quiet "vllm[rocm]" 2>/dev/null || pip install --quiet vllm

echo "==> Starting vLLM server for model: $MODEL on port $PORT"
echo "    Press Ctrl-C to stop."

python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --dtype float16 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.90
