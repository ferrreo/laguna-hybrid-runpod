#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-0xSero/Laguna-S-2.1-Hybrid-2.75bpw}"
MODEL_DIR="${MODEL_DIR:-/runpod-volume/laguna-s-2.1-hybrid-2.75bpw}"

if [[ ! -s "$MODEL_DIR/config.json" ]]; then
  hf download "$MODEL_ID" --local-dir "$MODEL_DIR"
fi

export LAGUNA_HYBRID_MODEL_DIR="$MODEL_DIR"
export LAGUNA_HYBRID_TAIL_DIR="$MODEL_DIR/hybrid/tails"
export LAGUNA_HYBRID_TIER_MAP="$MODEL_DIR/hybrid/tier-map.json"

exec vllm serve "$MODEL_DIR" \
  --served-model-name "${SERVED_MODEL_NAME:-laguna-s-2.1-hybrid}" \
  --enable-auto-tool-choice \
  --tool-call-parser poolside_v1 \
  --reasoning-parser poolside_v1 \
  --structured-outputs-config '{"enable_in_reasoning":true}' \
  --compilation-config '{"inductor_compile_config":{"benchmark_combo_kernel":false}}' \
  --override-generation-config '{"temperature":0.7,"top_p":0.95}' \
  --max-num-seqs "${MAX_NUM_SEQS:-4}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}" \
  --max-model-len "${MAX_MODEL_LEN:-200000}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.86}" \
  --tensor-parallel-size 1 \
  --moe-backend flashinfer_cutlass \
  --attention-backend TRITON_ATTN \
  --host 0.0.0.0 \
  --port "${PORT:-8000}"
