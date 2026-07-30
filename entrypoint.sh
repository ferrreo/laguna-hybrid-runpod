#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${MODEL_ID:-0xSero/Laguna-S-2.1-Hybrid-2.75bpw}"
MODEL_DIR="${MODEL_DIR:-/runpod-volume/laguna-s-2.1-hybrid-2.75bpw}"

if [[ ! -s "$MODEL_DIR/.download-complete" ]]; then
  find "$MODEL_DIR/.cache/huggingface" -type f -name '*.lock' -delete 2>/dev/null || true
  LAGUNA_HYBRID_TIER= hf download "$MODEL_ID" --local-dir "$MODEL_DIR" --max-workers "${HF_DOWNLOAD_WORKERS:-32}"
  touch "$MODEL_DIR/.download-complete"
fi

export LAGUNA_HYBRID_MODEL_DIR="$MODEL_DIR"
export LAGUNA_HYBRID_TAIL_DIR="$MODEL_DIR/hybrid/tails"
export LAGUNA_HYBRID_TIER_MAP="$MODEL_DIR/hybrid/tier-map.json"
export MODEL_NAME="$MODEL_DIR"

exec python3 /handler.py
