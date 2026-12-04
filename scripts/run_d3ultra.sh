#!/bin/bash
set -euo pipefail

MODEL_DIR="${MODEL_DIR:-${HOME}/wkspace/models/vllm-sr/d3-ultra}"
DEVICE="${DEVICE:-cuda:7}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8115}"
BATCH_SIZE="${BATCH_SIZE:-8}"

source "${HOME}/wkspace/miniforge3/etc/profile.d/conda.sh"
conda activate swift

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$MODEL_DIR"
python d3_server.py \
  --model "$MODEL_DIR" \
  --device "$DEVICE" \
  --host "$HOST" \
  --port "$PORT" \
  --batch-size "$BATCH_SIZE"
