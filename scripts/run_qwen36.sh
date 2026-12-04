#!/bin/bash
set -euo pipefail

MODEL_NAME="Qwen3.6-35B-A3B-FP8"
MODEL_PATH="/models/Qwen/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=6"' \
  -p 8113:8000 \
  -v "$HOME/wkspace/models:/models:ro" \
  vllm/vllm-openai:v0.32.0 "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 \
  --max-num-seqs 256 \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --trust-request-mm-kwargs
