#!/bin/bash
set -euo pipefail

MODEL_NAME="MiniCPM-V-4.7-35B-A3B"
MODEL_PATH="/models/openbmb/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=7"' \
  -p 8112:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  lmsysorg/sglang:dev-minicpm-v-4.7 \
  sglang serve \
  --host 0.0.0.0 \
  --model-path "${MODEL_PATH}-FP8" \
  --served-model-name "$MODEL_NAME" \
  --mamba-radix-cache-strategy extra_buffer \
  --mem-fraction-static 0.85 \
  --tensor-parallel-size 1 \
  --tool-call-parser auto \
  --reasoning-parser auto \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "${MODEL_PATH}-DSpark"
