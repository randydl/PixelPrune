#!/bin/bash
set -euo pipefail

MODEL_NAME="gemma-4-26B-A4B-it"
MODEL_PATH="/models/google/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=6"' \
  -p 8113:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  lmsysorg/sglang:v0.5.23 \
  sglang serve \
  --host 0.0.0.0 \
  --model-path "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --mem-fraction-static 0.85 \
  --tensor-parallel-size 1 \
  --tool-call-parser gemma4 \
  --reasoning-parser gemma4
