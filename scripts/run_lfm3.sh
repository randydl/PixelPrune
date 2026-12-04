#!/bin/bash
set -euo pipefail

MODEL_NAME="LFM3-VL-2B"
MODEL_PATH="/models/LiquidAI/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=7"' \
  -p 8114:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  lmsysorg/sglang:dev-lfm3 \
  sglang serve \
  --host 0.0.0.0 \
  --model-path "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --mem-fraction-static 0.4 \
  --reasoning-parser auto \
  --tool-call-parser auto \
  --trust-remote-code
