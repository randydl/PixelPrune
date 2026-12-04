#!/bin/bash
set -euo pipefail

MODEL_NAME="Valen-Decision-1.5-9B"
MODEL_PATH="/models/Valen-Team/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=7"' \
  -p 8115:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  valen-sglang:0.1.0-dev3 \
  --host 0.0.0.0 \
  --dtype bfloat16 \
  --mem-fraction-static 0.22 \
  --model-path "$MODEL_PATH" \
  --served-model-name "valen" \
  --json-model-override-args '{"valen_max_length":32768}' \
  --max-prefill-tokens 32768 \
  --context-length 32768
