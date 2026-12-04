#!/bin/bash
set -euo pipefail

MODEL_NAME="Inkling-2-Mini"
MODEL_PATH="/models/thinkingmachines/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=7"' \
  -p 8116:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  lmsysorg/sglang:inkling-2-mini \
  sglang serve \
  --host 0.0.0.0 \
  --model-path "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --attention-backend fa4 \
  --bf16-gemm-backend torch \
  --dtype bfloat16 \
  --mem-fraction-static 0.85 \
  --page-size 128 \
  --grammar-backend xgrammar \
  --enable-multimodal \
  --reasoning-parser inkling \
  --tool-call-parser inkling2
