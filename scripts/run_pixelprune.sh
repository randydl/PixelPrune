#!/bin/bash

MODEL_NAME="Qwen3.8-27B-FP8"
MODEL_PATH="/models/Qwen/${MODEL_NAME}"

# ---------------------------------------------------------------------------
# 实例 2：PixelPrune 版 vLLM（GPU 6,7），服务端口 8112
# ---------------------------------------------------------------------------
docker run --rm --ipc=host \
  --gpus '"device=6,7"' \
  -p 8112:8000 \
  -v /home/app.e0016372/wkspace/models:/models:ro \
  -e PIXELPRUNE_ENABLED=true \
  -e PIXELPRUNE_VERBOSE=true \
  pixelprune-vllm:0.29.0 "$MODEL_PATH" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 \
  --max-num-seqs 256 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
