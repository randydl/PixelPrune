#!/bin/bash
set -euo pipefail

MODEL_NAME="Qwen4-35B-A3B"
MODEL_PATH="/models/Qwen/${MODEL_NAME}"

docker run --rm --ipc=host \
  --gpus '"device=6"' \
  -p 8111:30000 \
  -v "$HOME/wkspace/models:/models:ro" \
  lmsysorg/sglang:qwen4 \
  sglang serve \
  --host 0.0.0.0 \
  --model-path "${MODEL_PATH}-FP8" \
  --served-model-name "$MODEL_NAME" \
  --mem-fraction-static 0.85 \
  --tensor-parallel-size 1 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "${MODEL_PATH}-Dflash2" \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --linear-attn-verify-backend triton \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --trust-remote-code
