#!/bin/bash
set -euo pipefail

docker run --rm \
  --network host \
  --env LITELLM_DANGEROUSLY_PERMIT_WEAK_OR_UNSET_MASTER_KEY=true \
  -v "$(realpath "$(dirname "$0")/litellm_config.yaml"):/app/config.yaml:ro" \
  litellm/litellm:main-stable \
  --config /app/config.yaml \
  --host 0.0.0.0 \
  --port 8118
