#!/bin/sh
set -eu
cd "$(dirname "$0")"
export INKLING_MODELS="${INKLING_MODELS:-$PWD/models}"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
exec .venv/bin/python -u inkling_server.py "$INKLING_MODELS/inkling" \
    --model-id inkling-2-mini --host 127.0.0.1 --port 8080 \
    --drafter "$INKLING_MODELS/drafter/mtp_4bit_5p4gb_v2.safetensors" \
    --codec latin --max-batch 1 --context 32768 --global-kv fp16 --prefill-chunk 1024 \
    --prompt-cache 1 --reasoning-effort low --max-tokens 4096 --temp 0 --max-queue 4 "$@"
