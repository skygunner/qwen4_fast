#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
# export QWEN4_API_KEY=sk_example
models="${QWEN4_MODELS_DIR:-./models}"
iq="$models/iq3_xxs"
host="${QWEN4_HOST:-127.0.0.1}"
port="${QWEN4_PORT:-8080}"
python="${QWEN4_PYTHON:-./.venv/bin/python}"

logdir="./logs"
mkdir -p "$logdir"
logfile="$logdir/$(basename "$0" .sh)_$(date +%Y%m%d_%H%M%S).log"

exec "$python" "./tools/serve.py" \
    --host "$host" --port "$port" --models-dir "$models" --track iq3_xxs \
    --mode hybrid \
    --thinking-budget 16384 \
    --engine-cmd "
        './qwen4_fast_iq'
        --serve-stdin
        --allow-sampling
        --model '$iq/qwen4_iq.q4iq'
        --ple-gguf '$iq/Qwen4-35B-A3B-ngram-IQ4_NL.gguf'
        --ple-io direct
        --dflash '$iq/dflash2_q4.q4iq'
        --expert-profile './profiles/expert_profile_q4ep.bin'
        --max-seq 131072
        --kv int8
        --vram-reserve-mb 192
        --pf-chunk 4096
        --prefix-cache-slots 4
    " 2>&1 | tee "$logfile"
