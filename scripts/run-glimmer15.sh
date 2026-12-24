#!/usr/bin/env bash
# Launch Muse Glimmer 1.5 30B (256K lossless F16 KV + DFlash-2 + Vision) on AMD RDNA 4 (gfx1201)
set -euo pipefail

ROCM="${ROCM_PATH:-/opt/rocm}"
BIN_DIR="${LLAMA_GLIMMER15_BIN_DIR:-/opt/local-ai/llama.cpp-glimmer15/build/bin}"
MODEL_DIR="${GLIMMER15_MODEL_DIR:-/models/muse-glimmer-1.5-30b}"

export ROCM_PATH="$ROCM"
export HIP_PATH="$ROCM"
export PATH="$ROCM/bin:$PATH"
export LD_LIBRARY_PATH="$BIN_DIR:$ROCM/lib:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HSA_ENABLE_SDMA=1

MODEL="$MODEL_DIR/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
DRAFT="$MODEL_DIR/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
MMPROJ="$MODEL_DIR/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
CVEC="$MODEL_DIR/Muse-Glimmer-1.5-30B-refusal-direction.gguf"

USE_UNCENSORED="${GLIMMER15_UNCENSORED:-0}"
CVEC_SCALE="${GLIMMER15_CVEC_SCALE:-1.0}"
ALIAS="glimmer15,muse-glimmer-1.5-30b"
if [ "$USE_UNCENSORED" = "1" ]; then
  ALIAS="glimmer15-uncensored,muse-glimmer-1.5-30b-uncensored"
  export LLAMA_CVEC_ORTHO=1
  export LLAMA_CVEC_ORTHO_SCALE="$CVEC_SCALE"
fi

ARGS=(
  -m "$MODEL"
  -ngl 999
  --load-mode none
  -c "${GLIMMER15_CTX:-262144}"
  -ctk f16 -ctv f16
  --cache-type-k-swa f16 --cache-type-v-swa f16
  -ctkd f16 -ctvd f16
  -b 4096 -ub 1024
  -t 8 -tb 16
  --parallel 1
  --kv-unified
  --flash-attn on
  --jinja
  --metrics
  --cache-ram 4096
  --temp 1.0 --top-p 0.95 --top-k 64
  --reasoning-budget 6144
  --no-reasoning-preserve
  --alias "$ALIAS"
  --host 127.0.0.1
  --port "${LLAMA_PORT:-8080}"
)

if [ -s "$DRAFT" ]; then
  ARGS+=(
    --model-draft "$DRAFT"
    --spec-type ngram-mod,draft-dflash
    --spec-ngram-mod-n-match 16
    --spec-ngram-mod-n-min 6
    --spec-ngram-mod-n-max 15
    --spec-draft-n-max 15
    --spec-draft-sampling probabilistic
    --spec-draft-p-min 0
    -ngld 999
  )
fi

if [ "$USE_UNCENSORED" = "1" ] && [ -s "$CVEC" ]; then
  ARGS+=(
    --control-vector-scaled "${CVEC}:${CVEC_SCALE}"
    --control-vector-layer-range 1 51
  )
fi

if [ -s "$MMPROJ" ]; then
  ARGS+=(--mmproj "$MMPROJ" --image-max-tokens 4096)
fi

exec "$BIN_DIR/llama-server" "${ARGS[@]}"
