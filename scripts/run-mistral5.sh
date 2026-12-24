#!/usr/bin/env bash
# Launch Mistral 5 Nano 95B-A7B (51.7 GB MoE via 23.4 GiB HIP In-Graph VRAM Cache + DDR5) on AMD RDNA 4 (gfx1201)
set -euo pipefail

ROCM="${ROCM_PATH:-/opt/rocm}"
BIN_DIR="${LLAMA_MISTRAL5_BIN_DIR:-/opt/local-ai/llama.cpp-mistral5/build/bin}"
MODEL_DIR="${MISTRAL5_MODEL_DIR:-/models/mistral-5-nano-95b}"

export ROCM_PATH="$ROCM"
export HIP_PATH="$ROCM"
export PATH="$ROCM/bin:$PATH"
export LD_LIBRARY_PATH="$BIN_DIR:$ROCM/lib:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export HSA_ENABLE_SDMA=1

# Wave 4 + Wave 5 RDNA 4 kernel switches
export LLAMA_MOE_CACHE_IN_GRAPH=1
export GGML_RDNA4_Q6K_MIN_COLS="${MISTRAL5_Q6K_MIN_COLS:-4}"
export GGML_MOE_MMVQ_ROWS_PER_BLOCK="${MISTRAL5_MOE_RPB:-4}"
export GGML_CUDA_CONVERT_SCRATCH_MMID=1
export LLAMA_MOE_CACHE_PREFILL_SYNC=1
export LLAMA_INDEXER_KV_F16=1

MODEL="$MODEL_DIR/NemoChonk-Nano-95B-A7B-Preview-Q6K-Q8-MXFP4.gguf"
MMPROJ="$MODEL_DIR/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"

ARGS=(
  -m "$MODEL"
  --load-mode none
  -cmoe
  --moe-cache-mib "${MISTRAL5_CACHE_MIB:-23400}"
  --moe-cache-cpu-share 0.0
  -c "${MISTRAL5_CTX:-131072}"
  -ctk q8_0 -ctv q8_0
  -b 3072 -ub 1536
  --spec-draft-n-ubatch 256
  -t 12 -tb 16
  --parallel 1
  --flash-attn on
  --jinja
  --metrics
  --cache-ram 4096
  --ctx-checkpoints 8
  --checkpoint-min-step 8192
  --spec-type ngram-mod,draft-mtp
  --spec-draft-n-max "${MISTRAL5_MTP_NMAX:-2}"
  --spec-ngram-mod-n-match 16
  --spec-ngram-mod-n-min 4
  --spec-ngram-mod-n-max 7
  --temp 1.0 --top-k 0 --top-p 1.0 --min-p 0.005
  --repeat-penalty 1.0 --presence-penalty 0.0 --dry-multiplier 0.0
  --reasoning-budget 6144
  --no-reasoning-preserve
  --alias "mistral5,mistral-5-nano-95b"
  --host 127.0.0.1
  --port "${LLAMA_PORT:-8080}"
)

if [ -s "$MMPROJ" ]; then
  ARGS+=(--mmproj "$MMPROJ" --no-mmproj-offload --image-max-tokens 2048)
fi

exec "$BIN_DIR/llama-server" "${ARGS[@]}"
