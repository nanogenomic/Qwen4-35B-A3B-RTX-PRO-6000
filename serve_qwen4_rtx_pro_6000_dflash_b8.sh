#!/usr/bin/env bash
# Generic SGLang launcher for Qwen4-35B-A3B-NVFP4 + DFlash2 (B=8) on RTX PRO 6000 (Blackwell SM120)
# Requires the 3 upstream patches applied to SGLang (or overlaid via SGLANG_OVERLAY_DIR):
#   - patches/qsa_multigroup_dflash_b8.patch
#   - patches/qwen4_dflash_aux_capture.patch
#   - patches/qwen4_think_special_token.patch
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
MODEL_PATH="${MODEL_PATH:-Integral/Qwen4-35B-A3B-NVFP4}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-${MODEL_PATH}/dflash2}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8014}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen4-35b-a3b}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export SGLANG_QSA_MULTIGROUP_RING="${SGLANG_QSA_MULTIGROUP_RING:-1}"
export SGLANG_QSA_MAX_DRAFT_TOKENS="${SGLANG_QSA_MAX_DRAFT_TOKENS:-16}"

if [[ -n "${SGLANG_OVERLAY_DIR:-}" ]]; then
  export PYTHONPATH="${SGLANG_OVERLAY_DIR}${PYTHONPATH:+:$PYTHONPATH}"
fi

DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
MEM_FRACTION="${MEM_FRACTION:-0.78}"
HICACHE_SIZE="${HICACHE_SIZE:-120}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-1048576}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-32}"
CHUNKED_PREFILL_SIZE="${CHUNKED_PREFILL_SIZE:-8192}"
PREFILL_DECODE_INTERVAL="${PREFILL_DECODE_INTERVAL:-8}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-fp8_e4m3}"
MAMBA_SSM_DTYPE="${MAMBA_SSM_DTYPE:-bfloat16}"

NUMA_PREFIX=()
if [[ -n "${CPU_AFFINITY:-}" ]] && command -v numactl >/dev/null 2>&1; then
  NUMA_PREFIX=(numactl "--physcpubind=${CPU_AFFINITY}")
  if [[ -n "${NUMA_MEMBIND:-}" ]]; then
    NUMA_PREFIX+=("--membind=${NUMA_MEMBIND}")
  fi
fi

exec "${NUMA_PREFIX[@]}" \
  "$PYTHON_BIN" -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --served-model-name "$SERVED_MODEL_NAME" \
    --trust-remote-code \
    --host "$HOST" \
    --port "$PORT" \
    --tp-size 1 \
    --qsa-indexer-dtype auto \
    --linear-attn-prefill-backend flashinfer \
    --linear-attn-decode-backend flashinfer \
    --mamba-ssm-dtype "$MAMBA_SSM_DTYPE" \
    --max-running-requests "$MAX_RUNNING_REQUESTS" \
    --cuda-graph-max-bs-decode "$MAX_RUNNING_REQUESTS" \
    --max-mamba-cache-size 160 \
    --context-length "$CONTEXT_LENGTH" \
    --chunked-prefill-size "$CHUNKED_PREFILL_SIZE" \
    --prefill-decode-interval "$PREFILL_DECODE_INTERVAL" \
    --kv-cache-dtype "$KV_CACHE_DTYPE" \
    --mem-fraction-static "$MEM_FRACTION" \
    --enable-hierarchical-cache \
    --hicache-size "$HICACHE_SIZE" \
    --hicache-write-policy write_back \
    --radix-eviction-policy lru \
    --enable-priority-scheduling \
    --default-priority-value 0 \
    --enable-metrics \
    --enable-cache-report \
    --disable-prefill-cuda-graph \
    --moe-runner-backend flashinfer_cutlass \
    --disable-flashinfer-autotune \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --speculative-algorithm DFLASH \
    --speculative-dflash-block-size "$DFLASH_BLOCK_SIZE" \
    --speculative-draft-model-path "$DRAFT_MODEL_PATH" \
    --speculative-draft-attention-backend triton \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-use-block-verification \
    "$@"
