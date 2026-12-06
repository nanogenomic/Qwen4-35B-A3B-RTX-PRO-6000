#!/usr/bin/env bash
# SGLang launcher for Qwen4-35B-A3B-NVFP4 + DFlash2 (B=8) on RTX PRO 6000 (Blackwell SM120)
# Defaults to the full Arm 4 stack:
#   - DFlash2 Draft KV Ring Buffer (`SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1`, -96.9% draft KV)
#   - FA4 SM120 Draft Attention (`DRAFT_ATTN_BACKEND=fa4`)
#   - FP8 E4M3 QSA Compressed Indexer (`QSA_INDEXER_DTYPE=fp8_e4m3`, requires patches/qwen4_sm120_fp8_indexer.patch)
#   - Bit-Exact SM120 NIB7-TC lm_head (`SGLANG_SM120_LOSSLESS_LM_HEAD=1`, `SGLANG_SM120_LOSSLESS_FREE_WEIGHT=1`, -237.7 MiB)
#   - FP8 E4M3 KV Cache + 120 GiB HiCache (`3.48M` GPU L1 + `8.16M` Host L2 = `11.64M` KV tokens)
#
# To run with pure-stock BF16 lm_head (cuBLAS), set:
#   SGLANG_SM120_LOSSLESS_LM_HEAD=0 ./serve_qwen4_rtx_pro_6000_dflash_b8.sh
#
# Requires the 4 minimal patches in patches/ applied to SGLang (or overlaid via SGLANG_OVERLAY_DIR):
#   - patches/qsa_multigroup_dflash_b8.patch
#   - patches/qwen4_dflash_aux_capture.patch
#   - patches/qwen4_think_special_token.patch
#   - patches/qwen4_sm120_fp8_indexer.patch
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING="${SGLANG_ENABLE_DFLASH_DRAFT_KV_RING:-1}"
export SGLANG_SM120_LOSSLESS_LM_HEAD="${SGLANG_SM120_LOSSLESS_LM_HEAD:-1}"
export SGLANG_SM120_LOSSLESS_FREE_WEIGHT="${SGLANG_SM120_LOSSLESS_FREE_WEIGHT:-1}"

if [[ -n "${SGLANG_OVERLAY_DIR:-}" ]]; then
  export PYTHONPATH="${SGLANG_OVERLAY_DIR}${PYTHONPATH:+:$PYTHONPATH}"
fi

# Mount standalone SM120 bit-exact NIB7 lm_head plugin via sitecustomize when enabled
if [[ "${SGLANG_SM120_LOSSLESS_LM_HEAD}" == "1" ]]; then
  LOSSLESS_PLUGIN_DIR="${LOSSLESS_PLUGIN_DIR:-${SCRIPT_DIR}/plugins/sm120_lossless_lm_head}"
  if [[ ! -f "${LOSSLESS_PLUGIN_DIR}/sitecustomize.py" ]]; then
    echo "ERROR: Missing SM120 lossless plugin at ${LOSSLESS_PLUGIN_DIR}" >&2
    exit 1
  fi
  export PYTHONPATH="${LOSSLESS_PLUGIN_DIR}${PYTHONPATH:+:$PYTHONPATH}"
fi

DFLASH_BLOCK_SIZE="${DFLASH_BLOCK_SIZE:-8}"
DRAFT_ATTN_BACKEND="${DRAFT_ATTN_BACKEND:-fa4}"
QSA_INDEXER_DTYPE="${QSA_INDEXER_DTYPE:-fp8_e4m3}"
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
    --qsa-indexer-dtype "$QSA_INDEXER_DTYPE" \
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
    --speculative-draft-attention-backend "$DRAFT_ATTN_BACKEND" \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-use-block-verification \
    "$@"
