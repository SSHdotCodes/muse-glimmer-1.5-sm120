#!/usr/bin/env bash
set -euo pipefail

# Launch Meta Muse Glimmer 1.5 30B NVFP4 QAD + DFlash-2 (Wave 11 SM120 stack) on SGLang.
# Defaults tuned for NVIDIA RTX PRO 6000 Blackwell Workstation Edition (96 GB, SM120).

MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4}"
DRAFT_DIR="${DRAFT_DIR:?Set DRAFT_DIR=/path/to/muse-glimmer-1.5-30b-nvfp4-dflash2}"
VENV_DIR="${VENV_DIR:-.venv}"
APP_DIR="${APP_DIR:-$PWD}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-30069}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.4}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export CUDA_HOME
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MAX_JOBS="${MAX_JOBS:-2}"
export FLASHINFER_NVCC_THREADS="${FLASHINFER_NVCC_THREADS:-1}"
export PATH="$VENV_DIR/bin:$CUDA_HOME/bin:$PATH"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$APP_DIR/cache/triton}"
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-$APP_DIR/cache/sglang}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$APP_DIR/cache/flashinfer}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$APP_DIR/cache/torch_inductor}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$APP_DIR/cache/xdg}"
export TRITON_DEFAULT_FP_FUSION=1
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1

# Wave 11 SM120 winning flags
export SGLANG_SM120_HYBRID_NVFP4=1
export SGLANG_SM120_HYBRID_NVFP4_V2=1
export SGLANG_SM120_FUSED_RMSNORM_FP4=0
export SGLANG_SM120_FUSED_RMSNORM_FP4_BF16=1
export SGLANG_SM120_QKNORM_ROPE_FUSE=1
export SGLANG_SM120_SWA_FA4=0
export SGLANG_SM120_SWA_SPLIT_PREFILL=1
export SGLANG_SM120_DROP_DOWN_MARLIN=1
export SGLANG_SM120_DENSE_SILU_FP4=1
export SGLANG_SM120_DRAFT_NVFP4=1
export SGLANG_SM120_LM_HEAD_NVFP4=1
export SGLANG_SM120_FUSE_DRAFT_QUANT_SCALES=1
export SGLANG_SM120_SANDWICH_NORM=1
export SGLANG_SM120_CUTE_TILEK256=1
export SGLANG_SM120_TARGET_W4A16_NVFP4=0
export SGLANG_SM120_W4A16_FP8_HIGHM=1
export SGLANG_SM120_FUSED_QKV_GATE=1
export SGLANG_SM120_HYBRID_NVFP4_GLOBAL_KV=1
export SGLANG_SM120_GLOBAL_NVFP4_PREFILL=nvfp4_attn
export SGLANG_SM120_GLOBAL_NVFP4_PREFILL_FAST=1
export SGLANG_SM120_GLOBAL_NVFP4_PREFILL_V2=1
export SGLANG_SM120_NVFP4_PREFILL_PBM=0
export SGLANG_SM120_NVFP4_CORR_BF16=1
export SGLANG_SM120_NVFP4_DIRECT_GATHER=1
export SGLANG_SM120_NVFP4_PREFILL_CHUNK=32768
export SGLANG_SM120_NVFP4_DECODE_V2=1
export SGLANG_SM120_NVFP4_DECODE_HYBRID=1
export SGLANG_SM120_NVFP4_ALIAS_WS=1
export SGLANG_SM120_NVFP4_WARMUP=1
export SGLANG_SM120_HYBRID_FP8_GLOBAL_KV=0
export SGLANG_SM120_ADAPTIVE_DFLASH=1
export SGLANG_SM120_ADAPTIVE_DFLASH_MAP=2:16,16:8,64:4
export SGLANG_SM120_AUX_ADAPTIVE_WIDTH=1
export SGLANG_SM120_SPARSE_DRAFT_PROBS=1
export SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION=1
export SGLANG_OPT_DFLASH_SPARSE_VERIFY=0
export SGLANG_OPT_DFLASH_AUX_OVERLAP=1
export SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1
export SGLANG_OPT_SPEC_FUSED_TOP_P_MASS=1

mkdir -p "$TRITON_CACHE_DIR" "$SGLANG_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE" "$TORCHINDUCTOR_CACHE_DIR" "$XDG_CACHE_HOME"

exec "$VENV_DIR/bin/python" -m sglang.launch_server \
  --model-path "$MODEL_DIR" \
  --served-model-name muse-glimmer-1.5-30b-nvfp4 \
  --host "$HOST" \
  --port "$PORT" \
  --tp 1 \
  --attention-backend flashinfer \
  --fp4-gemm-backend flashinfer_cutlass \
  --mm-attention-backend sdpa \
  --kv-cache-dtype bf16 \
  --page-size 64 \
  --swa-full-tokens-ratio 0.009 \
  --mem-fraction-static 0.905 \
  --chunked-prefill-size 8192 \
  --max-prefill-tokens 16384 \
  --max-running-requests 64 \
  --cuda-graph-max-bs-decode 64 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path "$DRAFT_DIR" \
  --speculative-draft-attention-backend fa4 \
  --speculative-num-draft-tokens 16 \
  --reasoning-parser muse \
  --tool-call-parser muse \
  --enable-metrics
