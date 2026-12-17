#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$project_root"
python_bin="${PYTHON:-.venv/bin/python}"
config="${CONFIG:-configs/train_maskdists.json}"
mode="${1:-train}"
stage="${2:-stage1}"
if (( $# > 0 )); then shift; fi
if (( $# > 0 )); then shift; fi
case "$mode" in train|preflight) ;; *) echo "Expected train or preflight" >&2; exit 2 ;; esac
case "$stage" in stage1|stage2) ;; *) echo "Expected stage1 or stage2" >&2; exit 2 ;; esac

export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export TMPDIR="${TMPDIR:-$project_root/.cache/tmp}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$project_root/.cache}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export WANDB_MODE="${WANDB_MODE:-disabled}"
export DIFFSYNTH_SKIP_DOWNLOAD=True HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR"

exec "$python_bin" -m torch.distributed.run --standalone --nproc_per_node="${NPROC_PER_NODE:-8}" --max_restarts=0 \
    train_large.py --config "$config" "$mode" --stage "$stage" "$@"
