#!/usr/bin/env bash
set -euo pipefail
root=/data/zhouchongtian
cd "$root/pixal-hr-hole-fourarm-1210/head-interventions"
runtime="$root/pixal3d-4090"; work="$root/pixal-neighbor-hr-1208"; repo="$work/candidate"
gpu=4; uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
if test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -ge 256 || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then echo GPU_BUSY >&2; exit 9; fi
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
"$runtime/pixal3d-run" env PYTHONPATH="$PWD:$root/pixal-hr-bf16-dit-trace-side-1210:$repo:$repo/experiments/stage_speed_20261208:$repo/experiments/optimized_geometry_20261208:$work/bf16-draftmap:$runtime/runtime/hr-multi-sm89-1204/anemoi-cu128:$runtime/nas/extensions/MoGe" bash -c 'cd /data/zhouchongtian/pixal-hr-hole-fourarm-1210/head-interventions; exec python -u "$@"' bash "$@"
