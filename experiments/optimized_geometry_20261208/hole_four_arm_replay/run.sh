#!/usr/bin/env bash
set -euo pipefail
root=/data/zhouchongtian
dest="$root/pixal-hole-four-arm-replay-1210"
runtime="$root/pixal3d-4090"
work="$root/pixal-neighbor-hr-1208"
repo="$work/candidate"
gpu="${1:?GPU index required}"
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
for i in 1 2; do
    if test "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -gt 256 || nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -Fxq "$uuid"; then echo "busy GPU $gpu"; exit 9; fi
    sleep 1
done
nvidia-smi -i "$gpu" --query-gpu=name,index,uuid,memory.used,utilization.gpu --format=csv
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
"$runtime/pixal3d-run" env PYTHONPATH="$repo:$repo/experiments/stage_speed_20261208:$repo/experiments/optimized_geometry_20261208:$work/bf16-draftmap:$root/pixal-hr-residual-refresh-side-1209:$runtime/runtime/hr-multi-sm89-1204/anemoi-cu128:$runtime/nas/extensions/MoGe" python -u "$dest/replay_hole_arms.py" --model "$runtime/models/local-init-20261202/Pixal3D" --coords "$work/results/0_img/sdpa" --conditions "$work/sparse-fixed-fixtures/0_img" --trace "$root/pixal-hr-bf16-dit-trace-side-1210/trace.json" --out "$dest" --root "$root" 2>&1 | tee "$dest/run.log"
