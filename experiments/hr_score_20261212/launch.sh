#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
root=/data/zhouchongtian
rt=$root/pixal3d-4090
repo=$root/pixal-neighbor-hr-1208/candidate
out=${1:?scratch directory}
shift
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
paths="$repo:$repo/experiments/stage_speed_20261208:$repo/experiments/optimized_geometry_20261208:$here/../optimized_geometry_20261208:$rt/runtime/hr-multi-sm89-1204/anemoi-cu128:$rt/nas/extensions/MoGe"
function select_device() {
  local line
  line=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
          awk -F, '$2+0>=18000 && $3+0<65 {print $3+0,$1+0}' | sort -n | head -1)
  [[ -n "$line" ]] || return 1
  export CUDA_VISIBLE_DEVICES="${line##* }"
  sleep 2
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits |
       awk -F, '{exit !($1+0>=18000 && $2+0<75)}'
}
gpu=""
for ((i=0; i<12; i++)); do
  if select_device; then gpu="$CUDA_VISIBLE_DEVICES"; break; fi
  sleep 5
done
test -n "$gpu" || exit 75
git -C "$repo" rev-parse HEAD
git -C "$here" rev-parse HEAD
nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv
"$rt/pixal3d-run" env PYTHONPATH="$paths" python -u "$here/test_routes.py" "$out" "$@"
nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | awk '$1+0<16000{exit 1}'
"$rt/pixal3d-run" env PYTHONPATH="$paths" python -u "$here/test_routes.py" "$out" "$@" --decode
nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv
echo GPU_DONE
CUDA_VISIBLE_DEVICES="" "$rt/pixal3d-run" env PYTHONPATH="$here" python -u "$here/render.py" "$out" "$@"
echo ALL_DONE
