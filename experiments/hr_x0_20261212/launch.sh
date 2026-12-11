#!/usr/bin/env bash
set -eo pipefail

root=/data/zhouchongtian
runtime="$root/pixal3d-4090"
work="$root/pixal-neighbor-hr-1208"
repo="$work/candidate"
out=/tmp/zhouchongtian-pixal-hr-x0-1212
umask 077
mkdir -p "$out"
capture_script=${PIXAL_X0_CAPTURE_SCRIPT:-"$(dirname "$0")/capture.py"}
cp "$capture_script" "$out/capture.py"

gpu=''
for ((check=0; check<90; check++)); do
    gpu=$(nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
        awk -F, '$2+0>=18000 && $3+0<60 {print $2+0,$1+0}' | sort -rn | awk 'NR==1 {print $2}')
    if [[ -n "$gpu" ]]; then
        sleep 2
        if nvidia-smi -i "$gpu" --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits |
            awk -F, '{exit !($1+0 >= 18000 && $2+0<60)}'; then
            break
        fi
        gpu=''
    fi
    sleep 10
done
if [[ -z "$gpu" ]]; then
    echo "NO_AVAILABLE_GPU" | tee "$out/run.log"
    exit 75
fi
export CUDA_VISIBLE_DEVICES="$gpu" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
set +e
(
    nvidia-smi -i "$gpu" --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader
    git -C "$repo" rev-parse HEAD
    "$runtime/pixal3d-run" env PYTHONPATH="$root/pixal-hr-bf16-dit-trace-side-1210:$repo:$repo/experiments/stage_speed_20261208:$repo/experiments/optimized_geometry_20261208:$work/bf16-draftmap:$runtime/runtime/hr-multi-sm89-1204/anemoi-cu128:$runtime/nas/extensions/MoGe" python -u "$out/capture.py" "$work" "$runtime/models/local-init-20261202/Pixal3D" "$out"
) 2>&1 | tee "$out/run.log"
status=${PIPESTATUS[0]}
echo "X0_RUN_EXIT=$status" | tee -a "$out/run.log"
exit "$status"
