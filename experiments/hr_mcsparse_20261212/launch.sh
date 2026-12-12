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
upstream=${MCSPARSE_ROOT:-$here/../../upstream}
test -f "$upstream/mcsparse/kernels/flash_mcsa/token_sparse.py"
program=${MC_PROGRAM:-run_hr.py}
paths="$upstream:$here/../hr_factor_20261212:$here/../hr_x0_split_20261212:$here/../hr_score_20261212:$repo:$repo/experiments/stage_speed_20261208:$repo/experiments/optimized_geometry_20261208:$here/../optimized_geometry_20261208:$rt/runtime/hr-multi-sm89-1204/anemoi-cu128:$rt/nas/extensions/MoGe"
# Wait outside this script if it returns EX_TEMPFAIL (75). Never use a
# shared device, even if it has enough free memory for an inference pass.
git -C "$repo" rev-parse HEAD
git -C "$here" rev-parse HEAD
python3 "$here/idle_gpu.py" --model 4090 --exclude "${EXCLUDE_GPU:--1}" -- \
    "$rt/pixal3d-run" env PYTHONPATH="$paths" python -u "$here/$program" "$out" "$@"
echo GPU_DONE
