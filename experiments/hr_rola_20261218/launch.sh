#!/usr/bin/env bash
# Launch from a versioned source snapshot under the NAS study directory.
set -euo pipefail
umask 077
runroot=/NAS/zhouchongtian/projects/pixal3d/runs
d=$runroot/rola18
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(realpath -e "$here/../..")
findmnt -M /NAS >/dev/null
test "$(realpath -e "$d")" = "$d"
case "$repo" in "$d"/src-*) ;; *) echo 'Unexpected source root' >&2; exit 2;; esac
test "$(realpath -e "$runroot/mcscore14")" = "$runroot/mcscore14"
base=$runroot/mcscore14
h=$base/experiments/hr_mcsparse_20261212
rt=/data/zhouchongtian/pixal3d-4090
previous=/data/zhouchongtian/pixal-neighbor-hr-1208/candidate
test "$(git -C "$previous" rev-parse HEAD)" = b821f7f8c54aa283683a3b0e748af05f844bc543
mkdir -p "$d"/{tmp,cache}
for p in "$d"/{tmp,cache}; do test "$(realpath -e "$p")" = "$p"; done
paths="$repo:$h:$base:$h/../hr_factor_20261212:$h/../hr_x0_split_20261212:$h/../hr_score_20261212:$previous:$previous/experiments/stage_speed_20261208:$previous/experiments/optimized_geometry_20261208:$h/../optimized_geometry_20261208:$rt/runtime/hr-multi-sm89-1204/anemoi-cu128:$rt/nas/extensions/MoGe"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa TMPDIR="$d/tmp"
export STUDY_ROOT="$d" STUDY_SOURCE="$repo"
program=$1
shift
case "$program" in test_kernels.py|sweep.py|diagnose.py) ;; *) echo "Unexpected program" >&2; exit 2;; esac
options=()
if [[ -n "${GPU_INDEX:-}" ]]; then options+=(--gpu "$GPU_INDEX"); fi
# idle_gpu.py only queries nvidia-smi until three successive checks have passed.
# Rebind to the checked UUID in the child before importing torch.
python3 "$h/idle_gpu.py" --host ict-79-8x4090 --model 4090 "${options[@]}" \
    --end "$(($(date +%s) + ${LIMIT_SECONDS:-3600}))" -- \
    bash -c 'set -eu; export CUDA_VISIBLE_DEVICES="$MC_GPU_UUID"; exec "$@"' _ \
    "$rt/pixal3d-run" env PYTHONPATH="$paths" TMPDIR="$d/tmp" XDG_CACHE_HOME="$d/cache" \
    TORCH_HOME="$d/cache" CUDA_CACHE_PATH="$d/cache/cuda" TRITON_CACHE_DIR="$d/cache/triton" \
    PIXAL3D_RESULTS_DIR="$d" TORCH_EXTENSIONS_DIR="$d/cache/ext" \
    python -u "$here/$program" "$@"
