#!/usr/bin/env bash
set -euo pipefail
umask 077
d=/NAS/zhouchongtian/projects/pixal3d/runs/rola18
findmnt -M /NAS >/dev/null
test "$(pwd -P)" = "$d"
test "$(realpath -e "$d/tmp")" = "$d/tmp"
here=$(cd "$(dirname "$0")" && pwd -P)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TMPDIR="$d/tmp"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 PATH="$d/tmp:$PATH"
test -x "$d/tmp/clang++" || ln -s /usr/bin/g++ "$d/tmp/clang++"
py=/data/zhouchongtian/pixal3d-4090/nas/envs/pixal3d/bin/python
export PYTHONPATH="$(realpath -e "$d/../mcscore14/experiments/optimized_geometry_20261208")"
test "$PYTHONPATH" = "/NAS/zhouchongtian/projects/pixal3d/runs/mcscore14/experiments/optimized_geometry_20261208"
in=$1
out=$2
shift 2
[[ "$out" =~ ^[a-z][a-z0-9_-]+$ ]]
if [[ "$in" == "historical" ]]; then
    in=../mcscore14/out
    set -- --preflight "$@"
else
    [[ "$in" =~ ^[a-z][a-z0-9_-]+$ ]] && test "$(realpath -e "$in")" = "$d/$in" || exit 2
fi
"$py" -u "$here/render_views.py" "$in" "$out" "$@"
