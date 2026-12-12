#!/usr/bin/env bash
# Execute only on a single physical GPU already selected by the caller.
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd)
cd "$here"
gpu=${CUDA_VISIBLE_DEVICES:?Set the approved physical GPU ID}
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 64
test -n "${1:-}" && test -n "${2:-}"
dest="$1/judge-log"
id="$2"
root="$1"
shift 2
[[ "$id" =~ ^[a-zA-Z0-9_.-]+$ ]] || exit 64
mkdir -p "$dest"
test ! -e "$dest/$id.load" && test ! -e "$root/judge/$id" || exit 73
exec 3> "$dest/$id.load"
function read_load() {
    local data count
    data=$(nvidia-smi -i "$gpu" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    count=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader | awk 'NF{n++} END{print n+0}')
    echo "$(date +%s), $1, $data, $count" >&3
    if [[ "${MC_REQUIRE_IDLE:-0}" == 1 ]]; then
        [[ "$count" == 0 ]] && awk -F, '{exit !($3+0<512 && $4+0<=5)}' <<< "$data" || return 75
    fi
}
read_load before
if [[ -f sm8x.sha256 ]]; then sha256sum --check --quiet sm8x.sha256; fi
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 ATTN_BACKEND=sdpa SPARSE_ATTN_BACKEND=sdpa
export PYTHONPATH="${MCSPARSE_ROOT:-$here/../../upstream}:$here/../..:${PYTHONPATH:-}"
rc=0
python -u "$here/judge_sm8x.py" "$root" --id "$id" "$@" || rc=$?
# Give NVML time to sample the idle interval after the Python process exits.
sleep 2
read_load after
test -s "$root/judge/$id/result.json" || exit 74
exit "$rc"
