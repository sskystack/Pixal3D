set -eo pipefail
dir=/data/zhouchongtian/da80-lrhr-1204
if [[ $1 == a100 ]]; then
    cd /data/zhouchongtian/draftattention2-1203/rb80/r2
    source ../env.sh new
    cd Pixal3D
    export PYTHONPATH="$PWD:$rb/new:/data/zhouchongtian/extensions/MoGe" BENCH_LOW=1 BENCH_MODEL=/data/models/Pixal3D
else
    root=/data/zhouchongtian/pixal3d-4090
    prev=$root/runtime/hr-multi-sm89-1204
    export BENCH_LOW=0 BENCH_MODEL=$root/models/local-init-20261202/Pixal3D
    if [[ -z "${IN_PIXAL_RUNTIME:-}" ]]; then
        exec "$root/pixal3d-run" env IN_PIXAL_RUNTIME=1 PYTHONPATH="$prev/Pixal3D:$prev/anemoi-cu128:$root/nas/extensions/MoGe" bash "$dir/launch.sh" "$@"
    fi
    cd "$prev/Pixal3D"
fi
export CUDA_VISIBLE_DEVICES=$2 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4
git rev-parse HEAD
nvidia-smi -i "$2" --query-gpu=index,name,memory.free --format=csv
python -u "$dir/run.py"
CUDA_VISIBLE_DEVICES="" python -u "$dir/evaluate.py"
