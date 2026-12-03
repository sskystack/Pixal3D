#!/bin/bash
set -eo pipefail
result=/data/zhouchongtian/hr-latent-1204
cd /data/zhouchongtian/draftattention2-1203/rb80/r2
source ../env.sh new
cd Pixal3D
export PYTHONPATH="$PWD:$rb/new:/data/zhouchongtian/extensions/MoGe"
export CUDA_VISIBLE_DEVICES=4
export OPENBLAS_NUM_THREADS=4
git rev-parse HEAD
nvidia-smi --id=4 --query-gpu=name,memory.free,utilization.gpu --format=csv
python -u "$result/paired.py" "$result" 0_img.png 1_img.png 4_img.png 10_img.webp
for name in 0_img 1_img 4_img 10_img; do
  python tools/evaluate_mesh.py --reference "$result/$name/sdpa.glb" --prediction "$result/$name/hr.glb" --output "$result/$name/metrics.json"
done
echo ALL_DONE
