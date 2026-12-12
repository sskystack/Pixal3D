# HR x₀ trajectory and fixed-input velocity controls

One 0_img case, seed 42, 13,731 shared HR locations. The main sparse run uses 64-token 26-neighbor blocks, 50% sparsity, fresh BF16 scores and FP16 attention on every retained block. The route builder still labels two lanes. The full_precision_tiles context routes both through FP16 and checks dispatch counts. There is no self-block intervention in the main run. The sampler advances normally and returns 12 independent predictions of the clean state. The diagnostic branches never update the main history.

The two-character code gives the history and the current prediction in that order. D denotes SDPA, S denotes the sparse run, H replaces the lowest selected block in a row missing its own block in layer 0 head 5 with that block at fixed quota. MIX is an archived low-bit trajectory and is used only for comparison. The four-character replay codes give the prefix through step 9 and the policies at steps 10, 11 and 12. For the single-step sweep, only01 through only09 reuse the sparse state entering that step, take a single SDPA step, resume sparse updates and apply H at step 12. SDSh and SSDh provide the corresponding step 10 and 11 trials.

## Site-specific reproduction

Run in a new tmux window on the project's SM89 host from the checkout root. The inference checkout at /data/zhouchongtian/pixal-neighbor-hr-1208/candidate was b821f7f8. Requires the 0_img fixtures, the original decoder/SDPA meshes and latents from hr_x0_1212, the camera file and the local Pixal3D runtime. The historical files live in the PREV path in trace_x0.py. The script checks the reference x₀ and Euler endpoint against those archives before any analysis. Use an empty experiment directory for a fresh run. Retained intermediate files are used for resuming.

```bash
set -e
X="$PWD/experiments/hr_x0_split_20261212"
O=$(mktemp -d /tmp/zhouchongtian-hr-x0.XXXXXXXX)
PREV=/tmp/zhouchongtian-pixal-hr-x0-1212
for k in $(seq -w 1 12); do
  ln -s "$PREV/sdpa-$k.npz" "$O/dd-$k.npz"
  ln -s "$PREV/bf16-$k.npz" "$O/mix-$k.npz"
done
cpu_eval() {
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /data/zhouchongtian/pixal3d-4090/pixal3d-run env \
    PYTHONPATH="$X:/data/zhouchongtian/pixal-three-diagonal-1210/render_source" python -u "$@"
}
bash "$X/launch.sh" "$O"
cpu_eval "$X/render.py" "$O"
cpu_eval "$X/evaluate.py" "$O"
bash "$X/launch.sh" "$O" tail
cpu_eval "$X/tail_metrics.py" "$O"
cpu_eval "$X/localize.py" "$O"
bash "$X/launch.sh" "$O" singles
cpu_eval "$X/single_metrics.py" "$O"
cpu_eval "$X/single_gallery.py" "$O"
cpu_eval "$X/scan_summary.py" "$O/results"
cpu_eval "$X/viewer.py" "$O/results"
```

## Reading the measurements

See results/steps for 12 comparisons with the raw 1024 Shape Decoder, results/compare.html for history and predictor switches, and results/focus.png for a magnified crop. Per-step interior means more than five 840-pixel camera samples from SDPA background. Fractions average the three views equally. Counts pool rays. Depth is measured from the first visible surface and compared at a tolerance of 4/1024. A covered ray may hit a far surface. Counts are correlated projections of one sample, not numbers of distinct holes. The focused component was selected by largest area in the final strict sparse frame, then tracked backwards. All causal replay controls are evaluated on the predicted x₀ at step 12.

The checked-in measurements contain compact analysis records only. Model weights, 3D meshes, latents, render caches and the offline HTML viewer stay outside Git.
