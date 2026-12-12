# HR score versus row-budget experiment

This experiment measures final raw decoder geometry for four fixed Pixal3D inputs. It changes HR self-attention only. All arms use the same seed 42, active coordinates, image conditioning and 12 Euler steps. The primary comparison uses 64-token neighbor blocks, 50% retained block pairs per head and FP16 on every retained block. The original two precision lanes are kept for metadata and packing compatibility. The FP16 context overwrites the execution flags and counts every dispatch. Full and 75% retention controls have different budgets. Timing includes diagnostics and cannot be used as a speed benchmark.

## Factorization

The production score in this experiment is the project's BF16 mean/max pooled draft score, with stable descending ranking over all block pairs per head. A global selection is equivalent to a per-row top list with the same tie order and the row counts induced by the global cutoff. We check this equivalence and replay the original allocation on 0_img to reproduce its Euler endpoint exactly.

- bg uses the original pooled ranking. Record the counts for every call, head and row.
- bu uses the same formula and distributes the same number of retained blocks equally across rows within one block.
- tg uses the recorded bg row counts and ranks by mean true attention mass inside each row.
- tu uses true mass and the same even row budgets as bu.
- tt uses the original global selection algorithm directly on true mass.
- log uses the pooled BF16 logits with a log-domain probability mixture and global ranking. lg uses these scores with frozen row counts.
- self reserves every diagonal pair before the global pooled selection. safe inserts the diagonal before selecting within the frozen quotas. tsafe uses the latter rule on mass.
- native changes only the neighborhood layout to the wrapper's original one-dimensional order. full runs every pair through the FP16 execution path. bg75 and tt75 keep 75% of pairs.
- ntt uses original-order blocks with global token mass ranking. flog recomputes pooled logits in FP32 and ranks log probabilities, leaving the same descriptors. tbf rounds final token-mass scores to BF16 before selecting blocks under the frozen budgets.
- nmin is a targeted control for 4_img in original sequence order. At step 11 layer 0 only, give each of the 15 empty rows its highest-scoring block, funded by dropping 15 surplus pairs in the same heads. Keep the global pair count per head. This condition is specific to the saved 4_img fixture.
- e_bg, e_bu, e_tg and e_tu take the states after nine updates of the corresponding trajectory and continue with three full SDPA updates. e_sdpa verifies all 12 updates against the saved SDPA reference.

Token mass is computed on all valid queries and keys with the model's Q/K. The Triton kernel obtains the log-sum-exp of logits within each key block. Softmax over those block log-sums recovers the sum of token probabilities in each block. We then average over valid queries of each query block. On six calls per mass trajectory we check three query blocks in all heads against a direct full FP32 computation. The procedure is an expensive diagnostic with quadratic QK work. It optimizes retained probability mass, with no guarantee of minimizing output error or surface distortion.

The same-input audit compares five masks on the identical Q/K/V from the original trajectory, at layers 0, 1, 8, 15, 23, 26, 28 and 29. It covers 21 model evaluations per layer with the actual guidance schedule. Raw output errors are computed before the output projection on a deterministic 64-query subset. The five columns in audit.npz are squared difference, reference squared norm, discarded attention mass averaged over all queries, dropped diagonal count and empty row count. The arm axis is bg, bu, tg, tu, tt. The full trajectory comparisons, in contrast, recompute Q/K/V on their own evolving states.

## Site-specific run

Use a new tmux window on the SM89 host. Paths are in launch.sh, factor.py, visuals.py and quota.py. The 0_img baseline check needs the original ss-final.pt and capture.json files under PREV. Stage inputs, original SDPA shape_hr.pt, the 1024 decoder, renderer and the fixed 0_img camera are site fixtures. Use a fresh output directory. JSON files indicate validated latent checkpoints, mesh caches are reused within a run. Do not reuse a directory for different settings.

```bash
set -e
X="$PWD/experiments/hr_factor_20261212"
D=$(mktemp -d /tmp/zhouchongtian-factor.XXXXXXXX)
S=(0_img 1_img 4_img 10_img)
bash "$X/launch.sh" "$D" 0_img --modes bg bu tg tu tt self log replay
bash "$X/launch.sh" "$D" 1_img 4_img 10_img --modes bg bu tg tu tt self log full
bash "$X/launch.sh" "$D" 0_img --modes full native safe lg tt75 bg75 tsafe
bash "$X/launch.sh" "$D" "${S[@]}" --modes e_bg e_bu e_tg e_tu e_sdpa
bash "$X/launch.sh" "$D" "${S[@]}" --modes native ntt flog tbf
bash "$X/launch.sh" "$D" 4_img --modes nmin
cpu_eval() {
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /data/zhouchongtian/pixal3d-4090/pixal3d-run env \
    PYTHONPATH="$X:/data/zhouchongtian/pixal-three-diagonal-1210/render_source" python -u "$@"
}
cpu_eval "$X/quota.py" "$D"
cpu_eval "$X/visuals.py" "$D" "${S[@]}"
cpu_eval "$X/visuals.py" "$D" "${S[@]}" --modes sdpa bg self log tt --save policies
cpu_eval "$X/visuals.py" "$D" "${S[@]}" --modes sdpa bg tg tt full --save kernel
cpu_eval "$X/visuals.py" "$D" "${S[@]}" --modes sdpa bg native ntt flog tbf tg --save adapter
cpu_eval "$X/visuals.py" "$D" 4_img --modes sdpa bg native nmin ntt --save floor
cpu_eval "$X/visuals.py" "$D" "${S[@]}" --modes sdpa bg e_bg e_bu e_tg e_tu --save early
cpu_eval "$X/visuals.py" "$D" 0_img --modes sdpa bg native safe lg tsafe bg75 tt75 --save extra
cpu_eval "$X/detail.py" "$D" "${S[@]}"
cpu_eval "$X/summarize.py" "$D"
cpu_eval "$X/viewer.py" "$D"
cpu_eval "$X/validate.py" "$D"
```

Geometry is decoded from the normalized final Euler sample after undoing normalization. The raw triangular meshes are rendered with the same center and extent as their corresponding SDPA reference. No texture, hole filling or mesh repair is applied. For each azimuth, uncovered rate is measured on SDPA foreground more than five pixels from its nearest background at 840 × 840. Bad depth includes uncovered rays and first-hit discrepancies larger than 4/1024. Rates average views and samples equally. Raw counts pool projected rays and can include repeated views of the same surface. The largest connected gap is selected from bg alone and followed at the same coordinates. The sample count is four, all at one seed.
