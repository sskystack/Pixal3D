# HR Shape rotary linear compensation

This is an inference ablation on four fixed Pixal3D 1024 HR inputs. It follows [RoLA equations 2–4 and Algorithm 1](https://arxiv.org/pdf/2609.06712v3#page=6). The paper trains projections, gate, and backbone together. Here both projections are deterministic channel selectors, and the gate is replaced by a constant. No parameter is learned or calibrated.

## Module

For an enabled HR self-attention block, pass `linear_weight` and `linear_pair_step` in its existing `draft_attention2_options`. Weight zero is the unmodified sparse path. The module keeps the default SDPA path, cross-attention, all projection layers, and the other pipeline stages unchanged. The experiment uses a scoped context so that no options persist into the next trajectory. For example, inside an existing DraftAttention2 context:

```python
from contextlib import ExitStack
from unittest.mock import patch

with ExitStack() as stack:
    for block in hr_model.blocks:
        attn = block.self_attn
        opts = dict(attn.draft_attention2_options, linear_weight=0.1, linear_pair_step=1)
        stack.enter_context(patch.object(attn, "draft_attention2_options", opts))
    # Call the existing HR sampler here with torch.inference_mode().
```

For each token and head, let S be the sparse output, R its native rotary schedule restricted to the selected pairs, P the selector and Z the linear readout. All K/V tokens of this object participate. Z includes contributions from regions the sparse path also attends to.

```text
Q' = R(SiLU(P Q_normalized_pre_RoPE))
K' = R(SiLU(P K_normalized_pre_RoPE))
Z  = Q' (K'^T V)
r(T) = sqrt(mean_channel(T^2) + 1e-6)
Y  = S + alpha r(S) Z / r(Z)
```

The output then goes through the original output projection. `linear_pair_step=1` takes the first 32 complex pairs (21 X, 11 Y, 0 Z). The sensitivity setting `2` takes alternating pairs 0,2,...,62 (11 X, 10 Y, 11 Z). Both the channel selector and the frequencies change. The two settings cannot isolate the effect of the Z axis.

`rola_triton.py` supports non-contiguous V, BF16/FP16 operands, head dimension 128 and native complex64 phases. It splits K over 16 parts, accumulates two real 32×128 contexts in FP32, reduces deterministically, then fuses the two query products, RMS alignment and output addition. All linear-branch matrix operands are BF16. It never builds a token-pair score matrix for this branch. Run the GPU check through the idle guard before measuring, including lengths 1, 63, 64, 129, 1031 and 13731, independent complex-rotation references and a ragged batch.

## Reproduction in the existing lab environment

The launcher is specific to the existing 4090 deployment. It uses a versioned `src-*` snapshot under the NAS study directory, the lab's `pixal3d-run` wrapper, the checked b821f7f runtime, the `mcscore14` harness and runner, and the historical `hrspd15/run39` inputs and pure DA15 digests. Model, fixture, driver and upstream extensions are external. Use the project access rules, NAS mount and path verification, and a fresh tmux window. Do not launch over a running or completed run directory. All runs use one verified idle physical GPU bound by UUID. Keep and verify the full stdout and guard release log.

Select a fresh source name and run IDs. Export `pixal3d/` and `experiments/hr_rola_20261218/` from this branch into the source directory. From the existing study directory, the command sequence is:

```bash
experiment=src-EXAMPLE/experiments/hr_rola_20261218
bash "$experiment/launch.sh" test_kernels.py
bash "$experiment/launch.sh" sweep.py prefix_run
bash "$experiment/launch.sh" sweep.py xyz_run --pair-step 2 --alignment
bash "$experiment/render.sh" prefix_run prefix_views --workers 4
bash "$experiment/render.sh" xyz_run xyz_views --workers 4 --frame-from prefix_views
bash "$experiment/render.sh" prefix_run prefix_orbit --workers 4 --orbit-from prefix_views
bash "$experiment/render.sh" xyz_run xyz_orbit --workers 4 --orbit-from xyz_views
```

Weights 0.1 through 0.9, SDPA, and pure DA15 share the same original HR coordinate, noise and conditioning hashes for each sample. DA15 uses the historical neighbor layout, 64×64 blocks, stable per-head ranking at 85% skip, pooled logits and mixed probabilities rounded to BF16 (FP32 matmul/softmax), then FP16 execution of every retained block. The sparse set is recomputed on each trajectory. The timed alternatives use identical routing code.

Each sample has one unmeasured warmup and two formally timed trajectories per method, in mirrored order. Time includes rebuilding the layout and the complete 12-step HR sampler. It excludes model loading, prior stages, raw mesh decoding, rendering, and texture. Decoder times in the manifest are incidental and may include autotuning. Each formal latent has to match its warmup digest. SDPA and DA15 must also match historical digests. `--only decode` requires complete trial records and resumes from verified original NPZ files. The renderer uses no geometry repair or material. If a secondary shape extends past the shared camera, rerender the primary views using `--include-run xyz_run` and use those new cameras for both projections and all associated orbits.

A separate optional diagnostic on the pure DA warmup compares sparse and dense outputs on the identical live Q/K/V for all 630 calls. It measures the direction of the actual rounded additive correction and squared local error after 0.1 and 0.9 fusion. The sampler always receives S in these probes. Neither probe tensors nor extra kernels appear in formal timing. This diagnostic does not measure the quality of decoded meshes.

## Offline validation

For each projection put trial JSONs, mesh manifests and optional alignment NPZs in `raw/`, matched images and camera files in `views/`, optional WebP atlases and their manifests in `orbit/`, and the clean guard log in `run.log` with its final `EXIT=0` line. Keep `references.json` next to these directories or generate it using `--reference-outputs` with the historical project outputs. The secondary run lives in `xyz/` under the primary results directory. Python requires Pillow and NumPy. The static boards also use macOS fonts.

```bash
python3 -B -m unittest -v test_gallery test_summary test_alignment test_subpixel
CUDA_VISIBLE_DEVICES="" python3 -B -m unittest -v test_storage
python3 summarize.py "$RESULTS"
python3 summarize.py "$RESULTS/xyz" --step 2
python3 summarize_alignment.py "$RESULTS/xyz"
python3 alignment_board.py "$RESULTS/xyz"
python3 boards.py "$RESULTS" --compare-xyz
python3 boards.py "$RESULTS/xyz" --step 2
python3 gallery.py "$RESULTS/xyz" --step 2
python3 gallery.py "$RESULTS" --compare-xyz
python3 archive_index.py "$RESULTS" prefix_run xyz_run
python3 pack_gallery.py "$RESULTS" "$RESULTS/viewer.zip"
```

The main gallery needs its relative image directories. It works as a local HTML file. Angles 25°, 115° and 215° use the large three-view sheets. Other angles, when present, use lossless 6×6 atlases in increasing azimuth from 5° to 355°. No network connection is required. Speedup is a ratio of equally weighted four-sample mean total times. The two rounds measure repeatability on fixed inputs and are not independent seeds.

The renderer preserves very small decoder outputs at the same camera scale. If the rasterizer hits no sample, the renderer verifies that every face ID is still empty and that the summed projected area is below one supersampled pixel. Only these angles can show plain background. Camera manifests record their areas as `subpixel_misses`. The offline audit checks the true blank RGB values at each such angle and the gallery labels them. Unexplained blank views and clipping remain errors.

The archive index also verifies CPU `views.log` and `orbit.log`, including their exit lines. Run the optional independent readback from the server run root with a CPU-only PyTorch environment, using `CUDA_VISIBLE_DEVICES="" python -B verify_storage.py prefix_run` and then the same for the second run. The corresponding `storage.log` in each results directory includes the exit line. It records hashes of the latent feature bytes, the original mesh NPZ and the entire saved PT file separately. The CPU storage test requires a NumPy version compatible with the installed PyTorch. The archive index does not calculate mesh quality metrics.

The diagnostic compares the realized 0.1 increment `d` to the missing output `e = D - S` from SDPA on the same operands. For a group of calls, the squared error decreases exactly when the cosine between `d` and `e` exceeds `norm(d) / (2 * norm(e))`. Sums are over original elements, including all tokens. Entries in `alignment_heads.csv` group the 21 forwards by image, layer and head before comparing each pair of squared errors. The frozen probes have no feedback into the trajectory.

`alignment_breakdown.csv` separates layer 0 head 5 from the remaining heads and reports its share of the original sum of squared errors. Its last column gives the fractional saving attainable by an oracle choosing between 0 and 0.1 independently at every head invocation on the original trajectory. It uses dense outputs only for offline analysis and does not bound other weights, gating at finer granularity, or end-to-end behavior.

The two-round timing for one secondary configuration showed a large discrepancy. A separate replication of tower SDPA, DA15 and 0.7 uses the same physical GPU, freshly checked for availability, with `bash "$experiment/launch.sh" sweep.py replication --samples 1_img --weights 7 --pair-step 2 --only flow`. Place that run's log and raw JSON in `xyz/recheck/run.log` and `xyz/recheck/raw/1_img.json`. Run `python3 audit_recheck.py "$RESULTS"`. The full grid always preserves the original measurements.
