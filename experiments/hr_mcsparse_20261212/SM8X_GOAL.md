# Pixal3D HR MC-Sparse inference evaluation

This inference task uses the measurement, fusion, and numerical validation practices and the kernel attribution tool from [ResearchBoost-Agent f55512b](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/f55512babed53dbe80f81c76eebcbf94b439b44a). It has no optimizer, loss, backward pass or convergence criterion.

## Fixed workload

- One public Pixal3D image per GPU. Preserve the exact stored noise, voxel coordinates, projective and global conditions. Use 0_img, 1_img, 4_img and 10_img. Use NHD post-RoPE tensors with the original per-operand strides.
- Compare with the unoptimized local BF16 port in ada.py and pixal_mc.py at bdc2758. Pin public MC-Sparse at 880f4859faf3621e70ec736546d9839420b76ab4. Its token_sparse.py has SHA-256 1fa88d0f066705e2f924ba228b125f5b318fb5b7906e6f36befa44cd132acddf.
- Evaluate MC15 first. MC42 tests a higher KV density. Keep the group size 128, BF16 QKV, BF16 token probabilities, exact original top-k ordering, cached correction, separate CFG slots and the original division of 630 HR calls into 21 full, 58 calibrations and 551 reuses. Do not change Pixal3D weights or the sampler.
- The objective is to reduce steady-state latency of the complete NHD attention interface and confirm a benefit in all 12 HR steps together. Report any cost moved to calibration. Report cold time and allocated peak separately. The deployment targets are A100 SM80 and 4090 SM89.

## Frozen acceptance criteria

Run judge_run.sh on the allocated GPU. sm8x.sha256 locks the evaluation and reference path before optimization. Record the upstream SHA, fixture SHA and candidate SHA from each result. Aborts, missing results, changed workload, stale slots and kernel fallbacks invalidate the trial. Keep the run directory unique.

1. Check the unmodified device-local reference twice. Reject a one-bit mutation for each checked field. Require exact bytes for the complete output, permutation, indices, residual and, on calibration, LSE. Check the actual recorded output of the capture for reuse. Every candidate has to pass the same comparisons before timing. No precision tolerance.
2. Profile independently with Kineto and run the original kernel_util.py on the trace. Treat the byte model as a lower bound. No hardware bandwidth or cache-hit claim follows from it.
3. Screen configurations with short windows only. For the final microbenchmark warm up each implementation with 20 calls and use 3 ABBA cycles of 35 calls per window. Synchronize at window boundaries. Keep the same GPU UUID throughout. Mark a non-dedicated or noisy result as exploratory. For a clean timing require no external GPU process, under 512 MiB in use and utilization at most 5% before and after the process. Require a window range relative to median of at most 10%, and remeasure gains smaller than the larger of 1% and twice the range. Preserve invalid attempts.
4. Execute the identical implementation in complete 12-step Pixal3D sampling. Check every x_t and x0 with --with-steps. Require exact terminal latent, coordinates, zero fallbacks and complete positive/negative slots. Interleave complete runs, excluding one warmup per method. For timing, exclude profiler runs. An inference run includes the denoiser, attention and sampler, excluding model loading, the VAE and textures. Report the observed dispersion.
5. Never select a code path based on evaluation, filenames or input values. Respect the GPU booking window and release the device when the actual work is done.
