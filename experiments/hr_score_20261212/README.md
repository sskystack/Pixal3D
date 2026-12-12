# HR final-step routing interventions

This experiment targets the 64-token spatial layout with 50% of the block pairs skipped. The first eleven HR steps are shared across the seven sparse arms. Only layer 0, head 5 is changed at step 12. Layer and head IDs are zero-based. The reference mesh uses the full SDPA trajectory.

## Reproduce

The experiment uses the existing 4090 installation, Anemoi SM89, model files, fixed image conditions and archived SDPA and dynamic latents. Paths are set in `launch.sh` and `test_routes.py`. Run the launcher from a new tmux window on the research host with a fresh result directory. It uses one GPU, validates the baseline before continuing, then runs the raw Shape Decoder and CPU renderer. Do not reuse results after changing the model, algorithm or seeds.

```bash
bash launch.sh "$OUT" 0_img 1_img 4_img 10_img
python3 verify.py "$OUT" --historical "$PRIOR/all-rays.csv.gz"
python3 summarize.py "$OUT"
python3 viewer.py "$OUT"
```

The optional historical input is the earlier HR_ALL_HOLE_CAUSES_20261210 export. The final three scripts only need NumPy and Python. For local analysis transfer the four per-sample `masks.npz` and `audit.json` files plus the `figures` directory. The viewer embeds the original contact sheets and uses SVG viewports to display matching panels.

## Controls and interpretation

- In the base arm, project 128 uniformly sampled active queries through the same per-layer Q/K/V in FP32. Each scan row lists squared norms of the dense output, masked minus dense, native minus masked, and native minus dense, in head space before the output projection. The two differences can have a nonzero cross term. Absolute squared error shares do not establish causal shares in mesh damage.
- The code audits every query for L0/H5. It checks the same input Q/K/V and identical outputs at the other heads of this layer across all interventions. Later layers remain adaptive. Saved masks come from the physical plan.
- Reverse changes the order of ties among exact zeros only. Log recomputes the mixed score from the same BF16-rounded logits with FP64 log-softmax and logaddexp. Row distributes the same total tile and precision counts as evenly as possible. Diag swaps the last-ranked retained block for the diagonal within the same row and precision tier.
- FP32 uses the original mask with FP32 arithmetic, then casts back to the model dtype. Oracle bypasses the masked result for this head with dense FP32. For these two modes the saved masks and `missed` describe the original kernel run before the output replacement. The viewer and summary report effective coverage for the oracle.
- Per-image three-view gap fractions exclude reference silhouettes within five pixels of the background. The ±4-voxel test uses the nearest visible depth along each ray. It is not a watertightness or face-identity test. No latency conclusions should be drawn from diagnostic runs on shared hardware.
