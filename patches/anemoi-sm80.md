# Anemoi on A100 for Pixal3D

The patch targets upstream Anemoi commit `97a1c8b`. In a separate checkout of that revision, apply the patch and compile with the Python environment used for Pixal3D inference. The tested environment has PyTorch 2.6.0+cu124 and CUDA Toolkit 12.4.

```bash
pixal_repo=$(git rev-parse --show-toplevel)
git clone https://github.com/anemoi-project/anemoi.git ../anemoi-sm80
cd ../anemoi-sm80
git checkout --detach 97a1c8b
git apply "$pixal_repo/patches/anemoi-sm80.patch"
MPA_BUILD_COMPONENTS=sm80 MPA_CUDA_ARCH_LIST=8.0 bash scripts/build_attention_cuda.sh
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
python "$pixal_repo/tools/probes/anemoi_sm80/verify_port.py"
cd "$pixal_repo"
```

Use `--draftattention2-backend anemoi` with `--draftattention2-hr`, `--draftattention2-lr`, or both. The public Anemoi entry point selects the extension on SM80. Sparsity is the skipped fraction of all blocks. The FP16 ratio is the high-precision fraction of the retained blocks. Both phases use FP16 PV. The low-precision phase uses INT8 QK and the high-precision phase uses FP16 QK. The two phases share the online softmax.

The SM80 path supports prefix-free visual self-attention with matching Q/K/V shapes, Q64 × K64 blocks, head dimensions 64 and 128, and FP16 or BF16 input. BF16 input is packed to FP16 and output is restored to BF16. Packing, FP16 conversion and optional MaxPool are fused with Triton. A second Triton kernel restores token order and output dtype. MeanPool uses the existing PyTorch FP32 reduction order. DraftMap scoring, routing, Q/K quantization and attention use the native CUDA extension. Empty routed rows return zero. Prefix attention, Q128, NVFP4 and K smoothing are outside this implementation.
