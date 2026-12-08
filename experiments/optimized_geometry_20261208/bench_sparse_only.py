"""Run all five latent ablation arms with identical fixed HR conditioning."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from bench import models, samplers, stage_input
from run_neighbor import build_layout
from run_sparse_only import full_precision_tiles


MODES = ("sdpa", "hr50", "neighbor50", "native_fp16", "neighbor_fp16")


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    rows = []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords),
            logical_block=64, enable_anchors=False,
        )
        layout, _ = build_layout(noise.coords, native)
        for mode in MODES:
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                    "backend": "anemoi", "layer": layer, "sparse_config": SparseConfig(sparsity_ratio=.5),
                    "quant_config": QuantConfig(int8_ratio=.75, fp16_ratio=.25),
                }
            uses_neighbors = mode.startswith("neighbor")
            pure = mode.endswith("fp16")
            count = 0

            def cached(device, *, frames, height, width, logical_block, enable_anchors):
                nonlocal count
                assert (frames, height, width, logical_block, enable_anchors) == (
                    1, 1, len(noise.coords), 64, False)
                count += 1
                return layout

            with ExitStack() as stack:
                if pure:
                    calls = stack.enter_context(full_precision_tiles(layout if uses_neighbors else None))
                elif uses_neighbors:
                    stack.enter_context(patch.object(executor, "materialize_ragged_2d_layout", cached))
                output = sampler.sample(model, noise, cond=cond, neg_cond=neg,
                                        verbose=False, **sample_cfg["params"])
            assert len(output.pred_x_t) == 12 and torch.equal(output.samples.coords, noise.coords)
            if pure:
                assert calls == [630, 630 if uses_neighbors else 0]
            elif uses_neighbors:
                assert count == 630
            feats = output.samples.feats.float()
            assert torch.isfinite(feats).all()
            if mode == "sdpa":
                reference = feats
            mse = (feats - reference).square().mean().item()
            rms = mse**.5
            row = {"sample": name, "mode": mode, "tokens": len(noise.coords),
                   "mse": mse, "rmse": rms, "relative_rmse": rms / reference.square().mean().sqrt().item()}
            rows.append(row)
            print("FIXED_HR", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("FIXED_HR_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
