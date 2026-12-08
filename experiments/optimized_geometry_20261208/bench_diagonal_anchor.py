"""Test a same-budget diagonal tile rescue over the complete HR sampler."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from bench import models, samplers, stage_input
from run_neighbor import build_layout


MODES = ("sdpa", "native", "native_diagonal", "neighbor", "neighbor_diagonal")


class DiagonalRescue:
    def __init__(self, device):
        self.route = executor._route_sm89_probability
        self.replaced = torch.zeros((), dtype=torch.int64, device=device)
        self.calls = 0

    def __call__(self, probability, anchors, anchor_ids, **options):
        plan = self.route(probability, anchors, anchor_ids, **options)
        blocks = probability.size(-1)
        slots = torch.arange(plan.block_ids.size(-1), device=probability.device)
        diagonal = torch.arange(blocks, dtype=plan.block_ids.dtype, device=probability.device).view(1, 1, -1, 1)
        kept = slots < (plan.fp8_counts + plan.fp16_counts).unsqueeze(-1)
        local_slots = plan.block_ids == diagonal
        present = (local_slots & kept).any(-1, keepdim=True)
        safe_ids = plan.block_ids.masked_fill(~kept, 0)
        evict = probability.gather(-1, safe_ids.long()).masked_fill(~kept, torch.inf).argmin(
            dim=-1, keepdim=True)
        # Swapping preserves both phase counts and the compact row permutation.
        old_diagonal = local_slots.int().argmax(dim=-1, keepdim=True)
        current = plan.block_ids.gather(-1, evict)
        rescue = ~present & kept.any(-1, keepdim=True)
        ids = torch.where(rescue & (slots == evict), diagonal, plan.block_ids)
        ids = torch.where(rescue & local_slots.any(-1, keepdim=True) & (slots == old_diagonal), current, ids)
        self.replaced.add_(rescue.sum())
        self.calls += 1
        return replace(plan, block_ids=ids.contiguous())


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    rows = []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords), logical_block=64, enable_anchors=False,
        )
        neighbor, _ = build_layout(noise.coords, native)
        for mode in MODES:
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                    "backend": "anemoi", "layer": layer,
                    "sparse_config": SparseConfig(sparsity_ratio=.5),
                    "quant_config": QuantConfig(int8_ratio=.75, fp16_ratio=.25),
                }
            use_neighbor = mode.startswith("neighbor")
            rescue = DiagonalRescue(noise.coords.device) if mode.endswith("diagonal") else None
            layout_calls = 0

            def cached(device, *, frames, height, width, logical_block, enable_anchors):
                nonlocal layout_calls
                assert (frames, height, width, logical_block, enable_anchors) == (
                    1, 1, len(noise.coords), 64, False)
                layout_calls += 1
                return neighbor

            with ExitStack() as stack:
                if use_neighbor:
                    stack.enter_context(patch.object(executor, "materialize_ragged_2d_layout", cached))
                if rescue is not None:
                    stack.enter_context(patch.object(executor, "_route_sm89_probability", rescue))
                result = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **sampler_cfg["params"])
            assert len(result.pred_x_t) == 12 and torch.equal(result.samples.coords, noise.coords)
            assert layout_calls == (630 if use_neighbor else 0)
            assert rescue is None or rescue.calls == 630
            actual = result.samples.feats.float()
            assert torch.isfinite(actual).all()
            if mode == "sdpa":
                reference = actual
            mse = (actual - reference).square().mean().item()
            row = {"sample": name, "mode": mode, "tokens": len(noise.coords), "mse": mse,
                   "relative_rmse": mse ** .5 / reference.square().mean().sqrt().item(),
                   "diagonal_swaps": rescue.replaced.item() if rescue is not None else 0}
            rows.append(row)
            print("DIAGONAL_METRIC", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("DIAGONAL_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
