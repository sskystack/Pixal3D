"""Factorial HR neighbor-layout test using the real SM89 Q64/Q128 paths."""
from argparse import ArgumentParser
from contextlib import ExitStack
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from anemoi.layers.attention.mpa import executor

from analyze_morton import capture_qkv
from bench import models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride, phase_route
from run_neighbor import build_layout


class Audit:
    def __init__(self, layout, selected, score_mode):
        self.layout = layout
        self.size = layout.logical_block
        self.selected = layout.inverse[selected] // self.size
        self.score_mode = score_mode
        self.route_native = executor._route_sm89_probability
        self.launch_native = executor.native_k64_mixed_attention
        self.executions = []
        self.diagonals = []
        self.zeros = []
        self.cutoff_ties = []
        self.logical_pairs = []
        self.token_pairs = []
        self.physical_pairs = []
        self.total = int(layout.counts.sum()) ** 2
        self.counts = layout.counts.long()
        self.physical_counts = layout.slot_valid.reshape(-1, 64).sum(-1).long()

    def route(self, score, anchors, anchor_ids, **kwargs):
        plan = phase_route(score, self.route_native, kwargs) if self.score_mode != "fp16" else self.route_native(
            score, anchors, anchor_ids, **kwargs)
        slots = torch.arange(plan.block_ids.size(-1), device=score.device)
        counts = plan.fp8_counts + plan.fp16_counts
        kept = slots < counts.unsqueeze(-1)
        ids = plan.block_ids.long().masked_fill(~kept, 0)
        q = self.selected
        diagonal = ((ids[0, 5, q] == q[:, None]) & kept[0, 5, q]).any(-1)
        self.diagonals.append(diagonal)
        self.zeros.append((torch.isneginf(score[0, 5]) if self.score_mode == "log" else (score[0, 5] == 0)).sum())
        head_score = score[0, 5]
        threshold = head_score.gather(1, ids[0, 5]).masked_fill(~kept[0, 5], torch.inf).amin()
        self.cutoff_ties.append((head_score == threshold).sum())
        self.logical_pairs.append(counts.sum(dim=-1))
        self.token_pairs.append(((self.counts[ids] * kept).sum(-1) * self.counts).sum(-1))
        return plan

    def kernel(self, query, key, value, ids8, counts8, ids16, counts16, valid, **kwargs):
        assert kwargs["query_block"] == self.size and ids8.data_ptr() == ids16.data_ptr()
        # K packs in units of 64. At Q128, logical K blocks lower to two adjacent K64 tiles.
        valid_counts = valid[0].long()
        assert valid_counts.shape == self.physical_counts.shape
        slots = torch.arange(ids8.shape[-1], device=ids8.device)
        live = slots < (counts8 + counts16).unsqueeze(-1)
        ids = ids8.long().masked_fill(~live, 0)
        passed = ((valid_counts[ids] * live).sum(-1) * self.counts).sum(-1)
        self.physical_pairs.append(passed)
        self.executions.append((query.shape[-2], key.shape[-2], ids8.shape[-2], valid.shape[-1]))
        return self.launch_native(query, key, value, ids8, counts8, ids16, counts16, valid, **kwargs)

    def arm(self, stack):
        stack.enter_context(patch.object(executor, "materialize_ragged_2d_layout", return_value=self.layout))
        stack.enter_context(patch.object(executor, "_route_sm89_probability", self.route))
        stack.enter_context(patch.object(executor, "native_k64_mixed_attention", self.kernel))
        if self.score_mode != "fp16":
            stack.enter_context(patch.object(executor, "sm89_h3_draft_probability", ScoreOverride(self.score_mode).score))

    def result(self, expected):
        assert len(self.executions) == expected and len(self.diagonals) == expected
        assert len(set(self.executions)) == 1
        logical, physical = torch.stack(self.token_pairs), torch.stack(self.physical_pairs)
        assert torch.equal(logical, physical), "Native token pair count differed from logical route"
        share = logical.double() / self.total
        diag = torch.stack(self.diagonals)
        zeros = torch.stack(self.zeros)
        return {"logical_block_size": self.size, "block_count": len(self.counts),
                "block_min": int(self.counts.min()), "block_max": int(self.counts.max()),
                "executed_q_block_size": self.size, "executed_k_tile_size": 64,
                "kernel_shapes": list(self.executions[0]), "calls": expected,
                "retained_logical_pairs_per_head": sorted(set(torch.stack(self.logical_pairs).flatten().tolist())),
                "valid_token_pair_fraction": share.mean().item(), "pair_fraction_min": share.min().item(),
                "pair_fraction_max": share.max().item(),
                "head5_l0_own_kept_forwards": diag[::30].sum(0).tolist(),
                "head5_last_l0_own_kept": diag[-30 if expected == 630 else 0].tolist(),
                "head5_last_l0_zeros": int(zeros[-30 if expected == 630 else 0]),
                "head5_last_l0_cutoff_ties": int(torch.stack(self.cutoff_ties)[-30 if expected == 630 else 0]),
                "query_block_ids": self.selected.tolist()}


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sc = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sc["name"])(**sc["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model, "hr", args.coords, args.conditions)
    rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    params = sc["params"]
    selected = torch.tensor([12105, 8069, 2923, 4437], device=noise.coords.device)
    assert noise.coords[selected, 1:].tolist() == [[48, 31, 51], [34, 18, 58], [16, 41, 38], [22, 52, 31]]
    qkv = capture_qkv(model, sampler, noise, cond, neg, params, (600,))[600]
    q, k, v = [x.unsqueeze(0).contiguous() for x in qkv.unbind(1)]
    quant = QuantConfig(int8_ratio=.75, fp16_ratio=.25)
    visual = VisualLayout(video_shape=(1, 1, len(noise.coords)))
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    layouts, budgets = {}, {}
    score_modes = ("bf16",) if args.bf16_only else ("fp16", "log")
    for size in (64, 128):
        native = executor.materialize_ragged_2d_layout(noise.coords.device, frames=1, height=1,
                                                     width=len(noise.coords), logical_block=size,
                                                     enable_anchors=False)
        layouts[size], _ = build_layout(noise.coords, native)
        budgets[size] = SparseConfig(sparsity_ratio=.5, query_block_size=size)
        assert torch.equal(layouts[size].indices[layouts[size].inverse],
                           torch.arange(len(noise.coords), device=noise.coords.device))
        for mode in score_modes:
            key = f"{size}_{mode}"
            audit = Audit(layouts[size], selected, mode)
            with ExitStack() as stack:
                audit.arm(stack)
                out = anemoi_attention(q, k, v, layout=visual, layer=0, sparse_config=budgets[size],
                                       quant_config=quant)
            assert out.shape == q.shape and torch.isfinite(out).all()
            results[key] = {"fixed_forward20": audit.result(1)}
            print("BLOCK_PROBE", key, json.dumps(results[key]), flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.probe_only:
        return

    variants = [(0, "sdpa"), *((size, mode) for mode in score_modes for size in (64, 128))]
    if args.reference_latent is not None:
        coords, reference = torch.load(args.reference_latent, map_location="cpu", weights_only=True)
        assert torch.equal(coords, noise.coords.cpu())
        reference = reference.cuda()
        variants = variants[1:]
    for size, mode in variants:
        torch.set_rng_state(rng[0])
        torch.cuda.set_rng_state(rng[1])
        key = "sdpa" if not size else f"{size}_{mode}"
        audit = Audit(layouts[size], selected, mode) if size else None
        for layer, block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = None if not size else {
                "backend": "anemoi", "layer": layer, "sparse_config": budgets[size], "quant_config": quant,
            }
        start = time.perf_counter()
        with ExitStack() as stack:
            if audit:
                audit.arm(stack)
            sampled = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **params)
        assert len(sampled.pred_x_t) == 12 and torch.equal(sampled.samples.coords, noise.coords)
        observed = sampled.samples.feats.float()
        assert torch.isfinite(observed).all()
        if not size:
            reference = observed
        mse = (observed - reference).square().mean().item()
        stats = {"mse": mse, "rmse": mse**.5, "relative_rmse": mse**.5 / reference.square().mean().sqrt().item(),
                 "seconds_instrumented": time.perf_counter() - start}
        if audit:
            stats.update(audit.result(630))
        folder = args.output / key
        folder.mkdir(exist_ok=True)
        torch.save((noise.coords.cpu(), observed.cpu()), folder / "shape_hr.pt")
        results.setdefault(key, {})["complete_hr"] = stats
        (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print("BLOCK_LATENT", key, json.dumps(stats), flush=True)
    print("BLOCK_LATENT_DONE", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--bf16-only", action="store_true")
    parser.add_argument("--reference-latent", type=Path)
    run(parser.parse_args())
