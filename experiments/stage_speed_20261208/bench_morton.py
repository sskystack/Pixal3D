"""Ablate spatial token grouping inside SM89 DraftAttention2 only."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, anemoi_attention

from bench import difference, models, samplers, stage_input
from graph_attention import GraphAttention
from profile_regions import Regions, attention


def morton_permutation(xyz):
    xyz = xyz.to(torch.int64)
    xyz = xyz - xyz.amin(0)
    if xyz.amax().item() >= 2**21:
        raise ValueError("Morton code needs at most 21 bits per axis")
    code = torch.zeros(len(xyz), dtype=torch.int64, device=xyz.device)
    for bit in range(21):
        for axis in range(3):
            code |= ((xyz[:, axis] >> bit) & 1) << (3 * bit + axis)
    order = code.argsort(stable=True)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(len(order), device=order.device)
    return order, inverse


def block_extent(xyz):
    """Mean longest extent of occupied 64-token blocks, in voxel units."""
    return sum(float((b.amax(0) - b.amin(0)).amax()) for b in xyz.float().split(64)) / ((len(xyz) + 63) // 64)


class MortonAttention:
    def __init__(self, runner, order, inverse):
        self.runner = runner
        self.order = order
        self.inverse = inverse

    def __call__(self, q, k, v, **kwargs):
        assert q.size(1) == k.size(1) == v.size(1) == len(self.order)
        operands = [tensor.index_select(1, self.order) for tensor in (q, k, v)]
        return self.runner(*operands, **kwargs).index_select(1, self.inverse)


@torch.inference_mode()
def compare(model, sampler, stage, noise, options, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter()
    xyz = noise.coords[:, 1:]
    # The original input remains untouched. The permutation is reused by every layer.
    order, inverse = morton_permutation(xyz.cpu())
    order, inverse = order.to(xyz.device), inverse.to(xyz.device)
    torch.cuda.synchronize()
    layout_s = time.perf_counter() - start
    assert torch.equal(order[inverse], torch.arange(len(xyz), device=xyz.device))
    xyz_cpu = xyz.cpu()
    locality = {"native": block_extent(xyz_cpu), "morton": block_extent(xyz_cpu[order.cpu()])}

    modes = {"sdpa": (0, None, None)}
    for ratio in (.5, .8):
        for grouping in ("native", "morton"):
            graph = GraphAttention() if stage == "lr" else None
            runner = graph
            if grouping == "morton":
                runner = MortonAttention(graph or anemoi_attention, order, inverse)
            modes[f"{grouping}{int(ratio * 100)}"] = (ratio, runner, graph)

    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    latents = {}
    warmup_s = {}
    wall = {mode: [] for mode in modes}
    backend = {}

    def once(mode, profile=False):
        ratio, runner, graph = modes[mode]
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        if ratio:
            rescue = .25 if ratio == .5 else 0.
            sparse = SparseConfig(sparsity_ratio=ratio)
            quant = QuantConfig(fp16_ratio=rescue, int8_ratio=1.0 - rescue)
        for layer, block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = None if not ratio else {
                "layer": layer, "backend": "anemoi", "sparse_config": sparse, "quant_config": quant,
                **({"anemoi_runner": runner} if runner is not None else {}),
            }
        graph_before = graph.calls if graph is not None else 0
        regions = Regions() if profile else None
        if regions is not None:
            regions.install(attention, "draft_attention2", "self_backend")
            regions.install(attention, "sparse_scaled_dot_product_attention",
                            lambda *args: "self_backend" if len(args) == 1 else "cross_backend")
        try:
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = sampler.sample(model, noise, **options)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if regions is not None:
                assert len(regions.events["self_backend"]) == 630
                backend[mode] = regions.totals()["self_backend"] / 1000
        finally:
            if regions is not None:
                regions.restore()
        output = result.samples
        assert len(result.pred_x_t) == 12 and torch.equal(output.coords, noise.coords)
        if graph is not None:
            assert graph.calls - graph_before == 630
        candidate = output.feats.cpu()
        assert torch.isfinite(candidate).all()
        if mode in latents:
            assert torch.equal(candidate, latents[mode]), (stage, mode, "same-input repeat differs")
        else:
            latents[mode] = candidate
        return elapsed

    try:
        for mode in modes:
            warmup_s[mode] = once(mode)
            print("MORTON_WARMUP", stage, mode, warmup_s[mode], flush=True)
        # Reverse the measured order each repeat to reduce monotonic timing drift.
        for repeat in range(repeats):
            order_of_modes = list(modes) if repeat % 2 == 0 else reversed(list(modes))
            for mode in order_of_modes:
                wall[mode].append(once(mode))
        for mode in modes:
            once(mode, profile=True)
        return {
            "tokens": len(xyz), "layout_s": layout_s, "mean_block_longest_extent_voxels": locality,
            "modes": {mode: {
                "first_s": warmup_s[mode], "stage_s": wall[mode], "median_stage_s": median(wall[mode]),
                "self_backend_s": backend[mode], "vs_sdpa": difference(latents["sdpa"], latents[mode]),
                **({"vs_native": difference(latents[mode.replace("morton", "native")], latents[mode])}
                   if mode.startswith("morton") else {}),
            } for mode in modes},
        }
    finally:
        for block in model.blocks:
            block.self_attn.draft_attention2_options = None


def run(args):
    assert torch.cuda.get_device_capability() == (8, 9)
    assert args.repeats >= 2
    stage = args.stage
    resolution = {"lr": 512, "hr": 1024}[stage]
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"][f"shape_slat_flow_model_{resolution}"])).eval().cuda()
    results = {}
    for sample in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, stage, args.coords / sample / "sdpa", args.conditions / sample)
        print("MORTON_CASE", sample, stage, len(noise.coords), flush=True)
        options = {"cond": cond, "neg_cond": neg, "verbose": False, **sample_cfg["params"]}
        result = compare(model, sampler, stage, noise, options, args.repeats)
        results[sample] = result
        print("MORTON_RESULT", stage, sample, json.dumps(result, allow_nan=False), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "stage": stage, "seed": 42, "steps": 12, "backend_calls": 630, "samples": results,
    }, indent=2, allow_nan=False) + "\n")
    print("MORTON_BENCH_DONE", stage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--stage", choices=("lr", "hr"), required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
