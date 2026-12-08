"""Measure disjoint CUDA stream intervals in the full LR/HR DiT samplers."""
import argparse
from collections import defaultdict
from functools import wraps
import json
from pathlib import Path
import time

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from bench import attention, models, samplers, stage_input
from graph_attention import GraphAttention


class Regions:
    def __init__(self):
        self.events = defaultdict(list)
        self.originals = []

    def install(self, owner, name, tag):
        original = getattr(owner, name)

        @wraps(original)
        def measured(*args, **kwargs):
            region = tag if isinstance(tag, str) else tag(*args)
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            out = original(*args, **kwargs)
            stop.record()
            self.events[region].append((start, stop))
            return out

        self.originals.append((owner, name, original))
        setattr(owner, name, measured)

    def restore(self):
        for owner, name, original in reversed(self.originals):
            setattr(owner, name, original)

    def totals(self):
        torch.cuda.synchronize()
        return {k: sum(a.elapsed_time(b) for a, b in pairs) for k, pairs in self.events.items()}


def regions_for(model, sampler):
    p = Regions()
    p.install(sampler, "sample", "sampler")
    p.install(model, "forward", "dit")
    p.install(attention, "draft_attention2", "self_backend")
    p.install(attention, "sparse_scaled_dot_product_attention",
              lambda *args: "self_backend" if len(args) == 1 else "cross_backend")
    for block in model.blocks:
        p.install(block, "forward", "block")
        self_attn = block.self_attn
        p.install(self_attn, "forward", "self")
        p.install(self_attn.to_qkv, "forward", "self_linear")
        p.install(self_attn.to_out, "forward", "self_linear")
        p.install(self_attn.q_rms_norm, "forward", "self_rms_norm")
        p.install(self_attn.k_rms_norm, "forward", "self_rms_norm")
        p.install(self_attn.rope, "forward", "self_rope")
        p.install(block.cross_attn, "forward", "cross")
        p.install(block.cross_attn.proj_linear, "forward", "cross_img_proj")
        p.install(block.mlp, "forward", "mlp")
    return p


def additive(p):
    def between(parent, *children):
        delta = p[parent] - sum(p[x] for x in children)
        assert delta >= 0, (parent, children, delta)
        return delta

    values = {
        "self_backend": p["self_backend"], "self_linear": p["self_linear"],
        "self_rms_norm": p["self_rms_norm"], "self_rope": p["self_rope"],
        "self_other": between("self", "self_backend", "self_linear", "self_rms_norm", "self_rope"),
        "cross_backend": p["cross_backend"], "cross_img_proj": p["cross_img_proj"],
        "cross_other": between("cross", "cross_backend", "cross_img_proj"),
        "mlp": p["mlp"], "block_other": between("block", "self", "cross", "mlp"),
        "dit_other": between("dit", "block"), "sampler_other": between("sampler", "dit"),
    }
    assert abs(sum(values.values()) - p["sampler"]) < 1e-5
    return values


@torch.inference_mode()
def run(args):
    pref = json.loads((args.model / "pipeline.json").read_text())["args"]
    cfg = pref["shape_slat_sampler"]
    sampler = getattr(samplers, cfg["name"])(**cfg["args"])
    torch.manual_seed(42)
    for stage, res, ratios in (("lr", 512, (0, .5, .8)), ("hr", 1024, (0, .5))):
        model = models.from_pretrained(str(args.model / pref["models"][f"shape_slat_flow_model_{res}"]))
        model = model.eval().cuda()
        noise, cond, neg = stage_input(model, stage, args.coords, args.conditions)
        options = dict(cond=cond, neg_cond=neg, verbose=False, **cfg["params"])
        for ratio in ratios:
            graph = GraphAttention() if stage == "lr" and ratio != 0 else None
            if ratio:
                rescue = .25 if ratio == .5 else 0.
                sparse, quant = SparseConfig(sparsity_ratio=ratio), QuantConfig(int8_ratio=1-rescue, fp16_ratio=rescue)
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if not ratio else {
                    "layer": layer, "sparse_config": sparse, "quant_config": quant, "backend": "anemoi",
                    **({"anemoi_runner": graph} if graph is not None else {}),
                }
            warm = sampler.sample(model, noise, **options).samples
            expected = warm.feats.cpu()
            del warm
            p = regions_for(model, sampler)
            try:
                torch.cuda.synchronize()
                wall = time.perf_counter()
                output = sampler.sample(model, noise, **options).samples
                torch.cuda.synchronize()
                wall = time.perf_counter() - wall
            finally:
                p.restore()
            parent = p.totals()
            assert torch.equal(output.coords, noise.coords) and torch.equal(output.feats.cpu(), expected)
            assert len(p.events["dit"]) == 21 and len(p.events["self_backend"]) == 630
            if graph is not None:
                assert graph.calls == 1260
            print("PROFILE", json.dumps({
                "stage": stage, "ratio": ratio, "tokens": len(noise.coords),
                "profiled_wall_s": wall, "sampler_stream_ms": parent["sampler"],
                "regions_ms": additive(parent), "inclusive_ms": parent,
                "counts": {k: len(pairs) for k, pairs in p.events.items()},
            }), flush=True)
            del output, p, graph
        del model, noise, cond, neg
        torch.cuda.empty_cache()
    print("FULL_PROFILE_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("model", "coords", "conditions"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(parser.parse_args())
