"""Pair complete Pixal3D LR/HR samplers on a fixed stage input."""
import argparse
import functools
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig

from graph_attention import GraphAttention
from pixal3d import models
from pixal3d.modules.sparse import SparseTensor
from pixal3d.modules.sparse.attention import modules as attention
from pixal3d.pipelines import samplers


def install_legacy_forward(repo):
    relative = "pixal3d/modules/sparse/attention/modules.py"
    source = subprocess.check_output(["git", "-C", str(repo), "show", f"71baff1:{relative}"], text=True)
    namespace = dict(vars(attention))
    exec(compile(source, f"71baff1:{relative}", "exec"), namespace)
    return namespace["SparseMultiHeadAttention"].forward


def difference(a, b):
    delta = a.float() - b.float()
    return {"exact": torch.equal(a, b), "mse": delta.square().mean().item(),
            "max_abs": delta.abs().max().item()}


class StageBenchmark:
    def __init__(self, args):
        self.args = args
        self.legacy_forward = install_legacy_forward(args.repo)
        self.candidate_forward = attention.SparseMultiHeadAttention.forward

    @torch.inference_mode()
    def compare(self, stage, sample, model, noise, *inputs, **kwargs):
        ratio = self.args.lr_ratio if stage == "lr" else self.args.hr_ratio
        fp16 = .25 if ratio == .5 else 0.0
        quant = QuantConfig(fp16_ratio=fp16, int8_ratio=1.0 - fp16)
        sparse = SparseConfig(sparsity_ratio=ratio)
        graph = GraphAttention() if stage == "lr" else None
        variant = "graph" if graph is not None else "direct"
        modules = [block.self_attn for block in model.blocks]
        saved = [module.draft_attention2_options for module in modules]
        assert len(modules) == 30
        kwargs["verbose"] = False
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        references = {}
        count = 0

        def count_forward(*_):
            nonlocal count
            count += 1

        hook = model.register_forward_pre_hook(count_forward)

        def once(mode, warmup):
            nonlocal count
            count = 0
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            attention.SparseMultiHeadAttention.forward = (
                self.legacy_forward if mode == "current" else self.candidate_forward
            )
            for layer, module in enumerate(modules):
                module.draft_attention2_options = None if mode == "sdpa" else {
                    "layer": layer, "sparse_config": sparse, "quant_config": quant,
                    "backend": "anemoi", **({"anemoi_runner": graph} if mode == "graph" else {}),
                }
            graph_before = graph.calls if graph is not None else 0
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = sample(model, noise, *inputs, **kwargs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            assert count == 21 and len(result.pred_x_t) == 12, (count, len(result.pred_x_t))
            x = result.samples
            assert torch.equal(x.coords, noise.coords)
            assert torch.isfinite(x.feats).all()
            if mode == "graph":
                assert graph.calls - graph_before == count * len(modules)
            feats = x.feats.cpu()
            if mode in references:
                assert torch.equal(references[mode], feats), (stage, mode, "repeat differs")
            else:
                references[mode] = feats
            ms = {"stage": stage, "mode": mode, "warmup": warmup, "sampler_s": elapsed,
                  "forward_calls": count, "attention_calls": count * len(modules),
                  "graph_replays": graph.calls - graph_before if graph else 0}
            print("SAMPLE", json.dumps(ms), flush=True)
            return result, elapsed

        try:
            modes = ("sdpa", "current", variant)
            timings = {mode: [] for mode in modes}
            baseline = None
            for mode in modes:
                out, _ = once(mode, True)
                if mode == "sdpa":
                    baseline = out
                del out
            for repeat in range(self.args.repeats):
                for mode in modes[repeat % 3:] + modes[:repeat % 3]:
                    out, elapsed = once(mode, False)
                    timings[mode].append(elapsed)
                    del out
            cold_graph = None
            cold_pairs = []
            if graph is not None and self.args.condition_dir:
                repeats = getattr(self.args, "cold_repeats", 1)
                for index in range(repeats):
                    graph = GraphAttention()
                    if repeats == 1:
                        order = ("graph",)
                    elif index % 2:
                        order = ("graph", "sdpa")
                    else:
                        order = ("sdpa", "graph")
                    pair = {}
                    for mode in order:
                        out, pair[mode] = once(mode, True)
                        del out
                    cold_pairs.append(pair)
                cold_graph = statistics.median(pair["graph"] for pair in cold_pairs)
            result = {
                "stage": stage, "fixture": self.args.fixture, "tokens": noise.feats.size(0),
                "ratio": ratio, "times_s": timings,
                "median_s": {mode: statistics.median(values) for mode, values in timings.items()},
                "against_current": difference(references[variant], references["current"]),
                "against_sdpa": {mode: difference(references[mode], references["sdpa"])
                                 for mode in ("current", variant)},
                "capture_seconds": graph.capture_seconds if graph else 0.0,
                "cold_graph_sampler_s": cold_graph,
                "cold_pairs_s": cold_pairs,
            }
            print("RESULT", json.dumps(result), flush=True)
            return baseline
        finally:
            hook.remove()
            attention.SparseMultiHeadAttention.forward = self.candidate_forward
            for module, options in zip(modules, saved):
                module.draft_attention2_options = options


def stage_input(model, stage, coords_dir, condition_dir):
    coords, _ = torch.load(coords_dir / f"shape_{stage}.pt", weights_only=True)
    gen = torch.Generator(device="cuda").manual_seed(42)
    noise = SparseTensor(coords=coords.cuda(),
                         feats=torch.randn((len(coords), model.in_channels),
                                           device="cuda", generator=gen))
    if condition_dir:
        condition = torch.load(condition_dir / f"conditions_{stage}.pt", weights_only=True)
        if not torch.equal(condition["coords"], coords):
            raise ValueError(f"{stage} coordinate order differs from the image conditioning capture")
        proj, global_features = condition["proj"].cuda(), condition["global"].cuda()
    else:
        proj = torch.randn((len(coords), model.proj_in_channels), device="cuda", generator=gen)
        global_features = torch.randn((1, 5, model.cond_channels), device="cuda", generator=gen)
    cond = {"global": global_features, "proj": noise.replace(proj)}
    neg = {"global": torch.zeros_like(global_features), "proj": noise.replace(torch.zeros_like(proj))}
    return noise, cond, neg


def run_fixture(args, bench):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    for stage, resolution in (("lr", 512), ("hr", 1024)):
        if args.stage is not None and args.stage != stage:
            continue
        model = models.from_pretrained(str(args.model / cfg["models"][f"shape_slat_flow_model_{resolution}"]))
        model = model.eval().cuda()
        noise, cond, neg = stage_input(model, stage, args.coords, args.condition_dir)
        bench.compare(stage, sampler.sample, model, noise, cond=cond, neg_cond=neg, **sampler_cfg["params"])
        del model, noise, cond, neg
        torch.cuda.empty_cache()


def run_real_image(args, bench):
    import inference

    class Done(Exception):
        pass

    init = inference.init_pipeline

    def attach(*positional, **keywords):
        pipeline = init(*positional, **keywords)
        sample = pipeline.shape_slat_sampler.sample
        names = {id(pipeline.models[f"shape_slat_flow_model_{res}"]): stage
                 for stage, res in (("lr", 512), ("hr", 1024))}

        @functools.wraps(sample)
        def paired(model, noise, *inputs, **kwargs):
            stage = names[id(model)]
            result = bench.compare(stage, sample, model, noise, *inputs, **kwargs)
            if stage == "hr":
                raise Done
            return result

        pipeline.shape_slat_sampler.sample = paired
        return pipeline

    inference.init_pipeline = attach
    try:
        inference.run_inference(image_path=str(args.image), output_path="/dev/null", seed=42,
                                model_path=str(args.model), resolution=1024, low_vram=False)
    except Done:
        return
    raise RuntimeError("Did not intercept both stage samplers")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--coords", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--condition-dir", type=Path)
    parser.add_argument("--stage", choices=("lr", "hr"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--lr-ratio", type=float, choices=(.5, .8), default=.8)
    parser.add_argument("--hr-ratio", type=float, choices=(.5, .8), default=.5)
    args = parser.parse_args()
    if bool(args.image) == bool(args.coords):
        parser.error("Choose --image or --coords")
    if args.image and (args.condition_dir or args.stage):
        parser.error("--condition-dir and --stage are for isolated stages")
    args.fixture = "real_image" if args.image else (
        "real_image_condition_fixed_coords" if args.condition_dir else "real_coords_synthetic_condition"
    )
    assert torch.cuda.get_device_capability() == (8, 9)
    torch.manual_seed(42)
    bench = StageBenchmark(args)
    (run_real_image if args.image else run_fixture)(args, bench)
    print("STAGE_BENCH_DONE", flush=True)


if __name__ == "__main__":
    main()
