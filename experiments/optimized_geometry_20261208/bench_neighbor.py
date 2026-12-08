"""Interleave the three HR benchmark arms on identical real conditioning inputs."""
import argparse
import json
from pathlib import Path
from statistics import median
import time

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from bench import models, samplers, stage_input
from run_neighbor import build_layout


MODES = ("sdpa", "hr50", "neighbor50")


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    stem = args.model / cfg["models"]["shape_slat_flow_model_1024"]
    model = models.from_pretrained(str(stem)).eval().cuda()
    original_layout = executor.materialize_ragged_2d_layout
    rows = {}
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        torch.cuda.synchronize()
        start = time.perf_counter()
        native = original_layout(noise.coords.device, frames=1, height=1, width=len(noise.coords),
                                 logical_block=64, enable_anchors=False)
        candidate, stats = build_layout(noise.coords, native)
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        latents = {}
        timings = {mode: [] for mode in MODES}
        for rotation in range(4):
            sequence = MODES if rotation == 0 else MODES[rotation-1:] + MODES[:rotation-1]
            for mode in sequence:
                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng)
                for layer, block in enumerate(model.blocks):
                    block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                        "backend": "anemoi", "layer": layer,
                        "sparse_config": SparseConfig(sparsity_ratio=.5),
                        "quant_config": QuantConfig(int8_ratio=.75, fp16_ratio=.25),
                    }
                layout_calls = 0

                def cached(device, *, frames, height, width, logical_block, enable_anchors):
                    nonlocal layout_calls
                    assert (frames, height, width, logical_block, enable_anchors) == (
                        1, 1, len(noise.coords), 64, False)
                    layout_calls += 1
                    return candidate

                if mode == "neighbor50":
                    executor.materialize_ragged_2d_layout = cached
                try:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    result = sampler.sample(model, noise, cond=cond, neg_cond=neg,
                                            verbose=False, **sampler_cfg["params"])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                finally:
                    executor.materialize_ragged_2d_layout = original_layout
                assert len(result.pred_x_t) == 12 and torch.equal(result.samples.coords, noise.coords)
                assert layout_calls == (630 if mode == "neighbor50" else 0)
                output = result.samples.feats.cpu()
                if rotation == 0:
                    latents[mode] = output
                else:
                    assert torch.equal(latents[mode], output)
                    timings[mode].append(elapsed)
                print("PAIRED_TIME", name, rotation, mode, elapsed, flush=True)
        rows[name] = {"tokens": len(noise.coords), "setup_s": setup,
                      "paired_s": timings, "median_s": {k: median(v) for k, v in timings.items()}, **stats}
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("NEIGHBOR_PAIRED_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
