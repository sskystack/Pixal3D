"""Repeat the full paired sampler benchmark across official Pixal3D images."""
import argparse
import json
from pathlib import Path

import torch

from bench import StageBenchmark, models, samplers, stage_input


def run(args):
    assert torch.cuda.get_device_capability() == (8, 9)
    torch.manual_seed(42)
    args.fixture = "real_image_condition_fixed_coords"
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    bench = StageBenchmark(args)
    for stage, resolution, ratios in (("lr", 512, (.5, .8)), ("hr", 1024, (.5,))):
        if args.stage and args.stage != stage:
            continue
        stem = args.model / cfg["models"][f"shape_slat_flow_model_{resolution}"]
        model = models.from_pretrained(str(stem)).eval().cuda()
        for name in args.samples:
            args.condition_dir = args.conditions / name
            noise, cond, neg = stage_input(model, stage, args.coords / name / "sdpa", args.condition_dir)
            for ratio in ratios:
                if stage == "lr":
                    args.lr_ratio = ratio
                else:
                    args.hr_ratio = ratio
                print("CASE", name, stage, ratio, flush=True)
                bench.compare(stage, sampler.sample, model, noise, cond=cond, neg_cond=neg,
                              **sampler_cfg["params"])
            del noise, cond, neg
        del model
        torch.cuda.empty_cache()
    print("CROSS_SAMPLE_BENCH_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("repo", "model", "coords", "conditions"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--stage", choices=("lr", "hr"))
    parser.add_argument("--cold-repeats", type=int, default=1)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
