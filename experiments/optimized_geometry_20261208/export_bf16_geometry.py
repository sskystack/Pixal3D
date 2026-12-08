"""Generate the textured 0_img asset with BF16 draft scoring and neighbor blocks."""
import argparse
from functools import wraps
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention.mpa import executor

from bench_fp32_draftmap import ScoreOverride
import inference
import run as geometry
from run_neighbor import build_layout


class Export(geometry.Experiment):
    def previous_outputs(self):
        raise FileNotFoundError

    def instrument(self, pipeline):
        super().instrument(pipeline)
        sampler = pipeline.shape_slat_sampler
        base_sample = sampler.sample
        hr_model = pipeline.models["shape_slat_flow_model_1024"]

        @wraps(base_sample)
        def sample(model, noise, *args, **kwargs):
            if model is not hr_model:
                return base_sample(model, noise, *args, **kwargs)
            _, old_lr = torch.load(self.args.reference / "sdpa/shape_lr.pt",
                                   map_location="cpu", weights_only=True)
            _, lr = torch.load(self.folder / "shape_lr.pt", map_location="cpu", weights_only=True)
            hr_coords, old_hr = torch.load(self.args.reference / "sdpa/shape_hr.pt",
                                           map_location="cpu", weights_only=True)
            assert torch.equal(lr, old_lr) and torch.equal(noise.coords.cpu(), hr_coords), "Cascade inputs changed"
            native = executor.materialize_ragged_2d_layout(
                noise.coords.device, frames=1, height=1, width=len(noise.coords),
                logical_block=64, enable_anchors=False)
            neighbor, _ = build_layout(noise.coords, native)
            runner = ScoreOverride("bf16")
            with (patch.object(executor, "materialize_ragged_2d_layout", return_value=neighbor),
                  patch.object(executor, "sm89_h3_draft_probability", runner.score),
                  patch.object(executor, "_route_sm89_probability", runner.route)):
                result = base_sample(model, noise, *args, **kwargs)
            assert runner.calls == 630
            new_hr = result.samples.feats.float().cpu()
            mse = (new_hr - old_hr).square().mean().item()
            row = {"mse": mse, "rmse": mse**.5, "relative_rmse": mse**.5 / old_hr.square().mean().sqrt().item()}
            (self.folder / "latent_metrics.json").write_text(json.dumps(row, indent=2) + "\n")
            print("BF16_GEOMETRY_LATENT", json.dumps(row), flush=True)
            return result

        sampler.sample = sample


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "images", "output", "reference"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    args.fresh = True
    target = args.output / "0_img/sdpa"
    target.mkdir(parents=True, exist_ok=True)
    link = target / "mesh.glb"
    if not link.exists():
        link.symlink_to(args.reference / "sdpa/mesh.glb")
    torch.set_float32_matmul_precision("highest")
    geometry.OPTIONS = (("neighbor_bf16", .5, False, True),)
    job = Export(args)
    inference.init_pipeline = job.init
    inference.configure_draft_attention2 = job.configure
    job.run("0_img.png")
    print("BF16_GEOMETRY_DONE", flush=True)
