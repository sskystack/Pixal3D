"""Measure the warmed self-attention backends in the real LR → HR cascade."""
import argparse
from functools import wraps
import json
from pathlib import Path

import torch

import inference
from profile_regions import Regions, attention
from run import Experiment, OPTIONS


class ShapeProfileComplete(Exception):
    pass


class Profile(Experiment):
    def instrument(self, pipeline):
        sampler = pipeline.shape_slat_sampler
        sample = sampler.sample
        stages = {id(pipeline.models[f"shape_slat_flow_model_{res}"]): stage
                  for stage, res in (("lr", 512), ("hr", 1024))}

        @wraps(sample)
        def measure(model, noise, *args, **kwargs):
            stage = stages[id(model)]
            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            warm = sample(model, noise, *args, **kwargs).samples
            expected = warm.feats.cpu()
            del warm
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            count_before = self.graph.calls if self.graph is not None else 0

            regions = Regions()
            regions.install(attention, "draft_attention2", "self_backend")
            regions.install(attention, "sparse_scaled_dot_product_attention",
                            lambda *args: "self_backend" if len(args) == 1 else "cross_backend")
            try:
                result = sample(model, noise, *args, **kwargs)
                totals = regions.totals()
            finally:
                regions.restore()

            output = result.samples
            coords = output.coords.cpu()
            features = output.feats.cpu()
            assert len(result.pred_x_t) == 12
            assert len(regions.events["self_backend"]) == 630
            assert torch.equal(output.coords, noise.coords) and torch.equal(features, expected)
            if stage == "lr" and self.graph is not None:
                assert self.graph.calls - count_before == 630
            reference = self.args.reference / self.image / self.mode / f"shape_{stage}.pt"
            ref_coords, ref_features = torch.load(reference, map_location="cpu", weights_only=True)
            assert torch.equal(ref_coords, coords) and torch.equal(ref_features, features.float()), (self.mode, stage)
            self.measurements[stage] = {
                "tokens": len(coords), "calls": 630, "self_backend_s": totals["self_backend"] / 1000,
            }
            print("BACKEND", self.mode, stage, json.dumps(self.measurements[stage]), flush=True)
            return result

        sampler.sample = measure

        def finish(*args, **kwargs):
            raise ShapeProfileComplete

        pipeline.sample_tex_slat = finish

    def run(self, filename):
        self.image = Path(filename).stem
        records = {}
        for self.mode, ratio, lr, hr in OPTIONS:
            self.measurements = {}
            print("PROFILE_RUN", self.image, self.mode, flush=True)
            try:
                inference.run_inference(
                    image_path=str(self.args.images / filename), output_path=str(self.args.output / "unused.glb"),
                    model_path=str(self.args.model), seed=42, resolution=1024, low_vram=False,
                    draftattention2_lr=lr, draftattention2_hr=hr,
                    draftattention2_sparsity=ratio, draftattention2_fp16_ratio=.25 if ratio == .5 else 0.,
                )
            except ShapeProfileComplete:
                assert set(self.measurements) == {"lr", "hr"}
                records[self.mode] = self.measurements
            else:
                raise RuntimeError(f"Missing shape profile for {self.mode}")
        result = {"image": self.image, "seed": 42, "steps": 12, "modes": records}
        path = self.args.output / "profile.json"
        temporary = path.with_suffix(".json.partial")
        temporary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        temporary.replace(path)
        print("CASCADE_PROFILE_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "images", "reference", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("image")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    job = Profile(args)
    inference.init_pipeline = job.init
    inference.configure_draft_attention2 = job.configure
    job.run(args.image)
