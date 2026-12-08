"""Compare the native and neighbor-based HR-only DraftAttention2 in Pixal3D."""
import argparse
from dataclasses import replace
from functools import wraps
import json
from pathlib import Path
from statistics import median
import time

import torch
from anemoi.layers.attention.mpa import executor

import inference
from neighbor_layout import neighbor_order
from profile_regions import Regions, attention
import run as geometry


def build_layout(coords, native):
    if not (coords[:, 0] == 0).all():
        raise ValueError("The experiment expects one sample per forward")
    order, stats = neighbor_order(coords[:, 1:].cpu().numpy(), native.counts.tolist())
    permutation = torch.from_numpy(order).to(coords.device)
    indices = permutation[native.indices].masked_fill(~native.slot_valid, 0)
    inverse = torch.empty_like(native.inverse)
    slots = torch.arange(len(indices), device=coords.device)
    inverse[indices[native.slot_valid]] = slots[native.slot_valid]
    assert torch.equal(indices[inverse], torch.arange(len(coords), device=coords.device))
    return replace(native, indices=indices, inverse=inverse), stats


class Experiment(geometry.Experiment):
    def previous_outputs(self):
        saved = self.args.reference / self.image / self.mode
        coords, feats = torch.load(saved / "shape_hr.pt", map_location="cpu", weights_only=True)
        return coords, feats, saved / "mesh.glb"

    def instrument(self, pipeline):
        sample = pipeline.shape_slat_sampler.sample
        super().instrument(pipeline)
        instrumented = pipeline.shape_slat_sampler.sample
        hr_model = pipeline.models["shape_slat_flow_model_1024"]

        @wraps(sample)
        def benchmark(model, noise, *args, **kwargs):
            if model is not hr_model:
                return instrumented(model, noise, *args, **kwargs)

            layout_fn = executor.materialize_ragged_2d_layout
            setup_s, stats = 0.0, {}
            layout_calls = 0
            use_neighbors = self.mode == "neighbor50"
            if use_neighbors:
                torch.cuda.synchronize()
                started = time.perf_counter()
                native = layout_fn(
                    noise.coords.device, frames=1, height=1, width=len(noise.coords),
                    logical_block=64, enable_anchors=False,
                )
                cached, stats = build_layout(noise.coords, native)
                torch.cuda.synchronize()
                setup_s = time.perf_counter() - started

                def candidate(device, *, frames, height, width, logical_block, enable_anchors):
                    nonlocal layout_calls
                    assert (frames, height, width, logical_block, enable_anchors) == (
                        1, 1, len(noise.coords), 64, False)
                    layout_calls += 1
                    return cached

                executor.materialize_ragged_2d_layout = candidate

            cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
            kwargs["verbose"] = False
            timings = []
            try:
                for attempt in range(3):
                    torch.set_rng_state(cpu_rng)
                    torch.cuda.set_rng_state(gpu_rng)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    output = sample(model, noise, *args, **kwargs)
                    torch.cuda.synchronize()
                    timings.append(time.perf_counter() - started)
                    assert len(output.pred_x_t) == 12 and torch.equal(output.samples.coords, noise.coords)
                    feats = output.samples.feats.float().cpu()
                    if attempt == 0:
                        expected = feats
                    else:
                        assert torch.equal(expected, feats), (self.image, self.mode, attempt)
                    del output

                torch.set_rng_state(cpu_rng)
                torch.cuda.set_rng_state(gpu_rng)
                regions = Regions()
                regions.install(attention, "draft_attention2", "self_backend")
                regions.install(attention, "sparse_scaled_dot_product_attention",
                                lambda *a: "self_backend" if len(a) == 1 else "cross_backend")
                try:
                    output = sample(model, noise, *args, **kwargs)
                    backend_s = regions.totals()["self_backend"] / 1000
                finally:
                    regions.restore()
                assert len(regions.events["self_backend"]) == 630
                assert len(output.pred_x_t) == 12 and torch.equal(output.samples.coords, noise.coords)
                assert torch.equal(expected, output.samples.feats.float().cpu())
                assert layout_calls == (4 * 630 if use_neighbors else 0)
                torch.save((noise.coords.cpu(), expected), self.folder / "shape_hr.pt")
                record = {
                    "tokens": len(noise.coords), "setup_s": setup_s, "first_s": timings[0],
                    "warm_s": timings[1:], "median_warm_s": median(timings[1:]),
                    "self_backend_s": backend_s, "self_backend_calls": 630, **stats,
                }
                (self.folder / "stage.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                print("NEIGHBOR_STAGE", self.image, self.mode, json.dumps(record), flush=True)
                return output
            finally:
                executor.materialize_ragged_2d_layout = layout_fn

        pipeline.shape_slat_sampler.sample = benchmark


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "images", "output", "reference"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    geometry.OPTIONS = (
        ("sdpa", .5, False, False), ("hr50", .5, False, True), ("neighbor50", .5, False, True),
    )
    job = Experiment(args)
    inference.init_pipeline = job.init
    inference.configure_draft_attention2 = job.configure
    for image in args.samples:
        job.run(image)
    print("NEIGHBOR_EXPERIMENT_DONE", flush=True)
