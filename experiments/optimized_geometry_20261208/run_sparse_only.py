"""Keep DraftAttention2's selected tiles and run all retained tiles in FP16."""
import argparse
from contextlib import contextmanager
from functools import wraps
import json
from pathlib import Path

import torch
from anemoi.layers.attention.mpa import executor

import inference
from run_neighbor import build_layout
import run as geometry


@contextmanager
def full_precision_tiles(layout=None):
    operation = executor.native_k64_mixed_attention
    layout_fn = executor.materialize_ragged_2d_layout
    calls = [0, 0]

    def fp16_only(q, k, v, ids_8, counts_8, ids_16, counts_16, valid_k, **kwargs):
        assert ids_8.data_ptr() == ids_16.data_ptr() and kwargs["fp16_prefix_blocks"] == 0
        assert kwargs["query_block"] == 64
        calls[0] += 1
        # The first counts_8 + counts_16 entries are exactly the original kept set.
        return operation(q, k, v, ids_8, torch.zeros_like(counts_8), ids_16,
                         (counts_8 + counts_16).contiguous(), valid_k,
                         active_int8=False, active_fp16=True, query_block=64)

    def cached(device, *, frames, height, width, logical_block, enable_anchors):
        assert (frames, height, width, logical_block, enable_anchors) == (
            1, 1, len(layout.inverse), 64, False)
        calls[1] += 1
        return layout

    executor.native_k64_mixed_attention = fp16_only
    if layout is not None:
        executor.materialize_ragged_2d_layout = cached
    try:
        yield calls
    finally:
        executor.native_k64_mixed_attention = operation
        executor.materialize_ragged_2d_layout = layout_fn


class Experiment(geometry.Experiment):
    def previous_outputs(self):
        saved = self.args.reference / self.image / self.mode
        coords, feats = torch.load(saved / "shape_hr.pt", map_location="cpu", weights_only=True)
        return coords, feats, saved / "mesh.glb"

    def instrument(self, pipeline):
        super().instrument(pipeline)
        sample = pipeline.shape_slat_sampler.sample
        hr_model = pipeline.models["shape_slat_flow_model_1024"]

        @wraps(sample)
        def ablate(model, noise, *args, **kwargs):
            if model is not hr_model or not self.mode.endswith("_fp16"):
                return sample(model, noise, *args, **kwargs)
            layout = None
            if self.mode == "neighbor_fp16":
                native = executor.materialize_ragged_2d_layout(
                    noise.coords.device, frames=1, height=1, width=len(noise.coords),
                    logical_block=64, enable_anchors=False,
                )
                layout, _ = build_layout(noise.coords, native)
            with full_precision_tiles(layout) as calls:
                result = sample(model, noise, *args, **kwargs)
            assert calls == [630, 630 if layout is not None else 0]
            assert torch.isfinite(result.samples.feats).all()
            (self.folder / "sparse_only.json").write_text(json.dumps({
                "input_dtype": str(noise.feats.dtype), "attention_compute": "FP16",
                "fp16_only_calls": calls[0], "custom_layout_calls": calls[1],
            }) + "\n")
            print("SPARSE_ONLY", self.image, self.mode, calls, flush=True)
            return result

        pipeline.shape_slat_sampler.sample = ablate


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "images", "output", "reference"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    geometry.OPTIONS = (
        ("sdpa", .5, False, False), ("native_fp16", .5, False, True), ("neighbor_fp16", .5, False, True),
    )
    job = Experiment(args)
    inference.init_pipeline = job.init
    inference.configure_draft_attention2 = job.configure
    for image in args.samples:
        job.run(image)
    print("SPARSE_ONLY_DONE", flush=True)
