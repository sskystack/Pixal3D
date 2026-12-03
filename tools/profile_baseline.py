"""Profile one Pixal3D CLI inference using the selected attention backend."""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from functools import wraps
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")

import inference
import torch
from pixal3d.modules.attention import modules as dense_attention
from pixal3d.modules.sparse.attention import modules as sparse_attention


STAGES = {
    "sparse_structure_flow_model": "structure",
    "shape_slat_flow_model_512": "shape_lr",
    "shape_slat_flow_model_1024": "shape_hr",
    "tex_slat_flow_model_1024": "texture",
}


class Baseline:
    def __init__(self):
        self.stages = {}
        self.events = defaultdict(list)
        self.phase_peaks = []
        self.self_attention_depth = 0
        self.peak_allocated = 0
        self.peak_reserved = 0

    @staticmethod
    def emit(record):
        print("PIXPROFILE " + json.dumps(record), flush=True)

    def measure(self, name, function, *args, **kwargs):
        torch.cuda.synchronize()
        self.record_peak()
        self.phase_peaks.append([0, 0])
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        try:
            result = function(*args, **kwargs)
            torch.cuda.synchronize()
            self.record_peak()
            allocated, reserved = self.phase_peaks[-1]
            self.emit({"kind": "phase", "name": name, "wall_s": time.perf_counter() - start,
                       "allocated_peak_bytes": allocated, "reserved_peak_bytes": reserved})
            return result
        finally:
            self.phase_peaks.pop()
            torch.cuda.reset_peak_memory_stats()

    def record_peak(self):
        allocated = torch.cuda.max_memory_allocated()
        reserved = torch.cuda.max_memory_reserved()
        self.peak_allocated = max(self.peak_allocated, allocated)
        self.peak_reserved = max(self.peak_reserved, reserved)
        for peak in self.phase_peaks:
            peak[0] = max(peak[0], allocated)
            peak[1] = max(peak[1], reserved)

    def wrap(self, owner, attribute, name):
        original = getattr(owner, attribute)

        @wraps(original)
        def wrapped(*args, **kwargs):
            return self.measure(name, original, *args, **kwargs)

        setattr(owner, attribute, wrapped)

    def event_range(self, owner, attribute, name, self_attention=False):
        original = getattr(owner, attribute)

        @wraps(original)
        def wrapped(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            self.self_attention_depth += self_attention
            try:
                return original(*args, **kwargs)
            finally:
                self.self_attention_depth -= self_attention
                end.record()
                self.events[name].append((start, end))

        setattr(owner, attribute, wrapped)

    def instrument_attention(self, owner, attribute):
        original = getattr(owner, attribute)

        @wraps(original)
        def wrapped(*args, **kwargs):
            if not self.self_attention_depth:
                return original(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = original(*args, **kwargs)
            end.record()
            self.events["self_attention_backend"].append((start, end))
            return result

        setattr(owner, attribute, wrapped)

    def instrument_sampler(self, sampler):
        original = sampler.sample

        @wraps(original)
        def sample(model, noise, *args, **kwargs):
            stage = self.stages[id(model)]
            tokens = noise.feats.shape[0] if hasattr(noise, "feats") else noise[0, 0].numel()
            self.events.clear()
            result = self.measure(stage + "_sampler", original, model, noise, *args, **kwargs)
            timings = {
                name: {"calls": len(events), "stream_ms": sum(a.elapsed_time(b) for a, b in events)}
                for name, events in self.events.items()
            }
            self.events.clear()
            self.emit({"kind": "flow", "stage": stage, "tokens": tokens,
                       "steps": kwargs["steps"], "timings": timings})
            return result

        sampler.sample = sample

    def attach(self, pipeline):
        for key, stage in STAGES.items():
            model = pipeline.models[key]
            self.stages[id(model)] = stage
            self.event_range(model, "forward", "dit")
            for block in model.blocks:
                self.event_range(block.self_attn, "forward", "self_attention_module",
                                 self_attention=True)
                for module in block.modules():
                    if isinstance(module, torch.nn.Linear):
                        self.event_range(module, "forward", "block_linear")

        for name in ("sparse_structure_sampler", "shape_slat_sampler", "tex_slat_sampler"):
            self.instrument_sampler(getattr(pipeline, name))
        for name in ("preprocess_image", "get_proj_cond_ss", "decode_latent",
                     "decode_shape_slat", "decode_tex_slat", "run"):
            self.wrap(pipeline, name, name)
        original_projection = pipeline.get_proj_cond_shape
        conditions = {
            id(pipeline.image_cond_model_shape_512): "shape_lr",
            id(pipeline.image_cond_model_shape_1024): "shape_hr",
            id(pipeline.image_cond_model_tex_1024): "texture",
        }

        @wraps(original_projection)
        def project(model, *args, **kwargs):
            return self.measure(conditions[id(model)] + "_image_condition",
                                original_projection, model, *args, **kwargs)

        pipeline.get_proj_cond_shape = project
        self.wrap(pipeline.models["sparse_structure_decoder"], "forward", "structure_decoder")
        self.wrap(pipeline.models["shape_slat_decoder"], "upsample", "shape_upsample")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=int, choices=(1024, 1536), default=1024)
    parser.add_argument("--low_vram", action="store_true")
    inference.add_draft_attention2_arguments(parser)
    args = parser.parse_args()
    baseline = Baseline()
    original_init = inference.init_pipeline

    @wraps(original_init)
    def init(*args, **kwargs):
        pipeline = baseline.measure("init_pipeline", original_init, *args, **kwargs)
        baseline.attach(pipeline)
        return pipeline

    inference.init_pipeline = init
    for name in ("load_moge_model", "get_camera_params_wild_moge"):
        baseline.wrap(inference, name, name)
    baseline.wrap(inference.o_voxel.postprocess, "to_glb", "mesh_to_glb")
    baseline.instrument_attention(dense_attention, "scaled_dot_product_attention")
    baseline.instrument_attention(sparse_attention, "sparse_scaled_dot_product_attention")
    baseline.instrument_attention(sparse_attention, "draft_attention2")

    start = time.perf_counter()
    baseline.emit({"kind": "config", "args": sys.argv[1:], "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(), "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
                   "attention": os.environ["ATTN_BACKEND"],
                   "sparse_attention": os.environ["SPARSE_ATTN_BACKEND"]})
    inference.run_inference(image_path=args.image, output_path=args.output,
                            seed=args.seed, model_path=args.model_path,
                            resolution=args.resolution, low_vram=args.low_vram,
                            draftattention2_lr=args.draftattention2_lr,
                            draftattention2_hr=args.draftattention2_hr,
                            draftattention2_sparsity=args.draftattention2_sparsity,
                            draftattention2_fp16_ratio=args.draftattention2_fp16_ratio,
                            draftattention2_backend=args.draftattention2_backend)
    torch.cuda.synchronize()
    baseline.record_peak()
    baseline.emit({"kind": "complete", "wall_s": time.perf_counter() - start,
                   "allocated_peak_bytes": baseline.peak_allocated,
                   "reserved_peak_bytes": baseline.peak_reserved})


if __name__ == "__main__":
    main()
