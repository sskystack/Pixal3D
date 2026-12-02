"""Profile individual Pixal3D DiT and Shape upsampling calls."""

import gzip
import json
import time
from functools import wraps
from pathlib import Path

from profile_baseline import Baseline, main, torch


class DetailedBaseline(Baseline):
    def __init__(self, output):
        super().__init__()
        self.output = output
        self.region = None
        self.step = 0
        self.forward_in_step = 0
        self.attention = None
        self.detail = []

    def write_region(self, stage):
        with gzip.open(self.output, "at", encoding="utf-8") as stream:
            for label, layer, step, forward, host_ms, start, end in self.detail:
                record = {
                    "stage": stage, "step": step, "forward_in_step": forward,
                    "layer": layer, "region": label,
                    "stream_ms": start.elapsed_time(end), "host_ms": host_ms,
                }
                stream.write(json.dumps(record, separators=(",", ":")) + "\n")
        self.detail.clear()

    def record(self, function, args, kwargs, label, layer, group):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        step, forward = self.step or None, self.forward_in_step or None
        start.record()
        host_start = time.perf_counter()
        result = function(*args, **kwargs)
        host_ms = (time.perf_counter() - host_start) * 1000
        end.record()
        self.detail.append((label, layer, step, forward, host_ms, start, end))
        if group:
            self.events[group].append((start, end))
        return result

    def track(self, owner, attribute, label, *, layer=None, group=None, phase="dit",
              attention=None):
        original = getattr(owner, attribute)

        @wraps(original)
        def tracked(*args, **kwargs):
            if self.region != phase:
                return original(*args, **kwargs)
            previous_attention = self.attention
            if attention:
                self.attention = (attention, layer)
            try:
                return self.record(original, args, kwargs, label, layer, group)
            finally:
                self.attention = previous_attention

        setattr(owner, attribute, tracked)

    def instrument_attention(self, owner, attribute):
        original = getattr(owner, attribute)

        @wraps(original)
        def tracked(*args, **kwargs):
            if self.attention is None:
                return original(*args, **kwargs)
            kind, layer = self.attention
            label = kind + "_attention_backend"
            return self.record(original, args, kwargs, label, layer, label)

        setattr(owner, attribute, tracked)

    def instrument_flow_model(self, model):
        self.track(model, "forward", "dit", group="dit")
        original = model.forward

        @wraps(original)
        def forward(*args, **kwargs):
            self.forward_in_step += 1
            return original(*args, **kwargs)

        model.forward = forward
        for layer, block in enumerate(model.blocks):
            self.track(block, "forward", "block", layer=layer)
            self.track(block.self_attn, "forward", "self_attention_module", layer=layer,
                       group="self_attention_module", attention="self")
            self.track(block.cross_attn, "forward", "cross_attention_module", layer=layer,
                       group="cross_attention_module", attention="cross")
            self.track(block.mlp, "forward", "mlp_module", layer=layer)
            for name, module in block.named_modules():
                if isinstance(module, torch.nn.Linear):
                    self.track(module, "forward", name, layer=layer, group="block_linear")

    def instrument_sampler(self, sampler):
        super().instrument_sampler(sampler)
        sample = sampler.sample
        sample_once = sampler.sample_once

        @wraps(sample)
        def timed_sample(model, *args, **kwargs):
            self.region = "dit"
            try:
                result = sample(model, *args, **kwargs)
                self.write_region(self.stages[id(model)])
                return result
            finally:
                self.region = None
                self.step = self.forward_in_step = 0

        @wraps(sample_once)
        def timed_step(*args, **kwargs):
            self.step += 1
            self.forward_in_step = 0
            return self.record(sample_once, args, kwargs, "sampler_step", None, None)

        sampler.sample = timed_sample
        sampler.sample_once = timed_step

    def attach(self, pipeline):
        super().attach(pipeline)
        decoder = pipeline.models["shape_slat_decoder"]
        self.track(decoder.from_latent, "forward", "from_latent", phase="shape_upsample")
        for stage, blocks in enumerate(decoder.blocks):
            for index, block in enumerate(blocks):
                name = f"blocks.{stage}.{index}.{type(block).__name__}"
                self.track(block, "forward", name, phase="shape_upsample")
        upsample = decoder.upsample

        @wraps(upsample)
        def profiled_upsample(*args, **kwargs):
            self.region = "shape_upsample"
            try:
                result = upsample(*args, **kwargs)
                self.write_region("shape_upsample")
                return result
            finally:
                self.region = None

        decoder.upsample = profiled_upsample


def create_profiler(args):
    destination = Path(args.output).with_suffix(".detail.jsonl.gz")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(destination, "xb"):
        pass
    return DetailedBaseline(destination)


if __name__ == "__main__":
    main(create_profiler)
