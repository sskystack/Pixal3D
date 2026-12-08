"""Capture GPU kernels of the optimized paths on saved real Q/K/V."""
import argparse
from pathlib import Path

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from graph_attention import GraphAttention


@torch.inference_mode()
def trace(args):
    for stage, ratios in (("lr", (.5, .8)), ("hr", (.5,))):
        saved = torch.load(args.root / f"{stage}-replay-1204" / "qkv.pt", weights_only=True)
        q, k, raw_v = [tensor.cuda().unsqueeze(0) for tensor in saved]
        v = torch.stack((q, k, raw_v), dim=2).unbind(2)[2]
        for ratio in ratios:
            rescue = .25 if ratio == .5 else 0.
            options = dict(layout=VisualLayout(video_shape=(1, 1, q.size(1))), layer=0,
                           sparse_config=SparseConfig(sparsity_ratio=ratio),
                           quant_config=QuantConfig(int8_ratio=1-rescue, fp16_ratio=rescue))
            graph = GraphAttention() if stage == "lr" else None

            def direct():
                return anemoi_attention(q.contiguous(), k.contiguous(), v.contiguous(), **options)

            def call():
                return graph(q, k, v, **options) if graph else direct()

            expected = direct()
            for _ in range(15):
                assert torch.equal(call(), expected)
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                for _ in range(5):
                    call()
                torch.cuda.synchronize()
            path = args.output / f"{stage}-{ratio:.1f}.json.gz"
            profiler.export_chrome_trace(str(path))
            print("TRACE_DONE", stage, ratio, q.size(1), str(path), flush=True)
    print("ATTENTION_PROFILE_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    trace(parser.parse_args())
