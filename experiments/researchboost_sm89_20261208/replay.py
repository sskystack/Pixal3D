"""Compare SM89 QKV preparation and CUDA graph replay without changing Anemoi."""
import argparse
import inspect
import itertools
import json
import statistics
import sys
from pathlib import Path

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from anemoi.layers.attention.mpa import executor


def trace_routes(run):
    routes = []
    kernel = executor.native_k64_mixed_attention

    def record(*args, **kwargs):
        context = sys._getframe(1).f_locals
        routes.append(tuple(context[key].clone() for key in ("ids", "fp8_counts", "fp16_counts")))
        return kernel(*args, **kwargs)

    executor.native_k64_mixed_attention = record
    try:
        output = run()
    finally:
        executor.native_k64_mixed_attention = kernel
    assert len(routes) == 1, len(routes)
    return output, routes[0]


def benchmark(functions):
    samples = {name: [] for name in functions}
    orders = list(itertools.permutations(functions))
    for index in range(36):
        for name in orders[index % len(orders)]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(12):
                functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / 12)
    return {name: {"median_ms": statistics.median(series),
                   "p10_ms": sorted(series)[3], "p90_ms": sorted(series)[32]}
            for name, series in samples.items()}


@torch.inference_mode()
def run(stage, ratio, source, trace_dir, graph_enabled):
    q, k, raw_v = (tensor.cuda().unsqueeze(0) for tensor in torch.load(source, weights_only=True))
    assert q.dtype == k.dtype == raw_v.dtype == torch.bfloat16
    # The projection leaves V as a strided QKV view. Q and K leave RoPE as independent tensors.
    v = torch.stack((q, k, raw_v), dim=2).unbind(2)[2]
    layout = VisualLayout(video_shape=(1, 1, q.shape[1]))
    options = dict(layout=layout, layer=0,
                   sparse_config=SparseConfig(sparsity_ratio=ratio),
                   quant_config=QuantConfig(int8_ratio=.75 if ratio == .5 else 1.,
                                            fp16_ratio=.25 if ratio == .5 else 0.))

    def attention(parts):
        return anemoi_attention(*(part.contiguous() for part in parts), **options)

    def baseline(parts):
        output = attention(torch.stack(parts, dim=2).unbind(2))
        return torch.cat((output.squeeze(0),), dim=0)

    def direct(parts):
        return attention(parts).squeeze(0)

    def dense():
        return torch.nn.functional.scaled_dot_product_attention(
            *(part.transpose(1, 2) for part in (q, k, v)))

    inputs = (q, k, v)
    alternate = (q.roll(1, dims=1), k.roll(1, dims=1), v.roll(1, dims=1))
    for parts in (inputs, alternate):
        expected, old_routes = trace_routes(lambda: baseline(parts))
        actual, new_routes = trace_routes(lambda: direct(parts))
        assert torch.equal(expected, actual), (stage, ratio, "output mismatch")
        assert all(torch.equal(old, new) for old, new in zip(old_routes, new_routes)), (stage, ratio, "route mismatch")

    for _ in range(12):
        baseline(inputs)
        direct(inputs)
        dense()
    torch.cuda.synchronize()
    functions = {"sdpa": dense, "current": lambda: baseline(inputs), "direct": lambda: direct(inputs)}
    if graph_enabled:
        original = executor.sm89_ragged_h3_attention
        source_code = inspect.getsource(original)
        old_wait = "    current_stream.wait_stream(prefix_stream)\n    prefix_output.record_stream(current_stream)"
        if source_code.count(old_wait) != 1:
            raise RuntimeError("Unexpected executor source")
        namespace = dict(vars(executor))
        exec(source_code.replace(old_wait, "    if prefix_tokens:\n    " + old_wait.replace("\n", "\n    ")), namespace)
        executor.sm89_ragged_h3_attention = namespace[original.__name__]
        for parts in (inputs, alternate):
            executor.sm89_ragged_h3_attention = original
            expected = baseline(parts)
            executor.sm89_ragged_h3_attention = namespace[original.__name__]
            actual = direct(parts)
            assert torch.equal(expected, actual)
        static = tuple(torch.empty_like(t.contiguous()) for t in inputs)
        warm_stream = torch.cuda.Stream()
        warm_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm_stream):
            for target, source in zip(static, inputs):
                target.copy_(source)
            for _ in range(4):
                direct(static)
        torch.cuda.current_stream().wait_stream(warm_stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = direct(static)

        def graph_run(parts):
            for target, source in zip(static, parts):
                target.copy_(source)
            graph.replay()
            return graph_output

        for parts in (inputs, alternate, inputs):
            assert torch.equal(direct(parts), graph_run(parts)), (stage, ratio, "graph mismatch")
        executor.sm89_ragged_h3_attention = original
        functions["graph_with_copies"] = lambda: graph_run(inputs)

    result = {"stage": stage, "ratio": ratio, "tokens": q.shape[1],
              "strides": [list(t.stride()) for t in inputs], "routes_and_outputs_exact": True,
              "timing": benchmark(functions)}
    print(json.dumps(result), flush=True)

    if trace_dir is not None:
        for name in ("current", "direct"):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                for _ in range(3):
                    functions[name]()
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(trace_dir / f"{stage}-{ratio}-{name}.json.gz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    for stage in ("lr", "hr"):
        for ratio in (.5, .8):
            run(stage, ratio, args.root / f"{stage}-replay-1204" / "qkv.pt",
                args.trace_dir if ratio == .5 else None, args.graph)
