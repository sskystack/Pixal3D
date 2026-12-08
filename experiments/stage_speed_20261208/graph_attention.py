"""Experimental CUDA Graph for the prefix-free SM89 Anemoi attention call."""
import inspect
import time

import torch
from anemoi.layers.attention import anemoi_attention
from anemoi.layers.attention.mpa import executor


class GraphAttention:
    def __init__(self):
        original = executor.sm89_ragged_h3_attention
        source = inspect.getsource(original)
        wait = "    current_stream.wait_stream(prefix_stream)\n    prefix_output.record_stream(current_stream)"
        if source.count(wait) != 1:
            raise RuntimeError("Unexpected Anemoi SM89 executor version")
        # Prefix-free calls have no work on the auxiliary prefix stream.
        namespace = dict(vars(executor))
        guarded_wait = "    if prefix_tokens:\n" + "\n".join("    " + line for line in wait.splitlines())
        exec(source.replace(wait, guarded_wait), namespace)
        self.capture_function = namespace[original.__name__]
        self.original = original
        self.signature = None
        self.capture_seconds = 0.0
        self.calls = 0

    def __call__(self, q, k, v, *, layout, layer, sparse_config, quant_config):
        if layout.prefix_tokens or sparse_config.layer_sparsity_bands:
            raise ValueError("Graph benchmark needs prefix-free, layer-independent sparsity")
        signature = (q.device, q.shape, q.dtype, layout, sparse_config, quant_config,
                     torch.cuda.current_stream(q.device).cuda_stream)
        if self.signature is None:
            self.capture((q, k, v), signature, layout, layer, sparse_config, quant_config)
        elif self.signature != signature:
            raise RuntimeError("Graph benchmark received a different shape, stream, or configuration")
        for target, source in zip(self.inputs, (q, k, v)):
            target.copy_(source)
        self.graph.replay()
        self.calls += 1
        # A graph owns a persistent output buffer; callers receive independent storage.
        return self.output.clone()

    def capture(self, inputs, signature, layout, layer, sparse_config, quant_config):
        start = time.perf_counter()
        self.inputs = tuple(torch.empty_like(tensor, memory_format=torch.contiguous_format) for tensor in inputs)
        current = torch.cuda.current_stream(inputs[0].device)
        warm = torch.cuda.Stream(device=inputs[0].device)
        warm.wait_stream(current)

        def run_attention():
            return anemoi_attention(*self.inputs, layout=layout, layer=layer,
                                   sparse_config=sparse_config, quant_config=quant_config)

        executor.sm89_ragged_h3_attention = self.capture_function
        try:
            with torch.cuda.stream(warm):
                for target, source in zip(self.inputs, inputs):
                    target.copy_(source)
                for _ in range(3):
                    run_attention()
            current.wait_stream(warm)
            warm.synchronize()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = run_attention()
        finally:
            executor.sm89_ragged_h3_attention = self.original
        self.signature = signature
        self.capture_seconds = time.perf_counter() - start
