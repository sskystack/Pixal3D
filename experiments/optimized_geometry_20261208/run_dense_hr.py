"""Use exact dense attention mass to rank K tiles throughout the complete HR sampler."""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import time

import torch
import triton
import triton.language as tl
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from bench import models, samplers, stage_input
from compare_dense_routing import tile_scores


BLOCK = 64
MODES = ("sdpa", "draftmap", "dense")


@triton.jit
def _mass_kernel(Q, K, LSE, Valid, Mass, Tiles: tl.constexpr, D: tl.constexpr,
                 Scale: tl.constexpr, NKey: tl.constexpr):
    q_tile = tl.program_id(0)
    k_group = tl.program_id(1)
    head = tl.program_id(2)
    q = q_tile * 64 + tl.arange(0, 64)
    k = k_group * NKey + tl.arange(0, NKey)
    d = tl.arange(0, D)
    q_ok = tl.load(Valid + q)
    k_ok = tl.load(Valid + k, k < Tiles * 64, False)
    qs = tl.load(Q + (head * Tiles * 64 + q[:, None]) * D + d[None, :])
    ks = tl.load(K + (head * Tiles * 64 + k[None, :]) * D + d[:, None],
                 k[None, :] < Tiles * 64, 0)
    lse = tl.load(LSE + head * Tiles * 64 + q)
    logits = tl.dot(qs, ks) * Scale
    probs = tl.where(q_ok[:, None] & k_ok[None, :], tl.exp(logits - lse[:, None]), 0.)
    mass = tl.sum(tl.sum(probs.reshape(64, NKey // 64, 64), 2), 0)
    k_tiles = k_group * (NKey // 64) + tl.arange(0, NKey // 64)
    tl.store(Mass + (head * Tiles + q_tile) * Tiles + k_tiles, mass, k_tiles < Tiles)


def dense_tile_mass(q, k, layout):
    _, mass = dense_output_and_tile_mass(q, k, k, layout)
    return mass


def dense_output_and_tile_mass(q, k, v, layout):
    query, key = [t.transpose(1, 2) for t in (q, k)]
    output, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention.default(
        query, key, v.transpose(1, 2)
    )
    heads, tiles, dim = query.size(1), len(layout.counts), query.size(-1)
    packed_q, packed_k = [
        t.index_select(2, layout.indices).contiguous() for t in (query, key)
    ]
    packed_lse = lse.index_select(2, layout.indices).contiguous()
    mass = torch.empty(heads, tiles, tiles, dtype=torch.float32, device=query.device)
    _mass_kernel[(tiles, triton.cdiv(tiles, 2), heads)](
        packed_q, packed_k, packed_lse, layout.slot_valid, mass,
        tiles, dim, dim**-.5, 128, num_warps=8,
    )
    return output.transpose(1, 2), mass


class DenseRouter:
    def __init__(self):
        self.calls = 0
        self.audit = None
        self.started = time.perf_counter()

    @contextmanager
    def replace_ranking(self):
        attention = executor.sm89_ragged_h3_attention
        route = executor._route_sm89_probability

        def ranked_attention(q, k, v, **kwargs):
            assert kwargs["query_block_size"] == BLOCK and kwargs["prefix_tokens"] == 0
            assert kwargs["video_shape"] == (1, 1, q.size(1)) and not kwargs["enable_anchors"]
            layout = executor.materialize_ragged_2d_layout(
                q.device, frames=1, height=1, width=q.size(1), logical_block=BLOCK, enable_anchors=False,
            )
            mass = dense_tile_mass(q, k, layout)

            def rank(prob, anchors, anchor_ids, **options):
                original = route(prob, anchors, anchor_ids, **options)
                fp8 = original.fp8_counts.long().unsqueeze(-1)
                fp16 = original.fp16_counts.long().unsqueeze(-1)
                slots = torch.arange(mass.size(-1), device=q.device)
                order = mass.argsort(dim=-1, descending=True, stable=True).unsqueeze(0)
                # The native compact list puts the INT8/FP8 tile IDs before the FP16 IDs.
                position = torch.where(slots < fp8, slots + fp16,
                                       torch.where(slots < fp8 + fp16, slots - fp8, slots))
                ids = order.gather(-1, position).int().contiguous()
                if self.calls == 0:
                    self.audit = self.check(q, k, layout, mass, order[0], (fp8 + fp16)[0])
                    print("DENSE_HR_AUDIT", json.dumps(self.audit, allow_nan=False), flush=True)
                self.calls += 1
                if self.calls % 90 == 0:
                    print("DENSE_HR_PROGRESS", self.calls, round(time.perf_counter() - self.started, 2), flush=True)
                return replace(original, block_ids=ids)

            executor._route_sm89_probability = rank
            try:
                return attention(q, k, v, **kwargs)
            finally:
                executor._route_sm89_probability = route

        executor.sm89_ragged_h3_attention = ranked_attention
        try:
            yield
        finally:
            executor.sm89_ragged_h3_attention = attention

    @staticmethod
    def check(q, k, layout, mass, order, counts):
        # Check against the FP32 chunked dense implementation on real first-call Q/K.
        ref = tile_scores(q[0].transpose(0, 1).float().contiguous(),
                          k[0].transpose(0, 1).float().contiguous(),
                          {"native": (layout.indices, layout.slot_valid, layout.inverse // BLOCK)})["native"]
        budget = torch.arange(ref.size(-1), device=q.device) < counts
        ref_order = ref.argsort(dim=-1, descending=True, stable=True)
        selected = torch.zeros_like(ref, dtype=torch.bool).scatter(-1, order, budget)
        ideal = torch.zeros_like(ref, dtype=torch.bool).scatter(-1, ref_order, budget)
        score_error = (mass - ref).abs().sum().item() / ref.sum().item()
        regret = ((ref * ideal).sum() - (ref * selected).sum()).item() / ref.sum().item()
        overlap = (selected & ideal).sum().item() / ideal.sum().item()
        assert score_error < 1e-3 and regret < 1e-5
        return {"score_normalized_l1": score_error, "retained_mass_regret": regret,
                "tile_overlap_with_fp32": overlap}


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    stem = args.model / cfg["models"]["shape_slat_flow_model_1024"]
    model = models.from_pretrained(str(stem)).eval().cuda()
    rows = []
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        for mode in MODES:
            print("DENSE_HR_CASE", name, mode, len(noise.coords), flush=True)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                    "backend": "anemoi", "layer": layer,
                    "sparse_config": SparseConfig(sparsity_ratio=.5),
                    "quant_config": QuantConfig(int8_ratio=.75, fp16_ratio=.25),
                }
            selector = DenseRouter() if mode == "dense" else None
            with selector.replace_ranking() if selector is not None else nullcontext():
                output = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **sample_cfg["params"])
            assert len(output.pred_x_t) == 12 and torch.equal(output.samples.coords, noise.coords)
            assert selector is None or selector.calls == 630
            feats = output.samples.feats.float()
            assert torch.isfinite(feats).all()
            if mode == "sdpa":
                reference = feats
            mse = (feats - reference).square().mean().item()
            rms = reference.square().mean().sqrt().item()
            row = {"sample": name, "mode": mode, "tokens": len(noise.coords), "mse": mse,
                   "rmse": mse**.5, "base_rms": rms, "relative_rmse": mse**.5 / rms}
            if selector is not None:
                row.update({"dense_route_calls": selector.calls, **selector.audit})
            rows.append(row)
            print("DENSE_HR_METRIC", json.dumps(row, allow_nan=False), flush=True)
        (args.output / f"{name}.json").write_text(json.dumps(rows[-3:], indent=2, allow_nan=False) + "\n")
    names = ("mse", "rmse", "base_rms", "relative_rmse")
    summary = [{"mode": mode, **{k: mean(x[k] for x in rows if x["mode"] == mode) for k in names}}
               for mode in MODES]
    (args.output / "summary.json").write_text(json.dumps({"summary": summary, "per_sample": rows},
                                                         indent=2, allow_nan=False) + "\n")
    print("DENSE_HR_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
