"""Benchmark first-step dense routing and optional residual on fixed HR inputs."""

from argparse import ArgumentParser
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median
import time

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from run_dense_hr import DenseRouter, dense_output_and_tile_mass, models, samplers, stage_input


MODES = ("sdpa", "draftmap", "reuse", "reuse_residual")


class AnchorReuse:
    def __init__(self, model, neg, compensate, audit):
        self.model = model
        self.neg = neg
        self.compensate = compensate
        self.verify = audit
        self.layers = len(model.blocks)
        self.cache = {}
        self.calls = 0
        self.forwards = 0
        self.layer = 0
        self.anchor_forwards = []
        self.audit = None

    def on_forward(self, _model, inputs):
        assert self.forwards == 0 or self.layer == self.layers
        self.branch = "negative" if inputs[2] is self.neg else "positive"
        self.layer = 0
        self.forwards += 1

    @contextmanager
    def install(self):
        native = executor.sm89_ragged_h3_attention
        original_route = executor._route_sm89_probability
        meanmap = executor.draft_probability
        mixedmap = executor.sm89_h3_draft_probability
        hook = self.model.register_forward_pre_hook(self.on_forward)

        def skip_draftmap(*args, **kwargs):
            return None

        def attention(q, k, v, **kwargs):
            key = (self.branch, self.layer)
            self.layer += 1
            self.calls += 1
            anchor = key not in self.cache
            if anchor:
                assert self.forwards <= 2
                if key[1] == 0:
                    self.anchor_forwards.append((self.forwards, self.branch))
                assert kwargs["query_block_size"] == 64 and kwargs["prefix_tokens"] == 0
                assert not kwargs["enable_anchors"] and kwargs["video_shape"] == (1, 1, q.size(1))
                layout = executor.materialize_ragged_2d_layout(
                    q.device, frames=1, height=1, width=q.size(1), logical_block=64, enable_anchors=False
                )
                dense, mass = dense_output_and_tile_mass(q, k, v, layout)
            else:
                executor.draft_probability = executor.sm89_h3_draft_probability = skip_draftmap

            def route(probability, anchors, anchor_ids, **options):
                if not anchor:
                    assert probability is None
                    return self.cache[key][0]
                original = original_route(probability, anchors, anchor_ids, **options)
                fp8 = original.fp8_counts.long().unsqueeze(-1)
                fp16 = original.fp16_counts.long().unsqueeze(-1)
                order = mass.argsort(dim=-1, descending=True, stable=True).unsqueeze(0)
                slots = torch.arange(mass.size(-1), device=q.device)
                position = torch.where(slots < fp8, slots + fp16,
                                       torch.where(slots < fp8 + fp16, slots - fp8, slots))
                packed = replace(original, block_ids=order.gather(-1, position).int().contiguous())
                self.cache[key] = (packed, None)
                if self.verify and self.calls == 1:
                    self.audit = DenseRouter.check(q, k, layout, mass, order[0], (fp8 + fp16)[0])
                return packed

            executor._route_sm89_probability = route
            try:
                sparse = native(q, k, v, **kwargs)
            finally:
                executor._route_sm89_probability = original_route
                executor.draft_probability = meanmap
                executor.sm89_h3_draft_probability = mixedmap
            if anchor:
                if self.compensate:
                    self.cache[key] = (self.cache[key][0], dense - sparse)
                return dense
            return sparse + self.cache[key][1] if self.compensate else sparse

        executor.sm89_ragged_h3_attention = attention
        try:
            yield
        finally:
            executor.sm89_ragged_h3_attention = native
            hook.remove()

    def stats(self, tokens, device):
        digest = hashlib.sha256()
        layout = executor.materialize_ragged_2d_layout(
            device, frames=1, height=1, width=tokens, logical_block=64, enable_anchors=False
        )
        sizes = layout.counts.cpu()
        token_fractions = []
        block_fractions = []
        for key in sorted(self.cache):
            route, _ = self.cache[key]
            ids = route.block_ids.cpu()
            fp8, fp16 = route.fp8_counts.cpu(), route.fp16_counts.cpu()
            counts = fp8 + fp16
            kept = torch.arange(len(sizes)) < counts.unsqueeze(-1)
            token_pairs = ((sizes[ids.long().clamp(min=0)] * kept).sum(dim=-1) * sizes).sum()
            token_fractions.append(token_pairs.item() / (tokens**2 * ids.size(1)))
            block_fractions.append(kept.float().mean().item())
            for tensor in (ids, fp8, fp16):
                digest.update(tensor.numpy().tobytes())
        return {
            "anchor_forwards": self.anchor_forwards,
            "anchor_calls": len(self.cache),
            "reuse_calls": self.calls - len(self.cache),
            "anchor_route_sha256": digest.hexdigest(),
            "anchor_token_pair_range": [min(token_fractions), max(token_fractions)],
            "anchor_block_pair_range": [min(block_fractions), max(block_fractions)],
            "residual_dtype": str(self.cache["positive", 0][1].dtype) if self.compensate else None,
            "audit": self.audit,
        }


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"]))
    model = model.eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model, "hr", args.coords / args.sample / "sdpa", args.conditions / args.sample)
    cpu_rng, gpu_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    n = len(noise.coords)
    results = {mode: {"seconds": []} for mode in MODES}
    args.output.mkdir(parents=True, exist_ok=True)

    def sample(mode, warmup):
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        for layer, block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                "backend": "anemoi", "layer": layer,
                "sparse_config": SparseConfig(sparsity_ratio=.5),
                "quant_config": QuantConfig(int8_ratio=.75, fp16_ratio=.25),
            }
        reuse = AnchorReuse(model, neg, mode == "reuse_residual", warmup) if mode.startswith("reuse") else None
        torch.cuda.synchronize()
        start = time.perf_counter()
        with reuse.install() if reuse is not None else nullcontext():
            out = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **sample_cfg["params"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(out.pred_x_t) == 12 and torch.equal(out.samples.coords, noise.coords)
        if reuse is not None:
            assert reuse.forwards == 21 and reuse.calls == 630
            assert reuse.anchor_forwards == [(1, "positive"), (2, "negative")]
            assert len(reuse.cache) == 60
        feats = out.samples.feats.cpu()
        assert torch.isfinite(feats).all()
        if warmup and reuse is not None:
            results[mode].update(reuse.stats(n, noise.coords.device))
        return feats, elapsed

    outputs = {}
    for mode in MODES:
        outputs[mode], elapsed = sample(mode, True)
        print("WARMUP", mode, elapsed, flush=True)
        destination = args.output / mode
        destination.mkdir(exist_ok=True)
        torch.save((noise.coords.cpu(), outputs[mode]), destination / "shape_hr.pt")
    assert results["reuse"]["anchor_route_sha256"] == results["reuse_residual"]["anchor_route_sha256"]
    for index in range(args.repeats):
        offset = index % len(MODES)
        order = MODES[offset:] + MODES[:offset]
        for mode in order:
            feats, elapsed = sample(mode, False)
            results[mode]["seconds"].append(elapsed)
            results[mode]["repeat_max_abs_diff"] = max(
                results[mode].get("repeat_max_abs_diff", 0), (feats.float() - outputs[mode].float()).abs().max().item()
            )
            print("TIMED", index, mode, elapsed, flush=True)
    reference = outputs["sdpa"].float()
    rms = reference.square().mean().sqrt().item()
    for mode, row in results.items():
        mse = (outputs[mode].float() - reference).square().mean().item()
        row.update(median_s=median(row["seconds"]), mse=mse, rmse=mse**.5, relative_rmse=mse**.5 / rms)
    result = {"sample": args.sample, "tokens": n, "reference_rms": rms, "modes": results}
    (args.output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("ANCHOR_REUSE_DONE", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--sample", default="0_img")
    parser.add_argument("--repeats", type=int, default=4)
    run(parser.parse_args())
