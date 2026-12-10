"""Ablate addition of the first-step residual with fixed HR DraftMap routes."""

from argparse import ArgumentParser
from contextlib import ExitStack, contextmanager
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor
from bench import attention, models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride
from run_neighbor import build_layout


MODES = {"sdpa": (), "with_residual": (1,), "without_residual": (1,)}


def full_attention(q, k, v):
    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                          v.transpose(1, 2)).transpose(1, 2).contiguous()


class Refresh:
    def __init__(self, model, cond, neg, schedule, layout, add_residual):
        self.model = model
        self.cond = cond
        self.neg = neg
        self.schedule = schedule
        self.add_residual = add_residual
        self.layout = layout
        self.layers = len(model.blocks)
        self.layer = self.layers
        self.branch = None
        self.time = None
        self.step = 0
        self.forwards = []
        self.calibrations = []
        self.routes = {}
        self.residuals = {}
        self.route_calls = 0
        self.refresh_calls = 0
        self.calls = 0
        self.scorer = ScoreOverride("bf16")

    def forward(self, _model, inputs):
        assert self.layer == self.layers
        self.layer = 0
        t = float(inputs[1][0])
        if t != self.time:
            self.step += 1
            self.time = t
        assert inputs[2] is self.cond or inputs[2] is self.neg
        self.branch = "positive" if inputs[2] is self.cond else "negative"
        self.forwards.append((self.step, self.branch))

    @contextmanager
    def install(self):
        native = executor.sm89_ragged_h3_attention
        hook = self.model.register_forward_pre_hook(self.forward)

        def skip(*args, **kwargs):
            return None

        def override(q, k, v, **kwargs):
            assert kwargs["query_block_size"] == 64 and kwargs["prefix_tokens"] == 0
            key = self.branch, self.layer
            self.layer += 1
            self.calls += 1
            first = key not in self.routes
            calibrate = self.step in self.schedule
            assert not first or self.step == 1

            def route(scores, anchors, anchor_ids, **options):
                if first:
                    self.routes[key] = self.scorer.route(scores, anchors, anchor_ids, **options)
                    self.route_calls += 1
                else:
                    assert scores is None
                return self.routes[key]

            scorer = self.scorer.score if first else skip
            with patch.object(executor, "_route_sm89_probability", route), patch.object(
                executor, "sm89_h3_draft_probability", scorer
            ), patch.object(executor, "draft_probability", skip):
                sparse = native(q, k, v, **kwargs)
            if calibrate:
                dense = full_attention(q, k, v)
                if self.add_residual:
                    self.residuals[key] = dense.float() - sparse.float()
                self.refresh_calls += 1
                if key[1] == 0:
                    self.calibrations.append((self.step, self.branch))
                return dense
            if self.add_residual:
                return (sparse.float() + self.residuals[key]).to(sparse.dtype)
            return sparse

        try:
            with patch.object(executor, "sm89_ragged_h3_attention", override), patch.object(
                executor, "materialize_ragged_2d_layout", return_value=self.layout
            ):
                yield
        finally:
            hook.remove()

    def stats(self):
        assert self.step == 12 and len(self.forwards) == 21 and self.calls == 630
        assert self.layer == self.layers and self.route_calls == self.scorer.calls == 60
        assert self.calibrations == [item for item in self.forwards if item[0] in self.schedule]
        assert self.refresh_calls == self.layers * len(self.calibrations)
        assert len(self.routes) == 60 and len(self.residuals) == (60 if self.add_residual else 0)
        sha = hashlib.sha256()
        for key in sorted(self.routes):
            route = self.routes[key]
            for tensor in (route.block_ids, route.fp8_counts, route.fp16_counts):
                sha.update(tensor.cpu().numpy().tobytes())
        return {"calibration_forwards": self.calibrations, "calibration_attention_calls": self.refresh_calls,
                "cached_route_calls": self.route_calls, "route_sha256": sha.hexdigest()}


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model, "hr", args.coords, args.conditions)
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    native = executor.materialize_ragged_2d_layout(noise.coords.device, frames=1, height=1,
        width=len(noise.coords), logical_block=64, enable_anchors=False)
    layout, _ = build_layout(noise.coords, native)
    budget = SparseConfig(sparsity_ratio=.5)
    quant = QuantConfig(int8_ratio=.75, fp16_ratio=.25)
    expected = json.loads((args.prior / "results.json").read_text())["modes"]
    results = {"sample": "0_img", "active_tokens": len(noise.coords), "seed": 42, "modes": {}}
    args.output.mkdir(parents=True, exist_ok=True)
    for mode, schedule in MODES.items():
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        for layer, block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = None if not schedule else {
                "backend": "anemoi", "layer": layer, "sparse_config": budget, "quant_config": quant,
            }
        refresh = Refresh(model, cond, neg, schedule, layout, mode == "with_residual") if schedule else None
        torch.cuda.synchronize()
        start = time.perf_counter()
        with ExitStack() as ctx:
            if refresh:
                ctx.enter_context(refresh.install())
            sampled = sampler.sample(model, noise, cond=cond, neg_cond=neg,
                                     verbose=False, **sampler_cfg["params"])
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        assert len(sampled.pred_x_t) == 12 and torch.equal(sampled.samples.coords, noise.coords)
        feats = sampled.samples.feats.float().cpu()
        assert torch.isfinite(feats).all()
        if mode == "sdpa":
            reference = feats
        rms = reference.square().mean().sqrt().item()
        mse = (feats - reference).square().mean().item()
        stats = refresh.stats() if refresh else {}
        previous = {"sdpa": "sdpa", "with_residual": "step1"}.get(mode)
        if previous is not None:
            old_coords, old_feats = torch.load(args.prior / previous / "shape_hr.pt", map_location="cpu", weights_only=True)
            assert torch.equal(old_coords, noise.coords.cpu())
            stats["matches_previous_latent_bitwise"] = bool(torch.equal(old_feats.float(), feats))
            if refresh:
                assert stats["route_sha256"] == expected["step1"]["route_sha256"]
        row = {"calibration_steps": schedule, "latent_mse": mse, "latent_rmse": mse**.5,
               "latent_relative_rmse": mse**.5/rms, "single_pass_sampler_seconds": elapsed, **stats}
        if mode == "without_residual":
            assert row["route_sha256"] == results["modes"]["with_residual"]["route_sha256"]
        results["modes"][mode] = row
        destination = args.output / mode
        destination.mkdir(exist_ok=True)
        torch.save((noise.coords.cpu(), feats), destination / "shape_hr.pt")
        (args.output / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
        print("REFRESH_RESULT", mode, json.dumps(row), flush=True)
    print("REFRESH_DONE", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for flag in ("model", "coords", "conditions", "prior", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())
