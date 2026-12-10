"""Recompute BF16 DraftMap every call and refresh only the cached attention output residual at scheduled steps."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor
from bench import models, samplers, stage_input

from bench_refresh import Refresh, full_attention
from run_neighbor import build_layout


class DynamicResidual(Refresh):
    @contextmanager
    def install(self):
        native = executor.sm89_ragged_h3_attention
        hook = self.model.register_forward_pre_hook(self.forward)

        def override(q, k, v, **kwargs):
            assert kwargs["query_block_size"] == 64 and kwargs["prefix_tokens"] == 0
            key = self.branch, self.layer
            self.layer += 1
            self.calls += 1
            sparse = native(q, k, v, **kwargs)
            if self.step in self.schedule:
                dense = full_attention(q, k, v)
                self.residuals[key] = dense.float() - sparse.float()
                self.refresh_calls += 1
                return dense
            return (sparse.float() + self.residuals[key]).to(sparse.dtype)

        try:
            with patch.object(executor, "sm89_ragged_h3_attention", override), patch.object(
                executor, "materialize_ragged_2d_layout", return_value=self.layout
            ), patch.object(
                executor, "sm89_h3_draft_probability", self.scorer.score
            ), patch.object(executor, "_route_sm89_probability", self.scorer.route):
                yield
        finally:
            hook.remove()

    def stats(self):
        assert self.step == 12 and len(self.forwards) == 21 and self.layer == self.layers
        assert self.calls == self.scorer.calls == 630
        calibrations = [item for item in self.forwards if item[0] in self.schedule]
        assert self.refresh_calls == self.layers * len(calibrations)
        assert len(self.residuals) == 60 and not self.routes
        return {"draftmap_route_calls": self.scorer.calls, "dense_calibration_calls": self.refresh_calls,
                "calibration_forwards": calibrations}


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model, "hr", args.coords, args.conditions)
    layout = executor.materialize_ragged_2d_layout(
        noise.coords.device, frames=1, height=1, width=len(noise.coords),
        logical_block=64, enable_anchors=False,
    )
    layout, _ = build_layout(noise.coords, layout)
    sparse = SparseConfig(sparsity_ratio=.5)
    quant = QuantConfig(int8_ratio=.75, fp16_ratio=.25)
    for layer, block in enumerate(model.blocks):
        block.self_attn.draft_attention2_options = {
            "backend": "anemoi", "layer": layer, "sparse_config": sparse, "quant_config": quant,
        }
    coords, reference = torch.load(args.reference, map_location="cpu", weights_only=True)
    assert torch.equal(coords, noise.coords.cpu())
    cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    schedules = {"dynamic_step1_7": (1, 7), "dynamic_step1_5_10": (1, 5, 10)}
    metrics = {}
    for mode, schedule in schedules.items():
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        controller = DynamicResidual(model, cond, neg, schedule, layout)
        with controller.install():
            sampled = sampler.sample(model, noise, cond=cond, neg_cond=neg,
                                     verbose=False, **sampler_cfg["params"])
        assert len(sampled.pred_x_t) == 12 and torch.equal(sampled.samples.coords, noise.coords)
        feats = sampled.samples.feats.float().cpu()
        assert torch.isfinite(feats).all()
        mse = (feats - reference.float()).square().mean().item()
        row = {"sample": "0_img", "active_tokens": len(coords), "calibration_steps": schedule,
               "latent_mse": mse, "latent_rmse": mse**.5, "latent_relative_rmse":
               mse**.5 / reference.float().square().mean().sqrt().item(), **controller.stats()}
        folder = args.output / mode
        folder.mkdir(parents=True, exist_ok=True)
        torch.save((coords, feats), folder / "shape_hr.pt")
        metrics[mode] = row
        print("DYNAMIC_REFRESH_RESULT", mode, json.dumps(row), flush=True)
        del controller, sampled
    (args.output / "results.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print("DYNAMIC_REFRESH_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "coords", "conditions", "reference", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    run(parser.parse_args())
