"""Test score precision separately from pooling, budgets, and sparse QK/PV arithmetic."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from analyze_morton import BLOCK, capture_qkv, replay, route_mask
from bench import models, samplers, stage_input
from run_neighbor import build_layout


def score_variants(q, k, qmax, kmax, weight, probe=False):
    scale = q.size(-1)**-.5
    mean_logits = (q.float() @ k.float().transpose(-1, -2)) * scale
    max_logits = (qmax.float() @ kmax.float().transpose(-1, -2)) * scale
    if not probe:
        return mean_logits, max_logits
    # Preserve a half-precision logits stage in this reference to isolate the output cast.
    mean_rounded = mean_logits.half().float().softmax(-1)
    max_rounded = max_logits.half().float().softmax(-1)
    return mean_logits, max_logits, mean_rounded * (1 - weight) + max_rounded * weight


def probabilities(mean, max_, weight, *, log):
    if log:
        return torch.logaddexp(mean.log_softmax(-1) + math.log1p(-weight),
                               max_.log_softmax(-1) + math.log(weight))
    return mean.softmax(-1) * (1 - weight) + max_.softmax(-1) * weight


def bf16_probabilities(mean, max_, weight, *, round_logits=True):
    if round_logits:
        mean, max_ = mean.bfloat16().float(), max_.bfloat16().float()
    return probabilities(mean, max_, weight, log=False).bfloat16().float()


def phase_route(scores, route, options):
    n16, n8, n4 = executor._route_counts(
        scores.size(-2) * scores.size(-1), sparsity_ratio=options["sparsity_ratio"],
        nvfp4_ratio=0., fp8_ratio=options["int8_ratio"], fp16_ratio=options["fp16_ratio"],
    )
    assert n4 == options["anchor_count"] == 0
    order = scores.flatten(-2).argsort(dim=-1, descending=True, stable=True)
    labels = torch.zeros_like(scores.flatten(-2), dtype=torch.float16)
    labels.scatter_(-1, order[..., :n16], 2.)
    labels.scatter_(-1, order[..., n16:n16 + n8], 1.)
    # Phase labels are exact in FP16. Ordering by those labels can no longer underflow.
    result = route(labels.view_as(scores), None, None, **options)
    assert result.fp16_blocks_per_head == n16 and result.fp8_blocks_per_head == n8
    return result


def exact_plan(a, b):
    for name in ("block_ids", "fp8_counts", "fp16_counts", "nvfp4_counts"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name


def examples(scores, plan, selected, *, log_values=False):
    b = scores.size(-1)
    mask = route_mask(plan.block_ids, plan.fp8_counts + plan.fp16_counts, b)
    head = scores[0, 5]
    picked = mask[5]
    indices = selected.long()
    own = head[indices, indices]
    ranks = head.flatten().argsort(descending=True, stable=True)
    invert = torch.empty_like(ranks)
    invert[ranks] = torch.arange(ranks.numel(), device=head.device) + 1
    return {"zero_scores": int((head == 0).sum()), "cutoff": head[picked].amin().item(),
            "own_score": own.tolist(), "score_is_log": log_values,
            "own_rank": invert[indices * b + indices].tolist(),
            "own_kept": picked[indices, indices].tolist(), "block_ids": indices.tolist(),
            "budget": int(picked.sum())}


class ScoreOverride:
    def __init__(self, mode, selected=None, *, probe=False):
        self.mode = mode
        self.selected = selected
        self.probe = probe
        self.scorer = executor.sm89_h3_draft_probability
        self.router = executor._route_sm89_probability
        self.calls = 0
        self.info = None

    def score(self, q, k, qmax, kmax, *, maxpool_weight):
        native = self.scorer(q, k, qmax, kmax, maxpool_weight=maxpool_weight) if self.probe else None
        values = score_variants(q, k, qmax, kmax, maxpool_weight, self.probe)
        mean, max_ = values[:2]
        if self.probe:
            pre_cast = values[2]
            self.diagnostics = {"native": native, "fp32_from_fp16_logits": pre_cast,
                                "fp32_probability": probabilities(mean, max_, maxpool_weight, log=False),
                                "fp32_log": probabilities(mean, max_, maxpool_weight, log=True),
                                "bf16_score_from_fp16_logits": pre_cast.bfloat16().float(),
                                "bf16_score_from_fp32_logits": bf16_probabilities(mean, max_, maxpool_weight,
                                                                                round_logits=False),
                                "bf16_logits_and_score": bf16_probabilities(mean, max_, maxpool_weight)}
            return native
        if self.mode == "bf16":
            return bf16_probabilities(mean, max_, maxpool_weight)
        return probabilities(mean, max_, maxpool_weight, log=self.mode == "log")

    def route(self, scores, anchors, anchor_ids, **options):
        assert anchors is anchor_ids is None
        self.calls += 1
        if self.probe:
            native = self.router(scores, anchors, anchor_ids, **options)
            exact_plan(native, phase_route(scores, self.router, options))
            self.info = {}
            for method, value in self.diagnostics.items():
                plan = phase_route(value, self.router, options)
                self.info[method] = examples(value, plan, self.selected, log_values=method.endswith("_log"))
            return native
        result = phase_route(scores, self.router, options)
        if self.calls == 601 and self.selected is not None:
            self.info = examples(scores, result, self.selected, log_values=self.mode == "log")
        return result


def run_probe(model, sampler, noise, cond, neg, params, native, candidate, selected):
    qkv = capture_qkv(model, sampler, noise, cond, neg, params, (600,))[600]
    identity = torch.arange(len(noise.coords), device=noise.coords.device)
    permutation = candidate.indices[candidate.slot_valid]
    rows = {}
    for name, layout, order in (("native", native, identity), ("neighbor", candidate, permutation)):
        runner = ScoreOverride("native", layout.inverse[selected] // BLOCK, probe=True)
        with patch.object(executor, "sm89_h3_draft_probability", runner.score):
            # replay captures logical and native routes; point its delegate at the audited router.
            with patch.object(executor, "_route_sm89_probability", runner.route):
                replay(qkv, order, order.argsort(), .5, 0)
        assert runner.calls == 1
        rows[name] = runner.info
    return rows


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    budget = SparseConfig(sparsity_ratio=.5)
    precision = QuantConfig(int8_ratio=.75, fp16_ratio=.25)
    materialize = executor.materialize_ragged_2d_layout
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        rng = (torch.get_rng_state(), torch.cuda.get_rng_state())
        native = materialize(noise.coords.device, frames=1, height=1, width=len(noise.coords),
                             logical_block=BLOCK, enable_anchors=False)
        candidate, _ = build_layout(noise.coords, native)
        selected = torch.tensor([12105, 8069, 2923, 4437], device=noise.coords.device) if name == "0_img" else None
        if selected is not None and not args.shape_only_fixture:
            assert noise.coords[selected, 1:].tolist() == [[48, 31, 51], [34, 18, 58], [16, 41, 38], [22, 52, 31]]
            probe = run_probe(model, sampler, noise, cond, neg, sampler_cfg["params"], native, candidate, selected)
            (args.output / "probe.json").write_text(json.dumps(probe, indent=2, allow_nan=False) + "\n")
            print("FP32_PROBE_DONE", flush=True)
        metrics = []
        modes = ("original", "bf16") if args.bf16 else ("original", "fp32", "log")
        variants = [("native", "sdpa"), *((l, m) for l in ("native", "neighbor") for m in modes)]
        if args.shape_only_fixture:
            variants = [("native", "sdpa"), ("neighbor", "original"), ("neighbor", "bf16")]
        for layout_name, mode in variants:
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            layout = candidate if layout_name == "neighbor" else native
            runner = None if mode in ("sdpa", "original") else ScoreOverride(
                mode, None if selected is None else layout.inverse[selected] // BLOCK)
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                    "backend": "anemoi", "layer": layer, "sparse_config": budget, "quant_config": precision,
                }
            start = time.perf_counter()
            with ExitStack() as ctx:
                if layout_name == "neighbor":
                    ctx.enter_context(patch.object(executor, "materialize_ragged_2d_layout", return_value=candidate))
                if runner is not None:
                    ctx.enter_context(patch.object(executor, "sm89_h3_draft_probability", runner.score))
                    ctx.enter_context(patch.object(executor, "_route_sm89_probability", runner.route))
                outcome = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **sampler_cfg["params"])
            assert len(outcome.pred_x_t) == 12 and torch.equal(outcome.samples.coords, noise.coords)
            assert runner is None or runner.calls == 630
            observed = outcome.samples.feats.float()
            assert torch.isfinite(observed).all()
            if args.shape_only_fixture:
                dst = args.output / name / mode
                dst.mkdir(parents=True, exist_ok=True)
                torch.save((noise.coords.cpu(), observed.cpu()), dst / "shape_hr.pt")
            if mode == "sdpa":
                reference = observed
            mse = (observed - reference).square().mean().item()
            row = {"sample": name, "layout": layout_name, "mode": mode, "mse": mse,
                   "rmse": mse**.5, "relative_rmse": mse**.5 / reference.square().mean().sqrt().item(),
                   "sampler_s": time.perf_counter() - start, "forward20_own_block": runner.info if runner else None}
            metrics.append(row)
            print("FP32_HR", json.dumps(row, allow_nan=False), flush=True)
            (args.output / f"{name}.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print("FP32_HR_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--shape-only-fixture", action="store_true", help="Save a matched SDPA and neighbor latent triplet")
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
