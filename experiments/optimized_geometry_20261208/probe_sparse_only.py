"""Attribute neighbor-layout error on fixed HR Q/K/V and audit the FP16 ablation."""
import argparse
import json
from pathlib import Path

import torch
from anemoi.layers.attention.mpa import executor

from analyze_morton import QKV_CALLS, capture_qkv, diagnose_snapshot, replay
from bench import models, samplers, stage_input
from run_neighbor import build_layout
from run_sparse_only import full_precision_tiles


def verify_kernel(qkv, order, inverse, layer):
    mixed = replay(qkv, order, inverse, .5, layer)
    with full_precision_tiles() as calls:
        pure = replay(qkv, order, inverse, .5, layer)
    assert calls == [1, 0] and torch.equal(pure["mask"], mixed["mask"])
    assert torch.equal(pure["block"], mixed["block"])
    q, k, v = [z.transpose(0, 1).float() for z in qkv.unbind(1)]
    rows = torch.arange(0, q.size(1), 37, device=q.device)
    blocks = pure["block"]
    head = torch.arange(q.size(0), device=q.device)[:, None, None]
    mask = pure["mask"][head, blocks[rows, None], blocks[None, :]]
    logits = (q[:, rows] @ k.transpose(-1, -2)) * q.size(-1)**-.5
    nonempty = mask.any(-1, keepdim=True)
    logits.masked_fill_(~mask, -torch.inf).masked_fill_(~nonempty, 0.)
    reference = (logits.softmax(-1) * nonempty) @ v
    reference_power = reference.square().mean().item()
    assert reference_power > 0 and torch.isfinite(pure["mixed"]).all()
    fp16_mse = (pure["mixed"][:, rows] - reference).square().mean().item() / reference_power
    mixed_mse = (mixed["mixed"][:, rows] - reference).square().mean().item() / reference_power
    assert fp16_mse < .01, (fp16_mse, mixed_mse)
    return {"sampled_queries": len(rows), "fp16_vs_masked_fp32_relative_mse": fp16_mse,
            "mixed_vs_masked_fp32_relative_mse": mixed_mse}


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    stem = args.model / cfg["models"]["shape_slat_flow_model_1024"]
    model = models.from_pretrained(str(stem)).eval().cuda()
    rows, kernel_checks = [], []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords),
            logical_block=64, enable_anchors=False,
        )
        assert torch.equal(native.indices[native.slot_valid], torch.arange(len(noise.coords), device=noise.coords.device))
        packed, _ = build_layout(noise.coords, native)
        order = packed.indices[packed.slot_valid]
        inverse = order.argsort()
        print("SPARSE_PROBE_CASE", name, flush=True)
        captured = capture_qkv(model, sampler, noise, cond, neg, sampler_cfg["params"], QKV_CALLS)
        for call in QKV_CALLS:
            forward, layer = divmod(call, 30)
            qkv = captured.pop(call)
            if call in (0, 314, 629):
                identity = torch.arange(len(order), device=order.device)
                for label, indices, restore in (("native", identity, identity), ("neighbor", order, inverse)):
                    result = verify_kernel(qkv, indices, restore, layer)
                    kernel_checks.append({"sample": name, "call": call, "grouping": label, **result})
            metrics = diagnose_snapshot(qkv, order, inverse, layer, alternate="neighbor",
                                        ratios=(.5,), coords=noise.coords[:, 1:])
            for item in metrics:
                row = {"sample": name, "call": call, "forward": forward, "layer": layer, **item}
                rows.append(row)
                print("SPARSE_PROBE", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps({"snapshots": rows, "kernel_checks": kernel_checks},
                                      indent=2, allow_nan=False) + "\n")
    print("SPARSE_PROBE_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
