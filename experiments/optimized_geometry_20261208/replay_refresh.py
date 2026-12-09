"""Replay same-trajectory HR attention with a fixed DraftMap route and several residual refresh schedules."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from analyze_morton import BLOCK, capture_qkv, replay
from bench import models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride
from run_neighbor import build_layout
from anemoi.layers.attention.mpa import executor


def regions(coords, queries):
    groups = {}
    generator = torch.Generator().manual_seed(42)
    groups["uniform"] = torch.randperm(len(coords), generator=generator)[:768].to(coords.device)
    for query in queries:
        index = query["token"]
        xyz = torch.tensor(query["xyz"], device=coords.device)
        assert torch.equal(coords[index], xyz)
        nearby = (coords - xyz).abs().amax(-1) <= 3
        groups[query["label"]] = nearby.nonzero().flatten()
        assert len(groups[query["label"]]) > 1
    merged = torch.cat(list(groups.values())).unique()
    return merged, {name: torch.searchsorted(merged, group) for name, group in groups.items()}


def outputs(q, k, v, rows, blocks, masks):
    head = torch.arange(q.size(0), device=q.device)[:, None, None]
    results = {"dense": []} | {name: [] for name in masks}
    for selected in rows.split(96):
        logits = (q[:, selected] @ k.transpose(-1, -2)) * q.size(-1)**-.5
        results["dense"].append(logits.softmax(-1) @ v)
        for name, mask in masks.items():
            keep = mask[head, blocks[selected, None], blocks[None, :]]
            active = keep.any(-1, keepdim=True)
            masked = logits.masked_fill(~keep, -torch.inf).masked_fill_(~active, 0.)
            results[name].append((masked.softmax(-1) * active) @ v)
    return {name: torch.cat(parts, dim=1) for name, parts in results.items()}


def measurements(dense, outputs_by_route, residuals, groups):
    metrics = {}
    for name, sparse in outputs_by_route.items():
        delta = dense - sparse
        corrected = delta - residuals[name]
        modes = {}
        for group, indices in groups.items():
            power = dense[:, indices].square().sum(dtype=torch.float64).item()
            modes[group] = {
                "n_queries": len(indices),
                "dense_sse": power,
                "raw_sse": delta[:, indices].square().sum(dtype=torch.float64).item(),
                "corrected_sse": corrected[:, indices].square().sum(dtype=torch.float64).item(),
            }
        metrics[name] = modes
    return metrics


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    model_config = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_config = model_config["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_config["name"])(**sampler_config["args"])
    model = models.from_pretrained(
        str(args.model / model_config["models"]["shape_slat_flow_model_1024"])
    ).eval().cuda()
    noise, cond, neg = stage_input(model, "hr", args.coords, args.conditions)
    xyz = noise.coords[:, 1:]
    query_ids, groups = regions(xyz, json.loads(args.queries.read_text()))
    native = executor.materialize_ragged_2d_layout(
        xyz.device, frames=1, height=1, width=len(xyz),
        logical_block=BLOCK, enable_anchors=False,
    )
    layout, _ = build_layout(noise.coords, native)
    order = layout.indices[layout.slot_valid]
    inverse = order.argsort()
    blocks = layout.inverse // BLOCK
    layers = (0, 14, 29)
    calls = tuple(f * 30 + layer for f in range(21) for layer in layers)
    trace = []
    pos_proj = cond["proj"]
    neg_proj = neg["proj"]

    def track(_module, inputs, kwargs):
        proj = kwargs["proj_cond"] if "proj_cond" in kwargs else (
            kwargs["proj"] if "proj" in kwargs else None
        )
        # The sampler calls model(x_t, timestep, cond, **kwargs).
        if len(inputs) > 2 and isinstance(inputs[2], dict):
            proj = inputs[2]["proj"]
        assert proj is pos_proj or proj is neg_proj
        trace.append((round(float(inputs[1][0]) / 1000, 7), "pos" if proj is pos_proj else "neg"))

    hook = model.register_forward_pre_hook(track, with_kwargs=True)
    try:
        snapshots = capture_qkv(model, sampler, noise, cond, neg, sampler_config["params"], calls)
    finally:
        hook.remove()
    assert len(trace) == 21
    timestamps = list(dict.fromkeys(t for t, _ in trace))
    assert len(timestamps) == 12
    del model, noise, cond, neg
    torch.cuda.empty_cache()
    print("CAPTURED", trace, {k: len(v) for k, v in groups.items()}, flush=True)

    scorer = ScoreOverride("bf16")
    schedules = {"step1": (1,), "step1_7": (1, 7), "step1_5_10": (1, 5, 10)}
    caches = {}
    records = []
    for call in calls:
        forward, layer = divmod(call, 30)
        t, branch = trace[forward]
        step = timestamps.index(t) + 1
        qkv = snapshots.pop(call)
        cache_key = layer, branch
        if cache_key not in caches:
            assert step == 1
            with patch.object(executor, "sm89_h3_draft_probability", scorer.score), patch.object(
                executor, "_route_sm89_probability", scorer.route
            ):
                route = replay(qkv, order, inverse, .5, layer)
            assert torch.equal(route["block"], blocks)
            caches[cache_key] = route["mask"], {}
        mask, residuals = caches[cache_key]
        q, k, v = [x.transpose(0, 1).float().contiguous() for x in qkv.unbind(1)]
        out = outputs(q, k, v, query_ids, blocks, {"sparse": mask})
        dense, sparse = out["dense"], out["sparse"]
        calibration = [name for name, schedule in schedules.items() if step in schedule]
        for name in calibration:
            residuals[name] = dense - sparse
        metrics = measurements(dense, {name: sparse for name in schedules}, residuals, groups)
        assert all(g["corrected_sse"] == 0 for name in calibration for g in metrics[name].values())
        row = {"forward": forward, "step": step, "t": t, "layer": layer, "branch": branch,
               "calibrated": calibration, "metrics": metrics}
        records.append(row)
        print("REPLAY", forward, layer, branch, calibration, flush=True)
    result = {"gpu": torch.cuda.get_device_name(), "n_tokens": len(xyz),
              "route_precision": "BF16 logits and output score, FP32 softmax",
              "attention_precision": "FP32, no TF32", "block_size": BLOCK,
              "skip_ratio": .5, "region_radius": 3, "seed": 42, "schedules": schedules, "records": records,
              "peak_torch_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2)}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("DONE", args.output, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "queries", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
