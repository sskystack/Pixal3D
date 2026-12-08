"""Separate SM89 DraftMap routing error from mixed-precision error on fixed Q/K/V."""
import argparse
from pathlib import Path
import json

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from anemoi.layers.attention.mpa import executor

from bench import attention, models, samplers, stage_input
from bench_morton import morton_permutation


QKV_CALLS = (0, 14, 29, 300, 314, 329, 600, 614, 629)
BLOCK = 64


def capture_qkv(model, sampler, noise, cond, neg, params, calls):
    captured = {}
    backend = attention.sparse_scaled_dot_product_attention
    count = 0

    def record(*args, **kwargs):
        nonlocal count
        output = backend(*args, **kwargs)
        if len(args) == 1:
            if count in calls:
                qkv = args[0]
                assert torch.equal(qkv.coords, noise.coords)
                captured[count] = qkv.feats.detach().clone()
            count += 1
        return output

    attention.sparse_scaled_dot_product_attention = record
    try:
        result = sampler.sample(model, noise, cond=cond, neg_cond=neg, verbose=False, **params)
        assert len(result.pred_x_t) == 12 and count == 630 and set(captured) == set(calls)
    finally:
        attention.sparse_scaled_dot_product_attention = backend
    return captured


def route_mask(ids, counts, blocks):
    assert ids.ndim == 4 and ids.size(0) == 1 and ids.size(2) == blocks
    assert counts.shape == ids.shape[:-1]
    valid = torch.arange(ids.size(-1), device=ids.device) < counts[0, :, :, None]
    heads, query, slots = valid.nonzero(as_tuple=True)
    key = ids[0, heads, query, slots].long()
    assert torch.all((key >= 0) & (key < blocks))
    mask = torch.zeros((ids.size(1), blocks, blocks), device=ids.device, dtype=torch.bool)
    mask[heads, query, key] = True
    assert torch.equal(mask.sum(-1), counts[0].long())
    return mask


def replay(qkv, order, inverse, ratio, layer, *, return_scores=False):
    order_function = executor._route_sm89_probability
    lower_function = executor.sm89_h3_materialize_route
    traced = {}

    def intercept(*args, **kwargs):
        assert "logical" not in traced
        if return_scores:
            traced["scores"] = args[0][0]
        route = order_function(*args, **kwargs)
        traced["logical"] = route
        return route

    def intercept_lower(*args, **kwargs):
        assert "native" not in traced
        assert kwargs["prefix_blocks"] == 0 and kwargs["query_block"] == BLOCK
        result = lower_function(*args, **kwargs)
        traced["native"] = result
        return result

    executor._route_sm89_probability = intercept
    executor.sm89_h3_materialize_route = intercept_lower
    tokens = qkv.size(0)
    layout = VisualLayout(video_shape=(1, 1, tokens))
    rescue = .25 if ratio == .5 else 0.
    try:
        operands = [x.index_select(0, order).unsqueeze(0) for x in qkv.unbind(1)]
        output = anemoi_attention(
            *operands, layout=layout, layer=layer,
            sparse_config=SparseConfig(sparsity_ratio=ratio),
            quant_config=QuantConfig(int8_ratio=1-rescue, fp16_ratio=rescue),
        ).squeeze(0).index_select(0, inverse)
    finally:
        executor._route_sm89_probability = order_function
        executor.sm89_h3_materialize_route = lower_function
    route = traced["logical"]
    ids, int8, fp16 = traced["native"]
    blocks = (tokens + BLOCK - 1) // BLOCK
    assert not route.nvfp4_counts.any()
    logical = route_mask(route.block_ids, route.fp8_counts + route.fp16_counts, blocks)
    mask = route_mask(ids, int8 + fp16, blocks)
    assert torch.equal(logical, mask)
    assert torch.equal(int8, route.fp8_counts) and torch.equal(fp16, route.fp16_counts)
    assert torch.all(mask.sum((-1, -2)) == route.fp8_blocks_per_head + route.fp16_blocks_per_head)
    packed = executor.materialize_ragged_2d_layout(
        qkv.device, frames=1, height=1, width=tokens, logical_block=BLOCK, enable_anchors=False,
    )
    token_blocks = packed.inverse[inverse] // BLOCK
    assert torch.equal(token_blocks.bincount(minlength=blocks), packed.counts.long())
    result = {"mask": mask, "block": token_blocks, "mixed": output.permute(1, 0, 2).float()}
    if return_scores:
        result["draft_scores"] = traced["scores"]
    return result


def diagnose_snapshot(qkv, order, inverse, layer, *, alternate="morton", ratios=(.5, .8), coords=None):
    tokens, _, heads, dim = qkv.shape
    identity = torch.arange(tokens, device=qkv.device)
    layouts = {"native": (identity, identity), alternate: (order, inverse)}
    variants = {(name, ratio): replay(qkv, *perm, ratio, layer)
                for name, perm in layouts.items() for ratio in ratios}
    q, k, v = [x.permute(1, 0, 2).float().contiguous() for x in qkv.unbind(1)]
    scale = dim ** -0.5
    # Independent small control for the permutation and dense reference.
    dense_check = ((q[:1, :16] @ k[:1].transpose(-1, -2)) * scale).softmax(-1) @ v[:1]
    sorted_check = ((q[:1, :16] @ k[:1, order].transpose(-1, -2)) * scale).softmax(-1) @ v[:1, order]
    torch.testing.assert_close(dense_check, sorted_check, atol=1e-5, rtol=1e-4)

    coordinates = torch.arange(heads, device=qkv.device)[:, None, None]
    for entry in variants.values():
        entry["mass"] = []
        entry["error_sums"] = torch.zeros(4, device=qkv.device, dtype=torch.float64)
        if coords is not None:
            entry["retained_near_far"] = torch.zeros(2, device=qkv.device, dtype=torch.float64)
    dense_l2 = torch.zeros((), device=qkv.device, dtype=torch.float64)
    dense_near_far = torch.zeros(2, device=qkv.device, dtype=torch.float64)

    for left in range(0, tokens, 256):
        segment = slice(left, min(left + 256, tokens))
        logits = (q[:, segment] @ k.transpose(-1, -2)) * scale
        probabilities = logits.softmax(-1)
        dense = probabilities @ v
        dense_l2 += dense.square().sum(dtype=torch.float64)
        if coords is not None:
            near = torch.ones((dense.size(1), tokens), dtype=torch.bool, device=qkv.device)
            far = torch.zeros_like(near)
            for axis in range(3):
                delta = (coords[segment, axis, None] - coords[None, :, axis]).abs()
                near &= delta <= 1
                far |= delta >= 8
            dense_near_far += torch.stack(((probabilities * near).sum(dtype=torch.float64),
                                           (probabilities * far).sum(dtype=torch.float64)))
        for entry in variants.values():
            block = entry["block"]
            selected = entry["mask"][coordinates, block[segment, None], block[None, :]]
            kept = probabilities * selected
            mass = kept.sum(-1)
            entry["mass"].append(mass)
            if coords is not None:
                entry["retained_near_far"] += torch.stack(((kept * near).sum(dtype=torch.float64),
                                                          (kept * far).sum(dtype=torch.float64)))
            nonempty = selected.any(-1, keepdim=True)
            masked_logits = logits.masked_fill(~selected, -torch.inf)
            # Normalize on retained logits directly. The dense softmax can underflow
            # all retained entries if the route drops a dominant high-logit key.
            masked_logits.masked_fill_(~nonempty, 0.)
            masked = (masked_logits.softmax(-1) * nonempty) @ v
            route_error = masked - dense
            numeric_error = entry["mixed"][:, segment] - masked
            total_error = entry["mixed"][:, segment] - dense
            entry["error_sums"] += torch.stack((
                route_error.square().sum(dtype=torch.float64),
                numeric_error.square().sum(dtype=torch.float64),
                total_error.square().sum(dtype=torch.float64),
                (2 * route_error * numeric_error).sum(dtype=torch.float64),
            ))

    reference_power = dense_l2.item() / (tokens * heads * dim)
    assert reference_power > 0
    rows = []
    for (name, ratio), entry in variants.items():
        mass = torch.cat(entry["mass"], dim=-1)
        nonempty = entry["mask"].any(-1)[:, entry["block"]]
        assert not (mass[~nonempty] != 0).any()
        route, numeric, total, interaction = (entry["error_sums"] / (tokens * heads * dim)).tolist()
        assert abs(route + numeric + interaction - total) < 1e-5 * max(total, 1e-8)
        extra = {}
        if coords is not None:
            assert torch.all(dense_near_far > 0)
            retention = (entry["retained_near_far"] / dense_near_far).tolist()
            extra = {"near_dense_mass_recall": retention[0], "far_dense_mass_recall": retention[1]}
        rows.append({
            "grouping": name, "sparsity_pct": int(ratio * 100),
            "retained_dense_mass": mass.mean().item(), "mass_p05": torch.quantile(mass.flatten(), .05).item(),
            "empty_queries": (~nonempty).float().mean().item(), "dense_power": reference_power,
            "zero_mass_nonempty_queries": ((mass == 0) & nonempty).float().mean().item(),
            "mask_mse": route, "numeric_mse": numeric, "mixed_mse": total, "interaction": interaction, **extra,
        })
    return rows


def packed_locality(coords, order):
    layout = executor.materialize_ragged_2d_layout(
        coords.device, frames=1, height=1, width=len(coords), logical_block=BLOCK, enable_anchors=False,
    )
    indices = layout.indices[layout.slot_valid]
    counts = layout.counts.tolist()
    extents = {}
    for name, xyz in (("native", coords), ("morton", coords[order])):
        blocks = xyz[indices].float().cpu().split(counts)
        extents[name] = sum((block.amax(0) - block.amin(0)).amax().item()
                            for block in blocks) / len(counts)
    return {
        "mean_block_longest_extent_voxels": extents,
        "min_tokens": min(counts), "max_tokens": max(counts), "blocks": len(counts),
    }


@torch.inference_mode()
def run(args):
    assert torch.cuda.get_device_capability() == (8, 9)
    torch.set_float32_matmul_precision("highest")
    stage = args.stage
    resolution = {"lr": 512, "hr": 1024}[stage]
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"][f"shape_slat_flow_model_{resolution}"])).eval().cuda()
    result = []
    for sample in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, stage, args.coords / sample / "sdpa", args.conditions / sample)
        order, inverse = [perm.to(noise.coords.device) for perm in morton_permutation(noise.coords[:, 1:].cpu())]
        print("ROUTE_CASE", sample, stage, len(noise.coords), flush=True)
        locality = packed_locality(noise.coords[:, 1:], order)
        print("ROUTE_PACKING", sample, stage, json.dumps(locality), flush=True)
        inputs = capture_qkv(model, sampler, noise, cond, neg, sample_cfg["params"], args.calls)
        for call in sorted(inputs):
            forward, layer = divmod(call, 30)
            metrics = diagnose_snapshot(inputs.pop(call), order, inverse, layer)
            for row in metrics:
                record = {"sample": sample, "stage": stage, "tokens": len(order),
                          "call": call, "forward": forward, "layer": layer, "packed_layout": locality, **row}
                result.append(record)
                print("ROUTE_METRIC", json.dumps(record, allow_nan=False), flush=True)
        del noise, cond, neg
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    print("ROUTE_ANALYSIS_DONE", stage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--stage", choices=("lr", "hr"), required=True)
    parser.add_argument("--calls", type=int, nargs="+", default=QKV_CALLS)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
