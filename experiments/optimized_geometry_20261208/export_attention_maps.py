"""Capture real HR Q/K/V and place dense weights and native skip masks on voxel coordinates."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from anemoi.layers.attention.mpa import executor

from analyze_morton import BLOCK, QKV_CALLS, capture_qkv, replay
from bench import models, samplers, stage_input
from run_neighbor import build_layout


def examine(qkv, qids, orig, neighbor):
    q, k, v = [x.transpose(0, 1).float().contiguous() for x in qkv.unbind(1)]
    heads, tokens, dim = q.shape
    head = torch.arange(heads, device=q.device)[:, None, None]
    kt = k.transpose(-1, -2)
    logits = (q[:, qids] @ kt) * dim**-.5
    weights = logits.softmax(-1)
    views = []
    for layout in (orig, neighbor):
        block = layout["block"]
        keep = layout["mask"][head, block[qids, None], block[None, :]]
        views.append(keep)

    # Evaluate all queries for region summaries. Compute output error before and after mixed precision.
    metrics = torch.empty((2, 4, tokens), device=q.device)
    dense_energy = torch.empty(tokens, device=q.device)
    for left in range(0, tokens, 128):
        part = slice(left, min(left + 128, tokens))
        logits = (q[:, part] @ kt) * dim**-.5
        p = logits.softmax(-1)
        dense = p @ v
        dense_energy[part] = dense.square().mean((0, 2))
        for i, layout in enumerate((orig, neighbor)):
            b = layout["block"]
            mask = layout["mask"]
            selected = mask[head, b[part, None], b[None, :]]
            nonempty = selected.any(-1, keepdim=True)
            sparse_logits = logits.masked_fill(~selected, -torch.inf).masked_fill(~nonempty, 0)
            fp32 = (sparse_logits.softmax(-1) * nonempty) @ v
            metrics[i, 0, part] = (p * ~selected).sum(-1).mean(0)
            metrics[i, 1, part] = (~mask.diagonal(dim1=-2, dim2=-1)[:, b[part]]).float().mean(0)
            metrics[i, 2, part] = (fp32 - dense).square().mean((0, 2))
            metrics[i, 3, part] = (layout["mixed"][:, part] - fp32).square().mean((0, 2))
    return weights, torch.stack(views), metrics, dense_energy


def check_layer0(qkv, coords, layouts):
    """Compare the head-side error after a same-budget own-block swap."""
    q, k, v = [item.transpose(0, 1).float().contiguous() for item in qkv.unbind(1)]
    heads = torch.arange(len(q), device=q.device)[:, None, None]
    groups = torch.stack((coords[:, 0] <= 18, coords[:, 0] >= 41)).float()
    errors = torch.zeros((2, 3, len(q), 2), device=q.device, dtype=torch.float64)
    energy = torch.zeros((len(q), 2), device=q.device, dtype=torch.float64)
    own_masks = []
    for row in layouts:
        # Replace the lowest-scoring retained block only when the own block was skipped.
        keep, score = row["mask"], row["draft_scores"]
        rescue = ~keep.diagonal(dim1=-2, dim2=-1) & keep.any(-1)
        evict = score.masked_fill(~keep, torch.inf).argmin(-1)
        fixed = keep.clone()
        h, b = rescue.nonzero(as_tuple=True)
        fixed[h, b, evict[h, b]] = False
        fixed[h, b, b] = True
        assert torch.equal(fixed.sum(-1), keep.sum(-1))
        own_masks.append(fixed)

    for left in range(0, q.size(1), 128):
        part = slice(left, min(left + 128, q.size(1)))
        logits = (q[:, part] @ k.transpose(-1, -2)) * q.size(-1)**-.5
        dense = logits.softmax(-1) @ v
        energy += dense.square().mean(-1).double() @ groups[:, part].T.double()
        for i, (layout, protected) in enumerate(zip(layouts, own_masks)):
            block = layout["block"]
            for j, mask in enumerate((layout["mask"], protected)):
                keep = mask[heads, block[part, None], block[None, :]]
                live = keep.any(-1, keepdim=True)
                restricted = logits.masked_fill(~keep, -torch.inf).masked_fill(~live, 0)
                output = (restricted.softmax(-1) * live) @ v
                errors[i, j] += (output - dense).square().mean(-1).double() @ groups[:, part].T.double()
            errors[i, 2] += (layout["mixed"][:, part] - dense).square().mean(-1).double() @ groups[:, part].T.double()
    return errors.cpu().numpy(), energy.cpu().numpy()


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise, cond, neg = stage_input(model, "hr", args.coords, args.conditions)
    coords = noise.coords[:, 1:]
    queries = json.loads(args.queries.read_text())
    ids = torch.tensor([row["token"] for row in queries], device=coords.device)
    assert coords[ids].tolist() == [row["xyz"] for row in queries]
    materialize = executor.materialize_ragged_2d_layout
    native = materialize(coords.device, frames=1, height=1, width=len(coords),
                         logical_block=BLOCK, enable_anchors=False)
    candidate, _ = build_layout(noise.coords, native)
    identity = torch.arange(len(coords), device=coords.device)
    order = candidate.indices[candidate.slot_valid]
    inverse = order.argsort()
    assert torch.equal(native.indices[native.slot_valid], identity)
    assert torch.equal(order[inverse], identity) and torch.equal(candidate.indices[candidate.inverse], identity)
    branches, checks, layer0_checks = [], [], []
    calls = (0, 300, 600) if args.audit_only else QKV_CALLS
    for call, qkv in capture_qkv(model, sampler, noise, cond, neg, sampler_cfg["params"], calls).items():
        layer = call % 30
        orig = replay(qkv, identity, identity, .5, layer, return_scores=args.audit_only)
        neighbor = replay(qkv, order, inverse, .5, layer, return_scores=args.audit_only)
        assert torch.equal(neighbor["block"], candidate.inverse // BLOCK)
        if args.audit_only:
            layer0_checks.append(check_layer0(qkv, coords, (orig, neighbor)))
            print("SPATIAL_DIAGONAL_CONTROL", call, flush=True)
            continue
        if call in (0, 314, 629):
            # Independently run the real production layout path without the explicit reorder.
            with patch.object(executor, "materialize_ragged_2d_layout", return_value=candidate):
                direct = anemoi_attention(
                    *(x.unsqueeze(0).contiguous() for x in qkv.unbind(1)),
                    layout=VisualLayout(video_shape=(1, 1, len(coords))), layer=layer,
                    sparse_config=SparseConfig(sparsity_ratio=.5),
                    quant_config=QuantConfig(int8_ratio=.75, fp16_ratio=.25),
                )[0].transpose(0, 1).float()
            assert torch.equal(direct, neighbor["mixed"]), call
            checks.append(call)
        arrays = tuple(x.cpu().numpy() for x in examine(qkv, ids, orig, neighbor))
        branches.append(arrays)
        print("ATTENTION_MAP", call, [a.shape for a in arrays], flush=True)
    if args.audit_only:
        error, energy = (np.stack(x) for x in zip(*layer0_checks))
        np.savez_compressed(args.output, calls=np.array(calls), error=error, energy=energy)
        print("SPATIAL_DIAGONAL_DONE", flush=True)
        return
    weights, kept, query, energy = (np.stack(x) for x in zip(*branches))
    np.savez_compressed(args.output, coords=coords.cpu().numpy(), calls=np.array(QKV_CALLS),
                        weights=weights, kept=kept, query_metrics=query, dense_energy=energy,
                        original_blocks=(native.inverse // BLOCK).cpu().numpy(),
                        neighbor_blocks=(candidate.inverse // BLOCK).cpu().numpy(),
                        ids=ids.cpu().numpy(), direct_verified_calls=np.array(checks))
    print("ATTENTION_MAP_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "queries", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--audit-only", action="store_true")
    run(parser.parse_args())
