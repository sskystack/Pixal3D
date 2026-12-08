"""Compare DraftMap ranking with dense attention mass under identical tile budgets."""
import argparse
import json
from pathlib import Path

import torch
from anemoi.layers.attention.mpa import executor

from analyze_morton import BLOCK, QKV_CALLS, capture_qkv, replay
from bench import models, samplers, stage_input
from run_neighbor import build_layout


def tile_scores(q, k, layouts):
    tokens = q.size(1)
    blocks = (tokens + BLOCK - 1) // BLOCK
    heads = q.size(0)
    scores = {name: torch.zeros(heads, blocks, blocks, device=q.device) for name in layouts}
    scale = q.size(-1)**-.5
    qk = k.transpose(-1, -2)
    for i in range(0, tokens, 192):
        part = slice(i, min(i + 192, tokens))
        probs = ((q[:, part] @ qk) * scale).softmax(-1)
        for name, (pack_indices, valid, token_blocks) in layouts.items():
            packed = probs.index_select(2, pack_indices)
            packed.masked_fill_(~valid, 0)
            key_mass = packed.reshape(heads, probs.size(1), blocks, BLOCK).sum(-1)
            scores[name].index_add_(1, token_blocks[part], key_mass)
    return scores


def masks_by_score(scores, draft):
    heads, blocks, _ = draft.shape
    head_budget = draft.sum((-1, -2))
    assert torch.all(head_budget == head_budget[0])
    selected = scores.flatten(1).topk(int(head_budget[0]), dim=-1).indices
    global_mask = torch.zeros_like(draft).flatten(1).scatter_(-1, selected, True).view_as(draft)
    row_budget = draft.sum(-1, keepdim=True)
    row_rank = scores.argsort(dim=-1, descending=True, stable=True)
    slots = torch.arange(blocks, device=draft.device)
    per_row = torch.zeros_like(draft).scatter_(-1, row_rank, (slots < row_budget).expand_as(draft))
    assert torch.equal(per_row.sum(-1, keepdim=True), row_budget)
    for mask in (global_mask, per_row):
        assert torch.equal(mask.sum((-1, -2)), head_budget)
        assert torch.all((scores * mask).sum((-1, -2)) + 0.01 >= (scores * draft).sum((-1, -2)))
    return {"draftmap": draft, "dense_global": global_mask, "dense_same_rows": per_row}


def evaluate(qkv, order, layouts, layer):
    q, k, v = [x.permute(1, 0, 2).float().contiguous() for x in qkv.unbind(1)]
    heads, tokens, dim = q.shape
    identity = torch.arange(tokens, device=q.device)
    own = {"native": identity, "neighbor": order}
    prepared = {
        name: (p.indices, p.slot_valid, p.inverse // BLOCK)
        for name, p in layouts.items()
    }
    scores = tile_scores(q, k, prepared)
    masks = {}
    for name, permutation in own.items():
        result = replay(qkv, permutation, permutation.argsort(), .5, layer)
        assert torch.equal(result["block"], prepared[name][2])
        masks[name] = masks_by_score(scores[name], result["mask"])
    errors = {(name, policy): torch.zeros((), device=q.device, dtype=torch.float64)
              for name in masks for policy in masks[name]}
    power = torch.zeros((), device=q.device, dtype=torch.float64)
    head = torch.arange(heads, device=q.device)[:, None, None]
    for i in range(0, tokens, 192):
        part = slice(i, min(i + 192, tokens))
        logits = (q[:, part] @ k.transpose(-1, -2)) * dim**-.5
        dense = logits.softmax(-1) @ v
        power += dense.square().sum(dtype=torch.float64)
        for name, policies in masks.items():
            ids = prepared[name][2]
            for policy, mask in policies.items():
                keep = mask[head, ids[part, None], ids[None, :]]
                active = keep.any(-1, keepdim=True)
                scores_masked = logits.masked_fill(~keep, -torch.inf).masked_fill_(~active, 0)
                sparse = (scores_masked.softmax(-1) * active) @ v
                errors[name, policy] += (sparse - dense).square().sum(dtype=torch.float64)
    result = []
    for (name, policy), error in errors.items():
        mask = masks[name][policy]
        ids = prepared[name][2]
        result.append({
            "layout": name, "policy": policy,
            "kept_tiles_per_head": int(mask[0].sum()), "tokens": tokens,
            "mask_relative_mse": (error / power).item(),
            "retained_dense_mass": (scores[name] * mask).sum().item() / (heads * tokens),
            "empty_query_head_fraction": (~mask.any(-1)[:, ids]).float().mean().item(),
        })
    return result


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    results = []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords), logical_block=64, enable_anchors=False,
        )
        candidate, _ = build_layout(noise.coords, native)
        order = candidate.indices[candidate.slot_valid]
        print("DENSE_ROUTING_CASE", name, flush=True)
        qkv = capture_qkv(model, sampler, noise, cond, neg, sample_cfg["params"], QKV_CALLS)
        for call in QKV_CALLS:
            forward, layer = divmod(call, 30)
            for metrics in evaluate(qkv.pop(call), order, {"native": native, "neighbor": candidate}, layer):
                row = {"sample": name, "call": call, "forward": forward, "layer": layer, **metrics}
                results.append(row)
                print("DENSE_ROUTING_METRIC", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("DENSE_ROUTING_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for flag in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + flag, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
