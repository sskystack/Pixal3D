"""Compare actual selected K tokens with the dense top K for every HR query and head."""
import argparse
import json
from pathlib import Path

import torch
from anemoi.layers.attention.mpa import executor

from analyze_morton import BLOCK, QKV_CALLS, capture_qkv, replay
from bench import models, samplers, stage_input
from compare_dense_routing import masks_by_score
from run_dense_hr import dense_tile_mass
from run_neighbor import build_layout


POLICIES = ("draftmap", "dense_same_rows")
METRICS = (
    "budget_overlap", "retained_mass", "top_budget_mass", "top_budget_overlap_mass",
    "top1_kept", "top32_kept", "top32_mass", "top32_kept_mass",
)


def example_record(qid, head_id, points, blocks, order, weights, selected, budgets, miss, call, sample):
    keys = []
    for j, (key, weight) in enumerate(zip(order.tolist(), weights.tolist())):
        keys.append({
            "rank": j + 1, "token": key, "xyz": points[key].tolist(), "k_block": int(blocks[key]),
            "dense_weight": weight,
            **{p + "_kept": bool(selected[p][j]) for p in POLICIES},
        })
    return {
        "sample": sample, "call": call, "head": head_id, "q_token": qid, "q_xyz": points[qid].tolist(),
        "q_block": int(blocks[qid]), "draftmap_missed_top32_mass": miss,
        "key_budget": {p: int(budgets[p]) for p in POLICIES}, "dense_top_keys": keys,
    }


def inspect(qkv, xyz, packed, sample, call):
    tokens, _, heads, dim = qkv.shape
    order = packed.indices[packed.slot_valid]
    q, k, _ = [t.unsqueeze(0).contiguous() for t in qkv.unbind(1)]
    _, layer = divmod(call, 30)
    actual = replay(qkv, order, order.argsort(), .5, layer)
    blocks = actual["block"]
    assert torch.equal(blocks, packed.inverse // BLOCK)
    scores = dense_tile_mass(q, k, packed)
    choices = masks_by_score(scores, actual["mask"])
    choices = {name: choices[name] for name in POLICIES}
    qf, kf = [t[0].transpose(0, 1).float().contiguous() for t in (q, k)]

    means = {p: torch.zeros((len(METRICS), heads), device=q.device, dtype=torch.float64) for p in POLICIES}
    distance_sums = torch.zeros(3, device=q.device, dtype=torch.float64)
    distance_kept = {p: torch.zeros_like(distance_sums) for p in POLICIES}
    row_head = torch.arange(heads, device=q.device)[:, None, None]
    ranks = torch.arange(tokens, device=q.device)
    best, best_miss = None, -1.
    points, block_cpu = xyz.cpu(), blocks.cpu()

    for left in range(0, tokens, 128):
        part = slice(left, min(left + 128, tokens))
        logits = (qf[:, part] @ kf.transpose(-1, -2)) * dim**-.5
        weights = logits.softmax(-1)
        dense_order = logits.argsort(dim=-1, descending=True, stable=True)
        ranked_weights = weights.gather(-1, dense_order)
        first = dense_order[..., :32]
        first_weights = ranked_weights[..., :32]
        delta = (xyz[first] - xyz[None, part, None, :]).abs().amax(-1)
        distance_bins = (delta <= 1, (delta >= 2) & (delta < 8), delta >= 8)
        distance_sums += torch.stack([(first_weights * band).sum(dtype=torch.float64) for band in distance_bins])
        first_kept, count = {}, {}
        for policy in POLICIES:
            mask = choices[policy]
            keep = mask[row_head, blocks[part, None], blocks[None, :]]
            selected = keep.gather(-1, dense_order)
            count[policy] = keep.sum(-1)
            assert count[policy].amin().item() > 0
            within = ranks < count[policy].unsqueeze(-1)
            first_kept[policy] = selected[..., :32]
            stats = (
                (selected & within).sum(-1) / count[policy],
                (weights * keep).sum(-1),
                (ranked_weights * within).sum(-1),
                (ranked_weights * (within & selected)).sum(-1),
                selected[..., 0].float(),
                first_kept[policy].float().mean(-1),
                first_weights.sum(-1),
                (first_weights * first_kept[policy]).sum(-1),
            )
            means[policy] += torch.stack([item.sum(-1, dtype=torch.float64) for item in stats])
            distance_kept[policy] += torch.stack([
                (first_weights * first_kept[policy] * band).sum(dtype=torch.float64) for band in distance_bins
            ])

        # Prefer illustrative queries where dense block ranking rescues most of a strong missed signal.
        rescue = (first_weights * (~first_kept["draftmap"] & first_kept["dense_same_rows"])).sum(-1)
        value, index = rescue.flatten().max(0)
        if value.item() > best_miss:
            best_miss = value.item()
            h, i = divmod(index.item(), rescue.size(1))
            best = example_record(
                left + i, h, points, block_cpu, first[h, i, :12], first_weights[h, i, :12],
                {p: first_kept[p][h, i, :12] for p in POLICIES},
                {p: count[p][h, i] for p in POLICIES},
                (first_weights[h, i] * ~first_kept["draftmap"][h, i]).sum().item(), call, sample,
            ) | {"top32_rescued_dense_weight": best_miss}

    rows = []
    for policy in POLICIES:
        averaged = (means[policy].mean(-1) / tokens).tolist()
        record = dict(zip(METRICS, averaged))
        assert record["retained_mass"] <= record["top_budget_mass"] + 1e-6
        record.update({
            "sample": sample, "call": call, "layer": layer, "policy": policy, "tokens": tokens, "heads": heads,
            "missed_top_budget_mass": record["top_budget_mass"] - record["top_budget_overlap_mass"],
            "selected_outside_top_budget_mass": record["retained_mass"] - record["top_budget_overlap_mass"],
            "top32_mass_recall": record["top32_kept_mass"] / record["top32_mass"],
            "top32_mass_recall_by_distance": (distance_kept[policy] / distance_sums).tolist(),
            "top1_kept_by_head": (means[policy][METRICS.index("top1_kept")] / tokens).tolist(),
        })
        rows.append(record)
    return rows, best


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    all_rows, examples = [], []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords), logical_block=BLOCK, enable_anchors=False,
        )
        packed, _ = build_layout(noise.coords, native)
        print("NEIGHBOR_KEYS_CASE", name, flush=True)
        features = capture_qkv(model, sampler, noise, cond, neg, sampler_cfg["params"], QKV_CALLS)
        for call in QKV_CALLS:
            rows, example = inspect(features.pop(call), noise.coords[:, 1:], packed, name, call)
            all_rows.extend(rows)
            examples.append(example)
            for row in rows:
                print("NEIGHBOR_KEYS_METRIC", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps({"rows": all_rows, "examples": examples}, indent=2, allow_nan=False) + "\n")
    print("NEIGHBOR_KEYS_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
