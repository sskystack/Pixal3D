"""Separate block granularity, route ranking, and diagonal protection."""
import argparse
import json
from pathlib import Path

import torch
from anemoi.layers.attention.mpa import executor

from analyze_morton import BLOCK, QKV_CALLS, capture_qkv, replay
from bench import models, samplers, stage_input
from run_dense_hr import dense_tile_mass
from run_neighbor import build_layout


SETUPS = (("native", 50), ("neighbor", 25), ("neighbor", 50), ("neighbor", 80))


def rank_rows(scores, count):
    index = scores.argsort(dim=-1, descending=True, stable=True)
    return torch.zeros_like(scores, dtype=torch.bool).scatter_(
        -1, index, torch.arange(scores.size(-1), device=scores.device) < count.unsqueeze(-1),
    )


def protect_diagonal(mask, scores):
    result = mask.clone()
    heads, queries = (mask.any(-1) & ~mask.diagonal(dim1=-2, dim2=-1)).nonzero(as_tuple=True)
    worst = scores.masked_fill(~mask, torch.inf).argmin(-1)
    result[heads, queries, worst[heads, queries]] = False
    result[heads, queries, queries] = True
    assert torch.equal(result.sum(-1), mask.sum(-1))
    return result


def inspect(qkv, layouts, layer):
    tokens, _, heads, dim = qkv.shape
    q, k, v = [t.transpose(0, 1).float().contiguous() for t in qkv.unbind(1)]
    order = {name: layout.indices[layout.slot_valid] for name, layout in layouts.items()}
    mass = {name: dense_tile_mass(qkv[:, 0].unsqueeze(0).contiguous(),
                                 qkv[:, 1].unsqueeze(0).contiguous(), layout)
            for name, layout in layouts.items()}
    cases = {}
    for name, ratio in SETUPS:
        layout = layouts[name]
        actual = replay(qkv, order[name], order[name].argsort(), ratio / 100, layer, return_scores=True)
        ids = actual["block"]
        assert torch.equal(ids, layout.inverse // BLOCK)
        draft = actual["mask"]
        quota = draft.sum(-1)
        k_budget = (draft * layout.counts).sum(-1)
        case = {
            "layout": layout, "ids": ids, "quota": quota, "budget": k_budget,
            "masks": {"draftmap": draft, "dense_mass": rank_rows(mass[name], quota)},
            "counts": torch.zeros_like(mass[name]), "per_q_bound": 0.,
            "budget_sum": k_budget[:, ids].sum().item(),
        }
        if (name, ratio) == ("neighbor", 50):
            case["masks"]["diagonal"] = protect_diagonal(draft, actual["draft_scores"])
        cases[name, ratio] = case

    def pieces():
        for left in range(0, tokens, 192):
            segment = slice(left, min(left + 192, tokens))
            logits = (q[:, segment] @ k.transpose(-1, -2)) * dim**-.5
            rank = logits.argsort(dim=-1, descending=True, stable=True)
            yield segment, logits, rank

    slots = torch.arange(tokens, device=q.device)
    for segment, logits, rank in pieces():
        for case in cases.values():
            ids, counts, layout = case["ids"], case["counts"], case["layout"]
            target_in_rank_order = slots < case["budget"][:, ids[segment], None]
            target = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, rank, target_in_rank_order)
            hits = target.index_select(2, layout.indices) & layout.slot_valid
            hits = hits.view(heads, logits.size(1), -1, BLOCK).sum(-1, dtype=torch.int32)
            counts.index_add_(1, ids[segment], hits.float())
            ranked = hits.sort(dim=-1, descending=True).values
            eligible = torch.arange(ranked.size(-1), device=q.device) < case["quota"][:, ids[segment], None]
            case["per_q_bound"] += (ranked * eligible).sum().item()

    totals = {}
    for key, case in cases.items():
        case["masks"]["overlap_best"] = rank_rows(case["counts"], case["quota"])
        for name, mask in case["masks"].items():
            assert torch.equal(mask.sum(-1), case["quota"])
            totals[key, name] = torch.zeros(7, dtype=torch.float64, device=q.device)
    power = torch.zeros((), dtype=torch.float64, device=q.device)
    head = torch.arange(heads, device=q.device)[:, None, None]
    for segment, logits, rank in pieces():
        p = logits.softmax(-1)
        dense = p @ v
        top32 = p.gather(-1, rank[..., :32])
        power += dense.square().sum(dtype=torch.float64)
        for key, case in cases.items():
            ids = case["ids"]
            target = slots < case["budget"][:, ids[segment], None]
            for name, mask in case["masks"].items():
                keep = mask[head, ids[segment, None], ids[None, :]]
                in_rank = keep.gather(-1, rank)
                active = target[..., 0]
                overlap = (in_rank & target).sum(-1) / case["budget"][:, ids[segment]].clamp_min(1)
                top32_retained = top32 * in_rank[..., :32]
                mse = power.new_zeros(())
                if key == ("neighbor", 50):
                    masked = logits.masked_fill(~keep, -torch.inf)
                    kept_row = keep.any(-1, keepdim=True)
                    masked.masked_fill_(~kept_row, 0)
                    sparse = (masked.softmax(-1) * kept_row) @ v
                    mse = (sparse - dense).square().sum(dtype=torch.float64)
                totals[key, name] += torch.stack((
                    overlap.sum(dtype=torch.float64), active.sum(dtype=torch.float64),
                    (p * keep).sum(dtype=torch.float64), in_rank[..., 0].sum(dtype=torch.float64),
                    top32_retained.sum(dtype=torch.float64), top32.sum(dtype=torch.float64), mse,
                ))

    results = []
    for (key, policy), total in totals.items():
        name, ratio = key
        case = cases[key]
        overlap, active, kept, top1, top32, reference, mse = total.tolist()
        hits = (case["counts"] * case["masks"][policy]).sum().item()
        results.append({
            "layout": name, "skip_pct": ratio, "policy": policy, "layer": layer,
            "query_mean_topk_overlap": overlap / active,
            "token_budget_weighted_overlap": hits / case["budget_sum"],
            "per_query_block_count_overlap_bound": case["per_q_bound"] / case["budget_sum"],
            "dense_mass_retained": kept / (tokens * heads), "top1_recalled": top1 / (tokens * heads),
            "top32_mass_recalled": top32 / reference,
            "empty_query_fraction": 1 - active / (tokens * heads),
            "output_relative_mse": mse / power.item() if key == ("neighbor", 50) else None,
        })
    return results


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sample_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sample_cfg["name"])(**sample_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    rows = []
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        native = executor.materialize_ragged_2d_layout(
            noise.coords.device, frames=1, height=1, width=len(noise.coords), logical_block=BLOCK, enable_anchors=False,
        )
        neighbor, _ = build_layout(noise.coords, native)
        print("KEY_BUDGET_CASE", name, flush=True)
        captured = capture_qkv(model, sampler, noise, cond, neg, sample_cfg["params"], QKV_CALLS)
        for call in QKV_CALLS:
            for result in inspect(captured.pop(call), {"native": native, "neighbor": neighbor}, call % 30):
                row = {"sample": name, "call": call, **result}
                rows.append(row)
                print("KEY_BUDGET_METRIC", json.dumps(row, allow_nan=False), flush=True)
    args.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    print("KEY_BUDGET_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
