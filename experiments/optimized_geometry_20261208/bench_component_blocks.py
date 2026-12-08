"""Compare same-size HR layouts under identical complete denoising inputs."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor

from analyze_component_blocks import audit, components, describe, voxel_neighbors
from bench import models, samplers, stage_input
from run_neighbor import build_layout


def repack(native, order):
    permutation = torch.from_numpy(order).to(native.indices.device)
    indices = permutation[native.indices].masked_fill(~native.slot_valid, 0)
    inverse = torch.empty_like(native.inverse)
    slots = torch.arange(len(indices), device=indices.device)
    inverse[indices[native.slot_valid]] = slots[native.slot_valid]
    assert torch.equal(indices[inverse], torch.arange(len(order), device=indices.device))
    return replace(native, indices=indices, inverse=inverse)


def split_layouts(native, original_order, counts, adjacency):
    """Match every tile's size while controlling which fragments stay together."""
    isolated, mixed = [], []
    for block in np.split(original_order, np.cumsum(counts)[:-1]):
        parts = components(block, adjacency)
        connected = [[int(u) for u in block if u in part] for part in parts]
        isolated.extend(connected)
        if len(connected) == 1:
            mixed.extend(connected)
            continue
        # Move each small fragment to the head before splitting by the same sizes.
        rotated = [u for group in [*connected[1:], connected[0]] for u in group]
        mixed.extend(np.split(rotated, np.cumsum([len(group) for group in connected])[:-1]))

    def pack(groups):
        assert sorted(u for group in groups for u in group) == list(range(len(original_order)))
        capacity = native.logical_block
        device = native.indices.device
        group_counts = torch.tensor(list(map(len, groups)), dtype=native.counts.dtype, device=device)
        valid = torch.arange(capacity, device=device)[None, :] < group_counts[:, None]
        flat = torch.tensor([u for group in groups for u in group], dtype=native.indices.dtype, device=device)
        indices = torch.zeros_like(valid, dtype=native.indices.dtype)
        indices[valid] = flat
        order = torch.argsort(flat)
        inverse = torch.nonzero(valid.flatten(), as_tuple=True)[0][order]
        assert torch.equal(indices.flatten()[inverse], torch.arange(len(original_order), device=device))
        return replace(native, indices=indices.flatten(), slot_valid=valid.flatten(), counts=group_counts,
                       inverse=inverse, blocks_per_frame=len(groups))

    assert list(map(len, isolated)) == list(map(len, mixed))
    stats = {"split_connected": describe(isolated, adjacency), "split_mixed": describe(mixed, adjacency)}
    assert stats["split_connected"]["disconnected_blocks"] == 0
    return {"split_mixed": pack(mixed), "split_connected": pack(isolated)}, stats


@torch.inference_mode()
def run(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    sampler_cfg = cfg["shape_slat_sampler"]
    sampler = getattr(samplers, sampler_cfg["name"])(**sampler_cfg["args"])
    model = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    budget = SparseConfig(sparsity_ratio=.5)
    precision = QuantConfig(int8_ratio=.75, fp16_ratio=.25)
    materialize = executor.materialize_ragged_2d_layout
    results = {}
    for name in args.samples:
        torch.manual_seed(42)
        noise, cond, neg = stage_input(model, "hr", args.coords / name / "sdpa", args.conditions / name)
        coord_count = len(noise.coords)
        native = materialize(noise.coords.device, frames=1, height=1, width=coord_count,
                             logical_block=64, enable_anchors=False)
        counts = native.counts.tolist()
        native_blocks = native.indices.view(-1, 64).cpu().numpy()
        coords = noise.coords[:, 1:].cpu().numpy()
        stats, original_order, repaired_order = audit(coords, counts,
                                                       [row[:n] for row, n in zip(native_blocks, counts)])
        neighbor, _ = build_layout(noise.coords, native)
        assert torch.equal(neighbor.indices, repack(native, original_order).indices)
        repaired = repack(native, repaired_order)
        assert torch.equal(neighbor.counts, repaired.counts)
        _, adjacency = voxel_neighbors(coords)
        minor = []
        offset = 0
        for count in counts:
            for part in components(original_order[offset:offset + count], adjacency)[1:]:
                minor.extend(part)
            offset += count
        minor_mask = torch.zeros(coord_count, device=noise.coords.device, dtype=torch.bool)
        minor_mask[minor] = True
        stats["changed_block_memberships"] = int((neighbor.inverse // 64 != repaired.inverse // 64).sum())
        rng = torch.get_rng_state(), torch.cuda.get_rng_state()
        layouts = {"sdpa": native, "original": native, "neighbor": neighbor, "repaired": repaired}
        if args.split_probe:
            split, split_stats = split_layouts(native, original_order, counts, adjacency)
            stats.update(split_stats)
            layouts = {"sdpa": native, **split}
        print("LAYOUT", name, json.dumps(stats, allow_nan=False), flush=True)
        metrics = {}
        for mode, layout in layouts.items():
            torch.set_rng_state(rng[0])
            torch.cuda.set_rng_state(rng[1])
            for layer, block in enumerate(model.blocks):
                block.self_attn.draft_attention2_options = None if mode == "sdpa" else {
                    "backend": "anemoi", "layer": layer, "sparse_config": budget, "quant_config": precision,
                }
            calls = 0
            def cached(device, *, frames, height, width, logical_block, enable_anchors):
                nonlocal calls
                assert (frames, height, width, logical_block, enable_anchors) == (1, 1, coord_count, 64, False)
                calls += 1
                return layout

            torch.cuda.synchronize()
            start = time.perf_counter()
            with patch.object(executor, "materialize_ragged_2d_layout", cached):
                result = sampler.sample(model, noise, cond=cond, neg_cond=neg,
                                        verbose=False, **sampler_cfg["params"])
            torch.cuda.synchronize()
            assert len(result.pred_x_t) == 12 and torch.equal(result.samples.coords, noise.coords)
            assert calls == (0 if mode == "sdpa" else 630)
            actual = result.samples.feats.float()
            assert torch.isfinite(actual).all()
            if mode == "sdpa":
                reference = actual
            per_token = (reference - actual).square().mean(dim=-1)
            mse = per_token.mean().item()
            row = {
                "mse": mse,
                "rmse": mse ** .5,
                "relative_rmse": mse ** .5 / reference.square().mean().sqrt().item(),
                "mse_fragment_tokens": per_token[minor_mask].mean().item() if minor else None,
                "mse_other_tokens": per_token[~minor_mask].mean().item(),
                "sampler_s": time.perf_counter() - start,
            }
            print("METRIC", name, mode, json.dumps(row, allow_nan=False), flush=True)
            metrics[mode] = row
        results[name] = {"layout": stats, "metrics": metrics}
        args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print("COMPONENT_BENCH_DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "coords", "conditions", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--split-probe", action="store_true")
    parser.add_argument("samples", nargs="+")
    run(parser.parse_args())
