"""Audit induced 26-neighbor components and make a same-size repair."""
import argparse
from collections import Counter
import json
from pathlib import Path
import runpy

import numpy as np

from neighbor_layout import neighbor_order, voxel_neighbors


def components(tokens, adjacency):
    remaining = set(tokens)
    parts = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        part, pending = {seed}, [seed]
        while pending:
            for adjacent in adjacency[pending.pop()]:
                if adjacent in remaining:
                    remaining.remove(adjacent)
                    part.add(adjacent)
                    pending.append(adjacent)
        parts.append(part)
    return sorted(parts, key=lambda part: (-len(part), min(part)))


def penalty(parts):
    return sum(map(len, parts[1:])), len(parts) - 1


def describe(blocks, adjacency):
    parts = [components(block, adjacency) for block in blocks]
    minor, extra = zip(*(penalty(part) for part in parts))
    owner = {token: i for i, block in enumerate(blocks) for token in block}
    internal = sum(owner[u] == owner[v] for u, row in enumerate(adjacency) for v in row)
    return {
        "blocks": len(blocks),
        "disconnected_blocks": sum(n > 0 for n in extra),
        "extra_components": sum(extra),
        "tokens_outside_largest_component": sum(minor),
        "minor_component_sizes": dict(sorted(Counter(len(c) for p in parts for c in p[1:]).items())),
        "in_block_neighbor_fraction": internal / max(1, sum(map(len, adjacency))),
    }


def repair(blocks, adjacency):
    """Exchange equally many tokens between neighboring blocks when connectivity improves."""
    groups = [set(b) for b in blocks]
    owner = {token: i for i, block in enumerate(groups) for token in block}
    swaps = 0
    for _ in range(8):
        before = swaps
        for source, members in enumerate(groups):
            initial_parts = components(members, adjacency)
            for token in sorted(set().union(*initial_parts[1:])):
                source_parts = components(members, adjacency)
                if token in source_parts[0]:
                    continue
                largest = source_parts[0]
                source_penalty = penalty(source_parts)
                targets = sorted({owner[n] for n in adjacency[token]} - {source})
                best = None
                for target in targets:
                    target_group = groups[target]
                    scores_before = tuple(map(sum, zip(source_penalty, penalty(components(target_group, adjacency)))))
                    # A replacement needs an edge to the source main component.
                    candidates = sorted({v for u in largest for v in adjacency[u] if owner[v] == target})
                    for partner in candidates:
                        if not any(owner[n] == target and n != partner for n in adjacency[token]):
                            continue
                        new_source = (members - {token}) | {partner}
                        new_target = (target_group - {partner}) | {token}
                        scores_after = tuple(map(sum, zip(penalty(components(new_source, adjacency)),
                                                          penalty(components(new_target, adjacency)))))
                        delta = tuple(a - b for a, b in zip(scores_after, scores_before))
                        if delta < (0, 0) and (best is None or delta < best[0]):
                            best = delta, target, partner
                if best is not None:
                    _, target, partner = best
                    members.remove(token)
                    members.add(partner)
                    groups[target].remove(partner)
                    groups[target].add(token)
                    owner[token], owner[partner] = target, source
                    swaps += 1
        if swaps == before:
            break
    assert list(map(len, groups)) == list(map(len, blocks))
    assert set().union(*groups) == set(range(len(adjacency)))
    # Retain the original order for untouched members and untouched blocks.
    order = [token for old, group in zip(blocks, groups)
             for token in [*(v for v in old if v in group), *sorted(group.difference(old))]]
    return np.array(order, dtype=np.int64), swaps


def audit(coords, counts, original):
    keys, adjacency = voxel_neighbors(coords)
    order, replay = neighbor_order(coords, counts)
    offsets = np.cumsum(counts)[:-1]
    blocks = np.split(order, offsets)
    adjusted, swaps = repair(blocks, adjacency)
    stats = {
        "tokens": len(keys),
        "original": describe(original, adjacency),
        "neighbor": describe(blocks, adjacency),
        "repaired": describe(np.split(adjusted, offsets), adjacency),
        "blocks_reseeded": sum(count > 0 for count in replay["mid_block_restarts"]),
        "reseed_events": sum(replay["mid_block_restarts"]),
        "repair_swaps": swaps,
    }
    assert stats["blocks_reseeded"] == stats["neighbor"]["disconnected_blocks"]
    assert stats["reseed_events"] == stats["neighbor"]["extra_components"]
    assert abs(replay["in_block_neighbor_fraction_candidate"] - stats["neighbor"]["in_block_neighbor_fraction"]) < 1e-12
    return stats, order, adjusted


if __name__ == "__main__":
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("ragged_source", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    partition = runpy.run_path(str(opts.ragged_source))["make_ragged_2d_partition"]
    measurements = {}
    for sample in sorted(opts.results.glob("*_img")):
        coords, _ = torch.load(sample / "sdpa/shape_hr.pt", map_location="cpu", weights_only=True)
        layout = partition(1, len(coords), 64)
        stats, _, _ = audit(coords[:, 1:].numpy(), layout.counts, layout.blocks)
        measurements[sample.name] = stats
        print(sample.name, json.dumps(stats, allow_nan=False), flush=True)
    opts.output.write_text(json.dumps(measurements, indent=2, allow_nan=False) + "\n")
