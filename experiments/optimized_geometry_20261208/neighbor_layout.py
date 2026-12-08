"""Build a balanced block layout from the active 3D voxel graph."""
from collections import deque
from itertools import product

import numpy as np


OFFSETS = sorted(
    (offset for offset in product((-1, 0, 1), repeat=3) if offset != (0, 0, 0)),
    key=lambda offset: (sum(x * x for x in offset), offset),
)


def neighbor_order(coords, counts):
    """Group voxels by breadth-first traversal of their occupied 26-neighborhood."""
    keys = [tuple(map(int, voxel)) for voxel in coords]
    lookup = {key: i for i, key in enumerate(keys)}
    if len(lookup) != len(keys) or sum(counts) != len(keys) or min(counts) < 1:
        raise ValueError("Expected unique voxels and block counts covering every voxel")
    neighbors = [
        [lookup[p] for dx, dy, dz in OFFSETS
         if (p := (x + dx, y + dy, z + dz)) in lookup]
        for x, y, z in keys
    ]
    seeds = iter(sorted(range(len(keys)), key=keys.__getitem__))
    assigned = np.full(len(keys), -1, dtype=np.int32)
    order = []
    for block, count in enumerate(counts):
        frontier = deque()
        queued = set()
        for _ in range(count):
            if not frontier:
                seed = next(i for i in seeds if assigned[i] == -1)
                frontier.append(seed)
                queued.add(seed)
            i = frontier.popleft()
            assigned[i] = block
            order.append(i)
            for adjacent in neighbors[i]:
                if assigned[adjacent] == -1 and adjacent not in queued:
                    frontier.append(adjacent)
                    queued.add(adjacent)

    native = np.repeat(np.arange(len(counts)), counts)
    edges = sum(map(len, neighbors))
    def within(labels):
        return sum(labels[i] == labels[j] for i, row in enumerate(neighbors) for j in row) / max(edges, 1)

    return np.asarray(order, dtype=np.int64), {
        "neighbor_edges": edges // 2,
        "in_block_neighbor_fraction_native": within(native),
        "in_block_neighbor_fraction_candidate": within(assigned),
    }
