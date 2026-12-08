"""Pick visible HR voxel queries from marked points in the SDPA side view."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from export_mesh_channels import SIZE, camera, framed, load_mesh, rasterizer


PICKS = (("Head", 770, 254), ("Front leg", 776, 340), ("Shell back", 643, 235), ("Castle", 620, 169))


def world(coords):
    # Shape decoder HR has 64 coarse lattice cells per axis at 1024 output.
    # Apply the same composite transform as the final Pixal3D GLB.
    return ((coords + .5) / 64 - .5) * [-1, 1, -1]


def run(coords, meshes):
    center, extent = framed(meshes)
    basis = camera(115)
    px = lambda v: (v - center) @ basis
    side = SIZE * 2
    rendered = px(meshes[0].vertices)
    rendered[:, :2] = rendered[:, :2] * (side / extent) + side / 2
    faces = np.ascontiguousarray(meshes[0].faces, dtype=np.int32)
    depth = np.full((side, side), -np.inf, dtype=np.float32)
    face_ids = np.full((side, side), -1, dtype=np.int32)
    bary = np.empty((side, side, 2), dtype=np.float32)
    with tempfile.TemporaryDirectory() as temp:
        rasterizer(temp)(np.ascontiguousarray(rendered, dtype=np.float32), faces,
                         len(faces), side, depth, face_ids, bary)
    out = []
    transformed = px(world(coords))
    for label, full_x, full_y in PICKS:
        x, y = (full_x - (22 + SIZE)) * 2, (full_y - 46) * 2
        assert np.isfinite(depth[y, x]), (label, x, y)
        p = np.array([(x / side - .5) * extent, (y / side - .5) * extent, depth[y, x]])
        token = int(np.square(transformed - p).sum(-1).argmin())
        assert np.linalg.norm(transformed[token] - p) < .04, (label, transformed[token], p)
        out.append({"label": label, "token": token, "xyz": coords[token].tolist()})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("latent", type=Path)
    parser.add_argument("glbs", nargs=5, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = run(np.load(args.latent)["coords"], [load_mesh(p) for p in args.glbs])
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    print(rows)
