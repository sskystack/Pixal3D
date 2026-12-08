"""Compare geometry and background leakage across aligned final GLB meshes."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import distance_transform_edt

from export_mesh_channels import ANGLES, camera, framed, gallery, load_mesh, rasterizer, render


LABELS = ("RTX 4090 | SDPA", "Neighbor blocks | FP16 DraftMap", "Neighbor blocks | BF16 DraftMap")


def run(glbs, output):
    output.mkdir(parents=True, exist_ok=True)
    meshes = [load_mesh(path) for path in glbs]
    center, extent = framed(meshes)
    with tempfile.TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        views = [[render(mesh, engine, camera(angle), center, extent) for angle in ANGLES]
                 for mesh in meshes]
    for tag in ("shape", "textured"):
        gallery([[v[tag] for v in row] for row in views], LABELS, output / f"{tag}-three-view.png")
    result = []
    for col, angle in enumerate(ANGLES):
        target = views[0][col]["visible"]
        interior = distance_transform_edt(target) > 5
        row = {"azimuth": angle}
        for i, label in enumerate(("fp16_draftmap", "bf16_draftmap"), 1):
            visible = views[i][col]["visible"]
            row[label] = {
                "silhouette_iou": float((target & visible).sum() / (target | visible).sum()),
                "reference_interior_missing_fraction": float((interior & ~visible).sum() / interior.sum()),
            }
        result.append(row)
    (output / "visible-gaps.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("glbs", nargs=3, type=Path)
    args = ap.parse_args()
    run(args.glbs, args.output)
