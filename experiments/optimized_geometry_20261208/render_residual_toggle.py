"""Align untextured HR meshes and highlight missed coverage against SDPA."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh

from export_mesh_channels import ANGLES, SIZE, camera, framed, gallery, rasterizer, render
from pick_attention_queries import world


MODES = ("sdpa", "with_residual", "without_residual")
LABELS = ("SDPA", "First-step residual", "No residual")


def run(source, destination):
    destination.mkdir(exist_ok=True, parents=True)
    meshes = []
    for mode in MODES:
        with np.load(source / f"{mode}.npz") as data:
            meshes.append(trimesh.Trimesh(vertices=data["vertices"] * [-1, 1, -1],
                                           faces=data["faces"], process=False))
    center, extent = framed(meshes[:1])
    with TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        rows = [[render(mesh, engine, camera(angle), center, extent) for angle in ANGLES]
                for mesh in meshes]
    gallery([[view["shape"] for view in row] for row in rows], LABELS,
            destination / "shape-three-view.png")
    for mode, title, row in zip(MODES, LABELS, rows):
        gallery([[view["shape"] for view in row]], (title,),
                destination / f"{mode}-three-view.png")
    centers = (world(np.array([[48,31,51], [34,18,58]])) - center) @ camera(ANGLES[1])
    head, leg = ((centers[:, :2] / extent + .5) * SIZE * 2).tolist()
    yy, xx = np.indices(rows[0][1]["visible"].shape)

    def ellipse(x, y, rx, ry):
        return ((xx - x)/rx)**2 + ((yy - y)/ry)**2 <= 1

    regions = {
        "head": ellipse(*head, 35, 30),
        "front_leg": ellipse(leg[0], leg[1] + 12, 40, 47),
        "front_shell": ellipse(head[0] - 102, head[1] - 52, 42, 49),
    }
    interior = [distance_transform_edt(view["visible"]) > 5 for view in rows[0]]
    metrics = {}
    overlays = []
    crop = (max(0, int(min(head[0], leg[0])/2 - 80)),
            max(0, int(min(head[1], leg[1])/2 - 80)),
            min(SIZE, int(max(head[0], leg[0])/2 + 38)),
            min(SIZE, int(max(head[1], leg[1])/2 + 35)))
    crop_width, crop_height = crop[2] - crop[0], crop[3] - crop[1]
    extent_pixels = max(crop_width, crop_height)
    left = min(crop[0], SIZE - extent_pixels)
    top = min(crop[1], SIZE - extent_pixels)
    crop = (left, top, left + extent_pixels, top + extent_pixels)
    clay_details, overlay_details = [], []
    for mode, row, mesh in zip(MODES, rows, meshes):
        missed = [base & ~view["visible"] for base, view in zip(interior, row)]
        fractions = [float(gap.sum()/base.sum()) for gap, base in zip(missed, interior)]
        coverage = []
        for ref, view in zip(rows[0], row):
            a, b = ref["visible"], view["visible"]
            coverage.append(float((a & b).sum() / (a | b).sum()))
        metrics[mode] = {
            "vertices": len(mesh.vertices), "triangles": len(mesh.faces),
            "gap_fraction_by_view": fractions, "mean_gap_fraction": float(np.mean(fractions)),
            "missed_pixel_count_by_view": [int(gap.sum()) for gap in missed],
            "reference_interior_pixel_count_by_view": [int(base.sum()) for base in interior],
            "silhouette_iou_by_view": coverage,
            "side_view_gap_fraction_in_roi": {
                name: float((roi & missed[1]).sum() / (roi & interior[1]).sum())
                for name, roi in regions.items()
            },
            "side_view_uncovered_pixels_in_roi": {
                name: int((roi & missed[1]).sum()) for name, roi in regions.items()
            },
        }
        painted = []
        for view, gap in zip(row, missed):
            image = view["shape"].copy()
            mask = Image.fromarray(gap.astype(np.uint8) * 255).resize(
                (SIZE, SIZE), Image.Resampling.BOX
            )
            image.paste((214, 34, 68), mask=mask)
            painted.append(image)
        overlays.append(painted)
        clay_details.append(row[1]["shape"].crop(crop).resize((270, 270), Image.Resampling.LANCZOS))
        overlay_details.append(painted[1].crop(crop).resize((270, 270), Image.Resampling.LANCZOS))
    gallery(overlays, LABELS, destination / "coverage-three-view.png")
    gallery([clay_details, overlay_details], ("Shape decoder", "Pink = uncovered reference pixels"),
            destination / "head-leg-closeup.png", LABELS)
    (destination / "geometry.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    for path in destination.glob("*.png"):
        with Image.open(path) as image:
            image.verify()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("meshes", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.meshes, a.output)
