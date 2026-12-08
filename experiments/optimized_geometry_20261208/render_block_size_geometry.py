"""Render the 2x2 Shape-decoder mesh comparison with common views and masks."""
from argparse import ArgumentParser
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
import trimesh

from export_mesh_channels import ANGLES, SIZE, camera, framed, gallery, rasterizer, render
from pick_attention_queries import world


MODES = ("sdpa", "64_fp16", "128_fp16", "64_log", "128_log")
LABELS = ("SDPA", "64 tokens · FP16 DraftMap", "128 tokens · FP16 DraftMap",
          "64 tokens · FP32 log scores", "128 tokens · FP32 log scores")


def render_comparison(source, out, modes, labels, frame_from=None):
    out.mkdir(parents=True, exist_ok=True)
    meshes = []
    for mode in modes:
        with np.load(source / f"{mode}.npz") as row:
            meshes.append(trimesh.Trimesh(vertices=row["vertices"] * [-1, 1, -1],
                                           faces=row["faces"], process=False))
    if frame_from is None:
        center, extent = framed(meshes)
    else:
        bounds = []
        for mode in MODES:
            with np.load(frame_from / f"{mode}.npz") as row:
                verts = row["vertices"] * [-1, 1, -1]
                bounds.append(SimpleNamespace(bounds=np.stack((verts.min(0), verts.max(0)))))
        center, extent = framed(bounds)
    with tempfile.TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        rows = [[render(mesh, engine, camera(angle), center, extent) for angle in ANGLES]
                for mesh in meshes]
    gallery([[item["shape"] for item in row] for row in rows], labels, out / "shape-three-view.png")
    crop = (186, 131, 391, 336)
    detail = [row[1]["shape"].crop(crop).resize((260, 260), Image.Resampling.LANCZOS) for row in rows]
    gallery([detail], ("Head, front leg, and nearby shell · Shape decoder",),
            out / "head-leg-shell-closeup.png", labels)

    side = camera(115)
    marks = (world(np.array([[48, 31, 51], [34, 18, 58]])) - center) @ side
    marks = (marks[:, :2] / extent + .5) * SIZE * 2
    head, leg = marks.tolist()
    yy, xx = np.indices(rows[0][1]["visible"].shape)

    def ellipse(x, y, rx, ry):
        return ((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2 <= 1

    regions = {
        "head": ellipse(head[0], head[1], 35, 30),
        "front_leg": ellipse(leg[0], leg[1] + 12, 40, 47),
        "front_shell": ellipse(head[0] - 102, head[1] - 52, 42, 49),
    }
    metrics = {}
    for mode, views in zip(modes[1:], rows[1:]):
        scores, ious = [], []
        for reference, predicted in zip(rows[0], views):
            mask, visible = reference["visible"], predicted["visible"]
            inner = distance_transform_edt(mask) > 5
            scores.append(float((inner & ~visible).sum() / inner.sum()))
            ious.append(float((mask & visible).sum() / (mask | visible).sum()))
        side_inner = distance_transform_edt(rows[0][1]["visible"]) > 5
        side_missing = side_inner & ~views[1]["visible"]
        metrics[mode] = {"gap_fraction_by_view": scores, "mean_gap_fraction": float(np.mean(scores)),
                         "silhouette_iou_by_view": ious,
                         "side_view_gap_fraction_in_roi": {
                             name: float((roi & side_missing).sum() / (roi & side_inner).sum())
                             for name, roi in regions.items()
                         }}
    for f in out.glob("*.png"):
        with Image.open(f) as img:
            img.verify()
    (out / "geometry.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("meshes", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--frame-from", type=Path)
    args = ap.parse_args()
    modes = ("sdpa", "64_bf16", "128_bf16") if args.bf16 else MODES
    labels = ("SDPA", "64 tokens · BF16 DraftMap", "128 tokens · BF16 DraftMap") if args.bf16 else LABELS
    render_comparison(args.meshes, args.output, modes, labels, args.frame_from)
