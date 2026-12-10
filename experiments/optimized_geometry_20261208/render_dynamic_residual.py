"""Render SDPA, dynamic BF16, and dynamic BF16 plus first-step residual."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import trimesh

from export_mesh_channels import ANGLES, camera, framed, gallery, rasterizer, render


def draw(base, bf16, residual, output):
    labels = ("SDPA", "BF16 scoring", "BF16 scoring + first-step residual")
    rows = []
    with TemporaryDirectory() as directory:
        engine = rasterizer(directory)
        for i, path in enumerate((base, bf16, residual)):
            with np.load(path) as data:
                mesh = trimesh.Trimesh(vertices=data["vertices"] * [-1, 1, -1],
                                       faces=data["faces"], process=False)
            if i == 0:
                center, extent = framed([mesh])
            rows.append([render(mesh, engine, camera(angle), center, extent)["shape"]
                         for angle in ANGLES])
    gallery(rows, labels, output)
    with Image.open(output) as image:
        image.verify()


if __name__ == "__main__":
    parser = ArgumentParser()
    for field in ("base", "bf16", "residual", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    draw(args.base, args.bf16, args.residual, args.output)
