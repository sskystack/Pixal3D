"""Replace the two scheduled-refresh rows with dynamically routed meshes."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
from export_mesh_channels import ANGLES, SIZE, camera, font, framed, rasterizer, render
from render_turntables import load_mesh


def run(original, sdpa, first, two, three, output):
    base = load_mesh(sdpa)
    center, extent = framed([base])
    rows = (
        ("first", first, None, None),
        ("two", two, 5, "BF16 scoring + residual refreshed at steps 1, 7"),
        ("three", three, 6, "BF16 scoring + residual refreshed at steps 1, 5, 10"),
    )
    with Image.open(original) as old:
        image = old.convert("RGB")
    margin, stride = 22, SIZE + 34
    painter = ImageDraw.Draw(image)
    background = image.getpixel((0, 0))
    stats = {}
    with TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        ref = [render(base, engine, camera(az), center, extent)["visible"] for az in ANGLES]
        interior = [distance_transform_edt(view) > 5 for view in ref]
        for name, path, i, title in rows:
            candidate = load_mesh(path)
            views = [render(candidate, engine, camera(az), center, extent) for az in ANGLES]
            gap = [float((within & ~view["visible"]).sum()/within.sum())
                   for within, view in zip(interior, views)]
            stats[name] = {"gap_fraction_by_view": gap, "mean_gap_fraction": float(np.mean(gap))}
            if i is None:
                continue
            top = margin + i*stride
            painter.rectangle((0, top, image.width-1, top+stride-1), fill=background)
            painter.text((margin, top), title, font=font(18), fill=(17, 31, 46))
            for j, view in enumerate(views):
                image.paste(view["shape"], (margin+j*SIZE, top+24))
    image.save(output)
    with Image.open(output) as check:
        check.verify()
    (output.parent/"geometry.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("original", "sdpa", "first", "two", "three", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.original, args.sdpa, args.first, args.two, args.three, args.output)
