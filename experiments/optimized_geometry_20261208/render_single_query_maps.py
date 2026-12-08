"""Export four single-query heatmaps on the matching SDPA gray mesh."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

from export_mesh_channels import SIZE, camera, framed, load_mesh
from pick_attention_queries import world


SLUGS = ("head", "front-leg", "shell-back", "castle")
FORWARD, LAYER = 10, 14
THRESHOLD = .0008


def run(maps, queries, glbs, gray, output):
    center, extent = framed([load_mesh(path) for path in glbs])
    xy = ((world(maps["coords"]) - center) @ camera(115))[:, :2] * SIZE / extent + SIZE / 2
    with Image.open(gray) as gallery:
        gray_view = gallery.crop((22 + SIZE, 46, 22 + 2 * SIZE, 46 + SIZE)).convert("RGB")
        mesh = np.asarray(gray_view) / 255
    mesh = mesh * .78 + .22
    call = FORWARD * 30 + LAYER
    slot = list(maps["calls"]).index(call)
    weights = maps["weights"][slot].mean(0)
    norm = LogNorm(THRESHOLD, .08, clip=True)
    cmap = "plasma"
    background = "#f8fafc"
    output.mkdir(parents=True, exist_ok=True)
    for slug, query, weight in zip(SLUGS, queries, weights):
        selected = np.flatnonzero(weight >= THRESHOLD)
        selected = selected[np.argsort(weight[selected])]
        points = xy[selected]
        x, y = xy[query["token"]]
        fig = plt.figure(figsize=(7.3, 6.5), facecolor=background)
        ax = fig.add_axes([.035, .125, .83, .75])
        ax.imshow(mesh, extent=(0, SIZE, SIZE, 0))
        ax.scatter(points[:, 0], points[:, 1], s=12 + 52 * norm(weight[selected]),
                   c=weight[selected], cmap=cmap, norm=norm, alpha=.92,
                   linewidths=.6, edgecolors="white")
        ax.scatter([x], [y], s=245, facecolors="none", edgecolors="white", linewidths=3.5, zorder=6)
        ax.scatter([x], [y], s=245, facecolors="none", edgecolors="#0098aa", linewidths=2, zorder=7)
        ax.set(xlim=(44, 378), ylim=(398, 55), aspect="equal")
        ax.axis("off")
        cax = fig.add_axes([.864, .289, .022, .43])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                           ticks=[.0008, .002, .005, .01, .02, .04, .08])
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2%}".rstrip("0")))
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9, length=0, pad=5)
        fig.text(.066, .932, query["label"] + " query", color="#12243a", fontsize=23, weight="semibold")
        fig.text(.067, .884, f"Dense HR self-attention · forward {FORWARD}, layer {LAYER} · mean over 12 heads",
                 color="#41556a", fontsize=10)
        fig.text(.067, .076, f"Ring = query #{query['token']}  ·  Shown: {len(selected)} keys, {weight[selected].sum():.1%} of total weight",
                 color="#41556a", fontsize=10)
        fig.savefig(output / f"{slug}.png", dpi=150)
        plt.close(fig)
        with Image.open(output / f"{slug}.png") as rendered:
            rendered.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("maps", type=Path)
    parser.add_argument("queries", type=Path)
    parser.add_argument("gray", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("glbs", type=Path, nargs=5)
    args = parser.parse_args()
    run(np.load(args.maps), json.loads(args.queries.read_text()), args.glbs, args.gray, args.output)
