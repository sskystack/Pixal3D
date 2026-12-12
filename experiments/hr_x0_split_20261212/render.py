"""Cache per-step x0 mesh renders and pair the two main arms as soon as both exist.

python render.py ROOT --modes dd ss ds sd mix --wait
"""

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont


DEFAULT_RENDERER = Path("/data/zhouchongtian/pixal-three-diagonal-1210/render_source")
MODES = ("dd", "ss", "ds", "sd", "mix")
ANGLES = (25, 115, 215)
ROWS = (("dd", "SDPA"),
        ("ss", "Neighbor blocks (64 tokens)    |    BF16 scores    |    FP16 only"))


def cache_render(source, dest, renderer, engine, center, extent):
    with np.load(source, allow_pickle=False) as data:
        vertices, faces = data["vertices"], data["faces"]
    if (vertices.ndim != 2 or faces.ndim != 2 or vertices.shape[1] != 3 or faces.shape[1] != 3
            or not np.isfinite(vertices).all() or not np.issubdtype(faces.dtype, np.integer)
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError(f"Invalid mesh in {source}")
    # The historical camera uses this display rotation of the raw decoder coordinates.
    mesh = trimesh.Trimesh(vertices=vertices * [-1., 1., -1.], faces=faces, process=False)
    del vertices, faces
    shape = np.empty((3, 420, 420, 3), dtype=np.uint8)
    depth = np.empty((3, 840, 840), dtype=np.float32)
    for j, angle in enumerate(ANGLES):
        view = renderer.render(mesh, engine, renderer.camera(angle), center, extent)
        shape[j] = np.asarray(view["shape"])
        depth[j] = view["depth"]
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, shape=shape, depth=depth)
    tmp.replace(dest)
    print(f"Cached {dest.name}", flush=True)


def pair_step(root, step, renderer):
    inputs = [root / "cache" / f"{mode}-{step:02}.npz" for mode, _ in ROWS]
    if not all(path.is_file() for path in inputs):
        return
    dest = root / "results" / "steps" / f"step-{step:02}.png"
    if dest.is_file() and dest.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in inputs):
        return

    def font(size):
        try:
            return renderer.font(size)
        except (OSError, TypeError):
            return ImageFont.load_default()

    margin, header, stride = 24, 90, 464
    board = Image.new("RGB", (2*margin + 3*420, header + 2*stride), renderer.BACKGROUND)
    draw = ImageDraw.Draw(board)
    ink, muted = (20, 38, 58), (60, 78, 96)
    draw.text((margin, 12), f"0_img    |    Predicted x0    |    HR step {step:02} / 12",
              fill=ink, font=font(26))
    for j, angle in enumerate(ANGLES):
        draw.text((margin + j*420, 55), f"Azimuth {angle} deg", fill=muted, font=font(17))
    for i, (path, (_, label)) in enumerate(zip(inputs, ROWS)):
        y = header + i*stride
        draw.line((margin, y-6, board.width-margin, y-6), fill=(201, 211, 220))
        draw.text((margin, y), label, fill=ink, font=font(19))
        with np.load(path, allow_pickle=False) as data:
            for j, image in enumerate(data["shape"]):
                board.paste(Image.fromarray(image), (margin + j*420, y+28))
    tmp = dest.with_suffix(f".{os.getpid()}.tmp.png")
    board.save(tmp)
    tmp.replace(dest)
    print(f"Paired {dest.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--wait", action="store_true", help="Poll for atomically published input meshes")
    parser.add_argument("--renderer", type=Path, default=DEFAULT_RENDERER)
    parser.add_argument("--holes", type=Path, help="Camera JSON, by default beside the renderer directory")
    args = parser.parse_args()
    sys.path.insert(0, str(args.renderer.resolve()))
    import export_mesh_channels as renderer

    camera = json.loads((args.holes or args.renderer.parent / "holes.json").read_text())
    if (renderer.SIZE != 420 or tuple(renderer.ANGLES) != ANGLES or camera["size"] != 840
            or camera["view"] != 115 or not np.allclose(camera["basis"], renderer.camera(115))):
        raise ValueError("Expected the historical 840 px camera at azimuths 25, 115, 215")
    center, extent = np.array(camera["center"]), camera["extent"]
    root = args.root
    (root / "cache").mkdir(parents=True, exist_ok=True)
    (root / "results" / "steps").mkdir(parents=True, exist_ok=True)
    pending = [(s, m) for s in range(1, 13) for m in dict.fromkeys(args.modes)]
    engine = None
    with tempfile.TemporaryDirectory() as work:
        while pending:
            waiting = []
            for step, mode in pending:
                source = root / f"{mode}-{step:02}.npz"
                dest = root / "cache" / source.name
                if not dest.is_file() or (source.is_file() and source.stat().st_mtime_ns > dest.stat().st_mtime_ns):
                    if not source.is_file():
                        waiting.append((step, mode))
                        continue
                    if engine is None:
                        engine = renderer.rasterizer(work)
                    cache_render(source, dest, renderer, engine, center, extent)
                pair_step(root, step, renderer)
            if waiting and not args.wait:
                raise FileNotFoundError("Missing meshes (use --wait for streaming input): " +
                                        ", ".join(f"{m}-{s:02}.npz" for s, m in waiting))
            if waiting and len(waiting) == len(pending):
                time.sleep(1)
            pending = waiting


if __name__ == "__main__":
    main()
