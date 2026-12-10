"""Render a common untextured camera orbit for paired HR meshes."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import trimesh

from export_mesh_channels import SIZE, camera, framed, rasterizer, render


def load_mesh(path):
    with np.load(path) as data:
        return trimesh.Trimesh(vertices=data["vertices"] * [-1, 1, -1],
                               faces=data["faces"], process=False)


def export(source, output, modes):
    center, extent = framed([load_mesh(source / "sdpa.npz")])
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        engine = rasterizer(tmp)
        for mode in modes:
            mesh = load_mesh(source / f"{mode}.npz")
            video = output / f"{mode}-turntable.mp4"
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                       "-pix_fmt", "rgb24", "-video_size", f"{SIZE}x{SIZE}", "-framerate", "15",
                       "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                       "-crf", "18", "-movflags", "+faststart", str(video)]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                try:
                    for angle in np.linspace(25, 385, 90, endpoint=False):
                        frame = render(mesh, engine, camera(angle), center, extent)["shape"]
                        encoder.stdin.write(frame.tobytes())
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise subprocess.CalledProcessError(encoder.returncode, command)
            print(video, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("modes", nargs="+")
    args = parser.parse_args()
    export(args.source, args.output, args.modes)
