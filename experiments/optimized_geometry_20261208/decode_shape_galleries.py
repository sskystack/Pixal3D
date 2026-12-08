"""Replay only the Shape decoder on the saved pre-denormalization HR latents."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pixal3d import models
from pixal3d.modules.sparse import SparseTensor


@torch.inference_mode()
def decode(model, sample, output, modes):
    args = json.loads((model / "pipeline.json").read_text())["args"]
    norm = args["shape_slat_normalization"]
    std = torch.tensor(norm["std"], device="cuda")
    mean = torch.tensor(norm["mean"], device="cuda")
    decoder = models.from_pretrained(str(model / args["models"]["shape_slat_decoder"]))
    decoder.eval().cuda()
    decoder.low_vram = True
    decoder.set_resolution(1024)
    output.mkdir(parents=True, exist_ok=True)
    for name, mode in zip(("sdpa", "original_blocks", "neighbor_blocks"), modes):
        coords, feats = torch.load(sample / mode / "shape_hr.pt", map_location="cpu", weights_only=True)
        slat = SparseTensor(coords=coords.cuda(), feats=feats.cuda() * std + mean)
        meshes, _ = decoder(slat, return_subs=True)
        assert len(meshes) == 1
        verts = meshes[0].vertices.float().cpu().numpy()
        faces = meshes[0].faces.int().cpu().numpy()
        assert np.isfinite(verts).all() and len(faces)
        np.savez(output / f"{name}.npz", vertices=verts, faces=faces)
        print(name, len(verts), len(faces), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--modes", nargs=3, default=("sdpa", "hr50", "neighbor50"))
    opts = parser.parse_args()
    decode(opts.model, opts.sample, opts.output, opts.modes)
