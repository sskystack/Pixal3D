"""Export raw HR Shape-decoder triangle meshes for matched rendering."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from pixal3d import models
from pixal3d.modules.sparse import SparseTensor


@torch.inference_mode()
def decode(model, latents, destination):
    cfg = json.loads((model / "pipeline.json").read_text())["args"]
    norm = cfg["shape_slat_normalization"]
    std = torch.tensor(norm["std"], device="cuda")
    mean = torch.tensor(norm["mean"], device="cuda")
    decoder = models.from_pretrained(str(model / cfg["models"]["shape_slat_decoder"])).eval().cuda()
    decoder.low_vram = True
    decoder.set_resolution(1024)
    destination.mkdir(parents=True, exist_ok=True)
    for mode in ("sdpa", "draftmap", "reuse", "reuse_residual"):
        coords, feats = torch.load(latents / mode / "shape_hr.pt", map_location="cpu", weights_only=True)
        if mode == "sdpa":
            reference_coords = coords
        assert torch.equal(reference_coords, coords)
        latent = SparseTensor(coords=coords.cuda(), feats=feats.cuda() * std + mean)
        meshes, _ = decoder(latent, return_subs=True)
        assert len(meshes) == 1
        vertices = meshes[0].vertices.float().cpu().numpy()
        faces = meshes[0].faces.int().cpu().numpy()
        assert len(faces) and np.isfinite(vertices).all()
        np.savez_compressed(destination / f"{mode}.npz", vertices=vertices, faces=faces)
        print("ANCHOR_REUSE_MESH", mode, len(vertices), len(faces), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("model", "latents", "destination"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    decode(args.model, args.latents, args.destination)
