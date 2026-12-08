"""Decode the fixed-condition 64/128 block-size latent comparisons."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from pixal3d import models
from pixal3d.modules.sparse import SparseTensor


@torch.inference_mode()
def decode(args):
    cfg = json.loads((args.model / "pipeline.json").read_text())["args"]
    norm = cfg["shape_slat_normalization"]
    std = torch.tensor(norm["std"], device="cuda")
    mean = torch.tensor(norm["mean"], device="cuda")
    decoder = models.from_pretrained(str(args.model / cfg["models"]["shape_slat_decoder"])).eval().cuda()
    decoder.low_vram = True
    decoder.set_resolution(1024)
    args.destination.mkdir(parents=True, exist_ok=True)
    for mode in args.modes:
        coords, feats = torch.load(args.latents / mode / "shape_hr.pt", map_location="cpu", weights_only=True)
        if mode == args.modes[0]:
            reference_coords = coords
        assert torch.equal(reference_coords, coords)
        # Historical decoder arrays can be reused only when the latent is bitwise identical.
        prior_mode = {"sdpa": "sdpa", "64_fp16": "original", "64_bf16": "bf16"}.get(mode)
        if prior_mode is not None and args.prior_latents is not None and args.prior_meshes is not None:
            old_coords, old_feats = torch.load(args.prior_latents / prior_mode / "shape_hr.pt",
                                               map_location="cpu", weights_only=True)
            source = args.prior_meshes / {"sdpa": "sdpa.npz", "64_fp16": "original_blocks.npz",
                                         "64_bf16": "neighbor_blocks.npz"}[mode]
            if torch.equal(feats, old_feats) and torch.equal(coords, old_coords) and source.exists():
                (args.destination / f"{mode}.npz").symlink_to(source)
                print("BLOCK_GEOMETRY_REUSED", mode, flush=True)
                continue
        latent = SparseTensor(coords=coords.cuda(), feats=feats.cuda() * std + mean)
        mesh, _ = decoder(latent, return_subs=True)
        assert len(mesh) == 1
        vertices = mesh[0].vertices.float().cpu().numpy()
        faces = mesh[0].faces.int().cpu().numpy()
        assert len(faces) and np.isfinite(vertices).all()
        np.savez_compressed(args.destination / f"{mode}.npz", vertices=vertices, faces=faces)
        print("BLOCK_GEOMETRY", mode, len(vertices), len(faces), flush=True)
    print("BLOCK_GEOMETRY_DONE", flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    for name in ("model", "latents", "destination"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--prior-latents", type=Path)
    ap.add_argument("--prior-meshes", type=Path)
    ap.add_argument("--modes", nargs="+", default=("sdpa", "64_fp16", "128_fp16", "64_log", "128_log"))
    decode(ap.parse_args())
