"""Compare HR-only FP16 and mixed-precision block sparse runs."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean

import torch

from summarize_neighbor import GEOMETRY, load_latent


MODES = ("hr50", "native_fp16", "neighbor50", "neighbor_fp16")


def summarize(root, reference, samples):
    rows = []
    for sample in samples:
        ref = root / sample / "sdpa"
        previous = reference / sample / "sdpa"
        lr_coords, lr = load_latent(ref, "lr")
        coords, dense = load_latent(ref, "hr")
        previous_coords, previous_dense = load_latent(previous, "hr")
        exact_reference = torch.equal(coords, previous_coords) and torch.equal(dense, previous_dense)
        dense_rms = dense.square().mean().sqrt().item()
        for mode in MODES:
            pure = mode.endswith("_fp16")
            folder = (root if pure else reference) / sample / mode
            input_coords, lr_latent = load_latent(folder, "lr")
            assert torch.equal(lr_coords, input_coords) and torch.equal(lr, lr_latent), (sample, mode, "LR")
            other_coords, other = load_latent(folder, "hr")
            assert torch.equal(coords, other_coords), (sample, mode, "HR")
            if pure:
                evidence = json.loads((folder / "sparse_only.json").read_text())
                assert evidence["fp16_only_calls"] == 630
                assert evidence["custom_layout_calls"] == (630 if mode == "neighbor_fp16" else 0)
            if not pure and not exact_reference:
                from tools.evaluate_mesh import evaluate, load_mesh
                mesh_metric = evaluate(load_mesh(ref / "mesh.glb"), load_mesh(folder / "mesh.glb"),
                                       100_000, 128, .01, 42)
            else:
                mesh_metric = json.loads((folder / "metrics.json").read_text())
                assert mesh_metric["mode"] == mode and mesh_metric["image"] == sample
            mse = (other - dense).square().mean().item()
            row = {"sample": sample, "mode": mode, "exact_sdpa_reference": exact_reference,
                   "mse": mse, "rmse": sqrt(mse), "relative_rmse": sqrt(mse) / dense_rms,
                   **{key: mesh_metric[key] for key in GEOMETRY}}
            rows.append(row)
    fields = ("mse", "rmse", "relative_rmse", *GEOMETRY)
    average = [{"mode": mode, **{key: mean(row[key] for row in rows if row["mode"] == mode)
                                 for key in fields}} for mode in MODES]
    return {"summary": average, "per_sample": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "reference", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    result = summarize(args.root, args.reference, args.samples)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for item in result["summary"]:
        print(json.dumps(item))
