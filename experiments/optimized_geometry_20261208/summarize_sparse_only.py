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
    matched = []
    for sample in samples:
        ref = root / sample / "sdpa"
        previous = reference / sample / "sdpa"
        lr_coords, lr = load_latent(ref, "lr")
        coords, dense = load_latent(ref, "hr")
        previous_coords, previous_dense = load_latent(previous, "hr")
        prev_lr_coords, prev_lr = load_latent(previous, "lr")
        exact_reference = (
            torch.equal(coords, previous_coords) and torch.equal(dense, previous_dense)
            and torch.equal(lr_coords, prev_lr_coords) and torch.equal(lr, prev_lr)
        )
        if exact_reference:
            matched.append(sample)
        dense_rms = dense.square().mean().sqrt().item()
        for mode in MODES:
            pure = mode.endswith("_fp16")
            if not pure and not exact_reference:
                continue
            folder = (root if pure else reference) / sample / mode
            input_coords, lr_latent = load_latent(folder, "lr")
            assert torch.equal(lr_coords, input_coords) and torch.equal(lr, lr_latent), (sample, mode, "LR")
            other_coords, other = load_latent(folder, "hr")
            assert torch.equal(coords, other_coords), (sample, mode, "HR")
            if pure:
                evidence = json.loads((folder / "sparse_only.json").read_text())
                assert evidence["fp16_only_calls"] == 630
                assert evidence["custom_layout_calls"] == (630 if mode == "neighbor_fp16" else 0)
            mesh_metric = json.loads((folder / "metrics.json").read_text())
            assert mesh_metric["mode"] == mode and mesh_metric["image"] == sample
            mse = (other - dense).square().mean().item()
            row = {"sample": sample, "mode": mode, "exact_sdpa_reference": exact_reference,
                   "mse": mse, "rmse": sqrt(mse), "relative_rmse": sqrt(mse) / dense_rms,
                   **{key: mesh_metric[key] for key in GEOMETRY}}
            rows.append(row)
    fields = ("mse", "rmse", "relative_rmse", *GEOMETRY)

    def grouped(modes, selected_samples):
        result = []
        for mode in modes:
            group = [row for row in rows if row["mode"] == mode and row["sample"] in selected_samples]
            assert len(group) == len(selected_samples)
            result.append({"mode": mode, **{key: mean(row[key] for row in group) for key in fields}})
        return result

    return {"all_fp16": grouped(("native_fp16", "neighbor_fp16"), samples),
            "matched_samples": matched, "matched": grouped(MODES, matched) if matched else [],
            "per_sample": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "reference", "output"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    result = summarize(args.root, args.reference, args.samples)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    for item in result["all_fp16"]:
        print(json.dumps(item))
