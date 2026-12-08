"""Summarize paired HR-only timings, latent errors, and geometry results."""
import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import mean

import torch


MODES = ("sdpa", "hr50", "neighbor50")
GEOMETRY = ("cd_mean_unsquared", "voxel_iou", "surface_f1")


def load_latent(folder, stage):
    coords, feats = torch.load(folder / f"shape_{stage}.pt", map_location="cpu", weights_only=True)
    assert torch.isfinite(feats).all()
    return coords, feats.double()


def read_result(root, sample):
    folder = root / sample
    lr_coords, lr_ref = load_latent(folder / "sdpa", "lr")
    hr_coords, hr_ref = load_latent(folder / "sdpa", "hr")
    rms = hr_ref.square().mean().sqrt().item()
    rows = []
    for mode in MODES:
        candidate = folder / mode
        metrics = json.loads((candidate / "metrics.json").read_text())
        performance = json.loads((candidate / "stage.json").read_text())
        assert metrics["mode"] == mode and metrics["image"] == sample
        assert performance["self_backend_calls"] == 630 and len(performance["warm_s"]) == 2
        assert (candidate / "mesh.glb").stat().st_size > 0
        coords, feats = load_latent(candidate, "lr")
        assert torch.equal(coords, lr_coords) and torch.equal(feats, lr_ref)
        coords, feats = load_latent(candidate, "hr")
        assert torch.equal(coords, hr_coords)
        mse = (feats - hr_ref).square().mean().item()
        rows.append({
            "sample": sample, "mode": mode, **performance,
            "first_with_setup_s": performance["first_s"] + performance["setup_s"],
            "warm_with_setup_s": performance["median_warm_s"] + performance["setup_s"],
            "rmse": sqrt(mse), "latent_mse": mse, "relative_rmse": sqrt(mse) / rms,
            "base_rms": rms, "mesh_reused": metrics["mesh_reused"],
            **{key: metrics[key] for key in GEOMETRY},
        })
    return rows


def summarize(rows):
    keys = ("median_warm_s", "warm_with_setup_s", "first_with_setup_s", "setup_s",
            "self_backend_s", "rmse", "latent_mse", "relative_rmse", *GEOMETRY)
    result = [{"mode": mode, **{k: mean(row[k] for row in rows if row["mode"] == mode)
                                for k in keys}} for mode in MODES]
    base = result[0]
    native = result[1]
    for row in result:
        duration = row["warm_with_setup_s"]
        row["speedup_vs_sdpa"] = base["warm_with_setup_s"] / duration
        row["time_change_vs_native"] = duration / native["warm_with_setup_s"] - 1
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("samples", nargs="+")
    args = parser.parse_args()
    rows = [row for name in args.samples for row in read_result(args.root, name)]
    result = {"summary": summarize(rows), "per_sample": rows}
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["summary"]:
        print(json.dumps(row))
