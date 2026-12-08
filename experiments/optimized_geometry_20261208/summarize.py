"""Aggregate the natural-cascade results and aligned latent diagnostics."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np
import torch


SAMPLES = ("0_img", "1_img", "4_img", "10_img")
MODES = ("lr50", "hr50", "lrhr50", "lr80", "hr80", "lrhr80")
STAGES = ("lr", "hr")


def read_timings(primary, shard, root):
    pattern = re.compile(r"^SHAPE_DONE (\S+) (\S+) (lr|hr) (\d+) ([\d.]+)$")
    timings = {}
    for path in (primary, shard):
        if path is None:
            continue
        for line in path.read_text().splitlines():
            match = pattern.fullmatch(line)
            if match is None:
                continue
            sample, mode, stage, _, seconds = match.groups()
            if (root / sample / mode / "metrics.json").is_file():
                timings[sample, mode, stage] = float(seconds)
    return timings


def read_latent(path):
    coords, feats = torch.load(path, map_location="cpu", weights_only=True)
    values = np.ascontiguousarray(coords.numpy())
    row = np.dtype((np.void, values.dtype.itemsize * values.shape[1]))
    return values.view(row).ravel(), feats


def compare_latents(ref, candidate):
    reference, ref_feats = read_latent(ref)
    prediction, pred_feats = read_latent(candidate)
    assert np.unique(reference).size == reference.size and np.unique(prediction).size == prediction.size
    common, i, j = np.intersect1d(reference, prediction, assume_unique=True, return_indices=True)
    if len(common) == 0:
        raise ValueError(f"No common coordinates for {candidate}")
    delta = ref_feats[i].float() - pred_feats[j].float()
    return delta.square().mean().item(), len(common) / (len(reference) + len(prediction) - len(common))


def summarize(root, timings):
    rows = []
    for name in SAMPLES:
        ref = root / name / "sdpa"
        for mode in MODES:
            result = root / name / mode
            metric = json.loads((result / "metrics.json").read_text())
            assert (metric["image"], metric["mode"]) == (name, mode)
            assert not metric["mesh_reused"] or metric["previous_geometry_input"]["exact"]
            assert (result / "mesh.glb").stat().st_size > 0
            assert (ref / "mesh.glb").stat().st_size > 0
            row = {"sample": name, "mode": mode, "cd": metric["cd_mean_unsquared"],
                   "iou": metric["voxel_iou"], "f1": metric["surface_f1"],
                   "mesh_reused": metric["mesh_reused"]}
            for stage in STAGES:
                f = f"shape_{stage}.pt"
                mse, iou = compare_latents(ref / f, result / f)
                row.update({f"{stage}_latent_mse": mse, f"{stage}_coord_iou": iou})
                row[f"{stage}_s"] = timings[name, mode, stage]
                row[f"{stage}_sdpa_s"] = timings[name, "sdpa", stage]
            rows.append(row)
    aggregate = []
    for mode in MODES:
        variants = [r for r in rows if r["mode"] == mode]
        assert len(variants) == len(SAMPLES)
        average = {key: mean(r[key] for r in variants) for key in variants[0]
                   if key not in ("sample", "mode", "mesh_reused")}
        aggregate.append({"mode": mode, **average,
                          "meshes_reused": sum(r["mesh_reused"] for r in variants)})
    return {"per_sample": rows, "mean": aggregate}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--primary-log", type=Path, required=True)
    parser.add_argument("--published-shard-log", type=Path)
    args = parser.parse_args()
    result = summarize(args.root, read_timings(args.primary_log, args.published_shard_log, args.root))
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (args.output / "per_sample.csv").open("w") as f:
        rows = result["per_sample"]
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for row in result["mean"]:
        print(row)
