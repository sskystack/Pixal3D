"""Negative controls for the point CD. No model or new geometry is involved."""
import argparse
from pathlib import Path
from statistics import mean
import json
import numpy as np
import trimesh
from cd_audit import CASES, digest, load, point_cd, write, area_weights, sample


def check_pair(ref_path, pred_path, expected):
    ref, pred = load(ref_path), load(pred_path)
    extent = float(ref.extents.max())
    refarea, predarea = area_weights(ref), area_weights(pred)
    permutation = np.random.default_rng(17).permutation(len(ref.faces))
    same_surface = trimesh.Trimesh(vertices=ref.vertices, faces=ref.faces[permutation],
                                   process=False, validate=False)
    n = 100000
    p = sample(ref, refarea, n, 42)
    r = sample(same_surface, refarea[permutation], n, 42)
    q = sample(pred, predarea, n, 42)
    z = sample(ref, refarea, n, 43)
    # Check using the original library sampler after the order-only change.
    np.testing.assert_array_equal(r, trimesh.sample.sample_surface(same_surface, n, seed=42)[0])
    assert np.array_equal(ref.vertices, same_surface.vertices)
    assert np.array_equal(ref.faces[permutation], same_surface.faces)
    def dist(x, y):
        return point_cd(x, y, extent)["cd_mean_unsquared"]
    original = dist(p, q)
    assert np.isclose(original, expected, rtol=1e-12, atol=1e-15)
    same = dist(p, sample(ref, refarea, n, 42))
    assert same == 0
    scaled = dist(100 * p, 100 * q)
    assert np.isclose(scaled, 100 * original, rtol=1e-13, atol=1e-15)
    seeds = [dist(sample(ref, refarea, n, i), sample(pred, predarea, n, i)) for i in range(43, 48)]
    return dict(sha256=[digest(ref_path),digest(pred_path)], unchanged=same, permuted_faces=dist(p, r),
                independent_samples=dist(p, z), prediction=original, prediction_scaled_100=scaled,
                prediction_seeds_42_to_47=[original, *seeds])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gallery", type=Path)
    ap.add_argument("results", type=Path)
    ap.add_argument("legacy_prediction", type=Path)
    a = ap.parse_args()
    meshes = a.gallery / "assets" / "meshes"
    rows = {}
    for case in CASES:
        audit = json.loads((a.results / "gallery" / f"{case}.json").read_text())
        orig = audit["methods"]["ours"]["tools_evaluate_mesh"]["cd_mean_unsquared"]
        row = check_pair(meshes / f"dense_case{case}.glb", meshes / f"ours_case{case}.glb", orig)
        assert row["sha256"] == [audit["files"][k]["sha256"] for k in ("dense", "ours")]
        rows[case] = row
        print(case, row["permuted_faces"], row["prediction"], flush=True)
    macro = {k:mean(x[k] for x in rows.values()) for k in row if type(row[k]) is float}
    macro["prediction_seeds_42_to_47"] = np.mean([r["prediction_seeds_42_to_47"] for r in rows.values()],axis=0).tolist()
    hist = json.loads((a.results / "legacy-pair.json").read_text())
    legacy = check_pair(a.results / "legacy-1208-sdpa.glb", a.legacy_prediction,
                        hist["point_to_point"]["cd_mean_unsquared"])
    assert legacy["sha256"] == hist["sha256"]
    write(a.results / "cd-invariance.json", dict(gallery=rows, means=macro, legacy=legacy,
          points=100000, seed=42, permutation_seed=17, alternative_seed=43))
    print(macro, legacy)


if __name__ == "__main__":
    main()
