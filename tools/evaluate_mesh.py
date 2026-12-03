"""Compare two Pixal3D exports in their shared frame, using the base model as reference.

Example: python tools/evaluate_mesh.py --reference sdpa.glb --prediction hr.glb
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import trimesh


def load_mesh(path):
    scene = trimesh.load_scene(path, process=False)
    mesh = scene.to_geometry()
    if not isinstance(mesh, trimesh.Trimesh) or mesh.is_empty:
        raise ValueError(f"No triangle mesh in {path}")
    if not np.isfinite(mesh.vertices).all() or not np.isfinite(mesh.area) or mesh.area <= 0:
        raise ValueError(f"Invalid surface in {path}")
    return mesh


def occupied_cells(mesh, pitch):
    # Both meshes use world-origin lattice points. fill('holes') includes enclosed interiors.
    voxels = mesh.voxelized(pitch).fill(method='holes')
    indices = np.rint(voxels.points / pitch).astype(np.int64)
    row_type = np.dtype((np.void, indices.dtype.itemsize * 3))
    return np.ascontiguousarray(indices).view(row_type).ravel()


def evaluate(reference, prediction, samples, resolution, threshold_fraction, seed):
    extent = float(reference.extents.max())
    threshold = extent * threshold_fraction
    pitch = extent / resolution
    ref_points, _ = trimesh.sample.sample_surface(reference, samples, seed=seed)
    pred_points, _ = trimesh.sample.sample_surface(prediction, samples, seed=seed)
    pred_to_ref = cKDTree(ref_points).query(pred_points)[0]
    ref_to_pred = cKDTree(pred_points).query(ref_points)[0]
    precision = float(np.mean(pred_to_ref <= threshold))
    recall = float(np.mean(ref_to_pred <= threshold))
    ref_cells = occupied_cells(reference, pitch)
    pred_cells = occupied_cells(prediction, pitch)
    intersection = np.intersect1d(ref_cells, pred_cells, assume_unique=True).size
    union = len(ref_cells) + len(pred_cells) - intersection
    return {
        'cd_mean_unsquared': float((pred_to_ref.mean() + ref_to_pred.mean()) / 2),
        'voxel_iou': intersection / union,
        'surface_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.,
        'surface_precision': precision, 'surface_recall': recall,
        'reference_cells': len(ref_cells), 'prediction_cells': len(pred_cells),
        'intersection_cells': intersection, 'union_cells': union,
        'samples_per_mesh': samples, 'seed': seed, 'voxel_resolution': resolution,
        'reference_longest_side': extent, 'voxel_pitch': pitch,
        'threshold_fraction': threshold_fraction, 'threshold_distance': threshold,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--prediction', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=100_000)
    parser.add_argument('--resolution', type=int, default=128, help='Voxels per reference longest side')
    parser.add_argument('--threshold-fraction', type=float, default=.01, help='F1 tolerance / reference longest side')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, help='Optional JSON results file')
    args = parser.parse_args()
    if min(args.samples, args.resolution) <= 0 or not 0 < args.threshold_fraction < float('inf') or args.seed < 0:
        parser.error('Samples, resolution and threshold must be positive; seed must be nonnegative.')
    result = evaluate(load_mesh(args.reference), load_mesh(args.prediction), args.samples,
                      args.resolution, args.threshold_fraction, args.seed)
    result.update(reference=str(args.reference), prediction=str(args.prediction))
    data = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(data + '\n')
    print(data)


if __name__ == '__main__':
    main()
