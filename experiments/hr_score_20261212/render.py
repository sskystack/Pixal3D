"""Render raw Shape Decoder NPZs and compare matched rays against SDPA.

python render.py DIR 0_img 1_img --renderer /path/to/render_source
Inputs are DIR/SAMPLE/MODE.npz. Outputs are DIR/figures/SAMPLE.{png,json}.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt


DEFAULT_RENDERER = Path("/data/zhouchongtian/pixal-three-diagonal-1210/render_source")
TILE = 350
LABELS = {
    "sdpa": "SDPA reference",
    "base": "Base   |   Dynamic BF16 scoring at every step",
    "reverse": "Reverse   |   Reverse tie order for zero scores",
    "log": "Log   |   Log-domain ranking with the original BF16 logits",
    "diag": "Diag   |   Restore self block in the same row and precision tier",
    "fp32": "FP32   |   Execute the same mask in FP32",
    "strict": "Strict",
    "oracle": "Oracle   |   Dense FP32 output for the same head input",
    "row": "Row   |   Split the global K budget evenly across rows with BF16 scores",
}
OPTIONAL = {"strict", "oracle", "row"}


def load_mesh(path):
    with np.load(path, allow_pickle=False) as data:
        v, f = data["vertices"], data["faces"]
    if (v.ndim != 2 or f.ndim != 2 or v.shape[1] != 3 or f.shape[1] != 3
            or not len(v) or not len(f) or not np.isfinite(v).all()
            or not np.issubdtype(f.dtype, np.integer) or f.min() < 0 or f.max() >= len(v)):
        raise ValueError(f"Invalid mesh in {path}")
    # Apply the same presentation rotation as render_cross.py, without mesh repair.
    return trimesh.Trimesh(vertices=v * [-1., 1., -1.], faces=f, process=False)


def gap_counts(reference, depth, gaps):
    hits = depth[gaps]
    valid = np.isfinite(hits)
    delta = (hits[valid] - reference[gaps][valid]) * 1024
    return dict(no_hit=int((~valid).sum()), within_4_vox=int((abs(delta) <= 4).sum()),
                other_depth=int((abs(delta) > 4).sum()))


def target_depths(targets, reference, depth):
    result = {}
    for name, item in targets.items():
        x, y = item["pixel"]
        r, d = reference[y, x], depth[y, x]
        result[name] = dict(
            pixel_xy=[x, y],
            sdpa_depth=float(r) if np.isfinite(r) else None,
            first_hit_depth=float(d) if np.isfinite(d) else None,
            first_hit_delta_vox=float(d - r) * 1024 if np.isfinite(r) and np.isfinite(d) else None,
        )
    return result


def make_board(sample, modes, renderer):
    def font(size):
        try:
            return renderer.font(size)
        except (OSError, TypeError):
            return ImageFont.load_default()

    margin, header, stride = 22, 98, TILE + 38
    board = Image.new("RGB", (3*TILE + 2*margin, header + len(modes)*stride), renderer.BACKGROUND)
    draw = ImageDraw.Draw(board)
    ink, muted = (20, 38, 58), (60, 78, 96)
    draw.text((margin, 10), f"{sample}    |    Raw Shape Decoder surfaces", fill=ink, font=font(24))
    draw.text((margin, 44), "Fixed SDPA camera and scale. No repair or materials. "
              "Interventions affect only L0 H5 at the final step.", fill=muted, font=font(16))
    for j, angle in enumerate(renderer.ANGLES):
        draw.text((margin + j*TILE, 70), f"Azimuth {angle} deg", fill=muted, font=font(15))
    origins = {}
    for i, mode in enumerate(modes):
        y = header + i*stride
        draw.line((margin, y-5, board.width-margin, y-5), fill=(203, 213, 222))
        draw.text((margin, y), LABELS[mode], fill=ink, font=font(18))
        origins[mode] = (margin, y+25)
    return board, origins


def run(root, sample, renderer, engine, holes_path):
    folder = root / sample
    modes = [m for m in LABELS if m not in OPTIONAL or (folder / f"{m}.npz").is_file()]
    holes = None
    if sample == "0_img" and holes_path.is_file():
        holes = json.loads(holes_path.read_text())
        if (holes["size"] != renderer.SIZE*2 or holes["view"] not in renderer.ANGLES
                or not np.allclose(holes["basis"], renderer.camera(holes["view"]))):
            raise ValueError("Historical ray camera differs from the renderer")

    board, origins = make_board(sample, modes, renderer)
    reference, interior, base_gaps, results = {}, {}, {}, {}
    for mode in modes:
        mesh = load_mesh(folder / f"{mode}.npz")
        if mode == "sdpa":
            if holes:
                center, extent = np.array(holes["center"]), holes["extent"]
            else:
                center, extent = renderer.framed([mesh])

        x, y = origins[mode]
        views = []
        for j, angle in enumerate(renderer.ANGLES):
            view = renderer.render(mesh, engine, renderer.camera(angle), center, extent)
            board.paste(view["shape"].resize((TILE, TILE), Image.Resampling.LANCZOS), (x+j*TILE, y))
            depth = view["depth"]
            hit = np.isfinite(depth)
            if mode == "sdpa":
                reference[angle] = depth
                interior[angle] = distance_transform_edt(hit) > 5
            missing = interior[angle] & ~hit
            if mode == "base":
                base_gaps[angle] = missing
            n = int(interior[angle].sum())
            if not n:
                raise ValueError(f"No SDPA interior pixels for {sample} at {angle} degrees")
            lost = int(missing.sum())
            item = dict(azimuth_deg=angle, reference_interior_pixels=n,
                        newly_uncovered_pixels=lost, newly_uncovered_rate=lost/n)
            if mode != "sdpa":
                item["on_base_gaps"] = gap_counts(reference[angle], depth, base_gaps[angle])
            if holes and angle == holes["view"]:
                item["target_rays"] = target_depths(holes["targets"], reference[angle], depth)
            views.append(item)
        results[mode] = dict(vertices=len(mesh.vertices), triangles=len(mesh.faces), views=views,
                             mean_newly_uncovered=float(np.mean([v["newly_uncovered_rate"] for v in views])))
        del mesh

    # SDPA hits every base gap at the reference depth by definition.
    for view in results["sdpa"]["views"]:
        n = int(base_gaps[view["azimuth_deg"]].sum())
        view["on_base_gaps"] = dict(no_hit=0, within_4_vox=n, other_depth=0)
    for result in results.values():
        views = result["views"]
        result["pooled_on_base_gaps"] = {
            k: sum(v["on_base_gaps"][k] for v in views) for k in views[0]["on_base_gaps"]
        }
    payload = dict(sample=sample, frame=dict(center=center.tolist(), extent=float(extent)),
                   frame_source=str(holes_path) if holes else "sdpa.npz",
                   azimuth_degrees=renderer.ANGLES, elevation_degrees=13, raster_size=renderer.SIZE*2,
                   output_tile_size=TILE, sdpa_interior_distance_strict_gt_px=5,
                   depth_unit="one decoder voxel at resolution 1024, positive toward the camera",
                   summary="Unweighted mean of per-view SDPA interior loss fractions. "
                           "Base gap counts pool rays across views. Other depth means abs(delta) > 4 voxels.",
                   methods=results)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    board.save(out / f"{sample}.png")
    (out / f"{sample}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print(sample, {m: f"{r['mean_newly_uncovered']:.5%}" for m, r in results.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("samples", nargs="+")
    parser.add_argument("--renderer", type=Path, default=DEFAULT_RENDERER)
    parser.add_argument("--holes", type=Path, help="Historical 0_img rays, default ../holes.json beside render_source")
    args = parser.parse_args()
    sys.path.insert(0, str(args.renderer.resolve()))
    import export_mesh_channels as renderer

    with tempfile.TemporaryDirectory() as work:
        engine = renderer.rasterizer(work)
        for sample in args.samples:
            run(args.root, sample, renderer, engine, args.holes or args.renderer.parent / "holes.json")


if __name__ == "__main__":
    main()
