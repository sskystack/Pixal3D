"""Export the exact, unfilled HR decoder triangles and check the GLB round trip."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def export(path, dst, expected):
    digest = sha(path)
    if digest != expected:
        raise ValueError(f"{path}: different mesh from the one evaluated")
    with np.load(path, allow_pickle=False) as a:
        v, f = a["vertices"], a["faces"]
    assert v.dtype == np.float32 and v.shape[1] == f.shape[1] == 3
    assert np.isfinite(v).all() and f.dtype.kind in "iu" and f.min() >= 0 and f.max() < len(v)
    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False, validate=False)
    buf = trimesh.exchange.gltf.export_glb(mesh.scene(), include_normals=False)
    del mesh
    tmp = dst.with_suffix(".tmp.glb")
    tmp.write_bytes(buf)
    del buf
    scene = trimesh.load_scene(tmp, process=False)
    assert len(scene.geometry) == 1
    check = scene.to_geometry()
    if not np.array_equal(check.vertices, v) or not np.array_equal(check.faces, f):
        raise ValueError(f"{path}: triangle or coordinate change on round trip")
    tmp.replace(dst)
    return dict(glb=dst.name, vertices=len(v), faces=len(f), bytes=dst.stat().st_size,
                sha256=sha(dst), source_sha256=digest, exact_round_trip=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Directory with pixal and refs metrics")
    p.add_argument("--flat", type=Path, help="Optional copy of mc15.npz files named <sample>.npz")
    p.add_argument("--mode", default="mc15")
    p.add_argument("--records", help="Override the directory of metric files")
    p.add_argument("--samples", nargs="+", default=["0_img", "1_img", "4_img", "10_img"])
    args = p.parse_args()
    dest = args.root / "meshes"
    dest.mkdir(exist_ok=True)
    rows = {}
    for sample in args.samples:
        folder = args.records or ("refs" if args.mode in ("bg", "tg", "sdpa") else "pixal")
        rec = json.loads((args.root / folder / f"{sample}.json").read_text())
        src = args.flat / f"{sample}.npz" if args.flat else args.root / sample / f"{args.mode}.npz"
        rows[sample] = export(src, dest / f"{sample}-{args.mode}.glb", rec["files"][args.mode]["sha256"])
        print(sample, rows[sample]["faces"], rows[sample]["sha256"], flush=True)
    name = "manifest.json" if args.mode == "mc15" else f"{args.mode}-manifest.json"
    (dest / name).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
