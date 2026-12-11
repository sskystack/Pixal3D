"""Make a per-step six-view comparison and a side-view overview."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
import trimesh


def measure_latents(directory, hole_tokens):
    ref = torch.load(directory / "sdpa.pt", map_location="cpu", weights_only=True)
    test = torch.load(directory / "bf16.pt", map_location="cpu", weights_only=True)
    assert torch.equal(ref["coords"], test["coords"]) and ref["time"] == test["time"]
    errors = test["x0"] - ref["x0"]
    step_mse = errors.square().mean(dim=(1, 2))
    local = errors[:, hole_tokens].square().mean(dim=-1).sqrt()
    return [dict(step=i+1, t=t, t_next=t_next, mse=float(step_mse[i]),
                 relative_rmse=float(step_mse[i].sqrt()/ref["x0"][i].square().mean().sqrt()),
                 hole_token_rmse=local[i].tolist()) for i, (t, t_next) in enumerate(ref["time"])]


def main(raw, out, renderer_dir, diagnostics):
    sys.path.insert(0, str(renderer_dir))
    from export_mesh_channels import ANGLES, BACKGROUND, SIZE, camera, font, gallery, rasterizer, render

    frame = json.loads((diagnostics / "HR_BF16_SUBDIVISION_TRACE_20261210/holes.json").read_text())
    hole_rows = json.loads((diagnostics / "HR_BF16_DIT_HOLE_TRACE_SM89_20261210/summary.json").read_text())["tokens"]
    hole_rows = [{key: row[key] for key in ("coord", "token", "holes")} for row in hole_rows]
    token_ids = [row["token"] for row in hole_rows]
    rows = measure_latents(raw, token_ids)
    center, extent = np.asarray(frame["center"]), frame["extent"]
    basis = [camera(angle) for angle in ANGLES]
    steps_dir = out / "steps"
    steps_dir.mkdir(parents=True, exist_ok=True)
    side_views = []
    with TemporaryDirectory() as temp:
        engine = rasterizer(temp)
        for row in rows:
            number = row["step"]
            paired_views = {}
            row["geometry"] = {}
            for mode in ("sdpa", "bf16"):
                with np.load(raw / f"{mode}-{number:02}.npz") as data:
                    mesh = trimesh.Trimesh(vertices=data["vertices"] * [-1, 1, -1],
                                           faces=data["faces"], process=False)
                assert len(mesh.faces) and len(mesh.vertices), (mode, number)
                paired_views[mode] = [render(mesh, engine, view, center, extent) for view in basis]
                observed = paired_views[mode][1]["visible"]
                row["geometry"][mode] = dict(
                    vertices=len(mesh.vertices), faces=len(mesh.faces),
                    historical_rays={key: bool(observed[item["pixel"][1], item["pixel"][0]])
                                     for key, item in frame["targets"].items()})
            gallery(
                [[view["shape"] for view in paired_views[mode]] for mode in ("sdpa", "bf16")],
                ("SDPA  |  x0 prediction", "Neighbor blocks + BF16 scores  |  x0 prediction"),
                steps_dir / f"step-{number:02}.png",
                (f"Step {number:02}  |  t={row['t']:.4f}  |  25°", "115° (side)", "215°"),
            )
            side_views.append(tuple(paired_views[mode][1]["shape"] for mode in ("sdpa", "bf16")))
            print("RENDERED", number, flush=True)

    tile, gap, title, card = 221, 17, 59, 264
    sheet = Image.new("RGB", (2*gap+4*(2*tile+gap), title+3*card+gap), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 9), "HR Shape | 12 predicted x0 meshes | 0_img", font=font(24), fill=(20, 35, 54))
    draw.text((gap+1, 37), "Fixed side camera (115°) · left: SDPA · right: neighbor blocks + BF16 scoring",
              font=font(15), fill=(68, 82, 99))
    for i, (row, views) in enumerate(zip(rows, side_views)):
        x = gap + (i % 4) * (2*tile+gap)
        y = title + (i // 4) * card
        draw.text((x+3, y+2), f"Step {i+1:02}  |  t={row['t']:.4f}  |  latent MSE {row['mse']:.3f}",
                  font=font(17), fill=(20, 35, 54))
        for j, view in enumerate(views):
            sheet.paste(view.resize((tile, tile), Image.Resampling.LANCZOS), (x+j*tile, y+26))
        draw.line((x, y+26+tile, x+2*tile, y+26+tile), fill=(208, 217, 229))
    sheet.save(out / "overview-side.png")
    (out / "diagnostics.json").write_text(json.dumps(dict(
        capture=json.loads((raw / "capture.json").read_text()),
        historical_tokens=hole_rows, steps=rows), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("raw", "out", "renderer_dir", "diagnostics"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    main(args.raw, args.out, args.renderer_dir, args.diagnostics)
