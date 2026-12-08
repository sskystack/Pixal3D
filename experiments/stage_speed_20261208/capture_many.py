"""Capture official image conditions for multiple fixed-coordinate samplers."""
import argparse
import json
from pathlib import Path

import torch
from PIL import Image

import inference
from pixal3d.pipelines import Pixal3DImageTo3DPipeline, rembg


@torch.inference_mode()
def capture(args):
    cfg = json.loads(args.model.read_text())["args"]["rembg_model"]
    pipe = Pixal3DImageTo3DPipeline(models={}, low_vram=True,
                                   rembg_model=getattr(rembg, cfg["name"])(**cfg["args"]))
    pipe._device = torch.device("cuda")
    images = {}
    if args.cameras and args.cameras.exists():
        cameras = json.loads(args.cameras.read_text())
        for filename in args.images:
            name = Path(filename).stem
            with Image.open(args.work / name / "preprocessed.png") as source:
                images[name] = source.copy()
    else:
        for filename in args.images:
            name = Path(filename).stem
            with Image.open(args.image_root / filename) as source:
                images[name] = pipe.preprocess_image(source)
            images[name].save(args.work / name / "preprocessed.png")
        moge = inference.load_moge_model()
        cameras = {}
        for name in images:
            cameras[name] = inference.get_camera_params_wild_moge(
                args.work / name / "preprocessed.png", moge
            )
            print("CAMERA", name, cameras[name], flush=True)
        del moge
        torch.cuda.empty_cache()
        if args.cameras:
            args.cameras.write_text(json.dumps(cameras))
    for stage, res in (("lr", 512), ("hr", 1024)):
        if args.stage and args.stage != stage:
            continue
        encoder = inference.build_image_cond_model(inference.IMAGE_COND_CONFIGS[f"shape_{res}"])
        naf_repo = Path(torch.hub.get_dir()) / "valeoai_NAF_main"
        if encoder.use_naf_upsample and naf_repo.is_dir():
            encoder.naf_model = torch.hub.load(str(naf_repo), "naf", source="local",
                                               pretrained=True, device="cpu").eval().requires_grad_(False)
        for name, image in images.items():
            folder = args.work / name
            coords, _ = torch.load(folder / f"shape_{stage}.pt", weights_only=True)
            condition = pipe.get_proj_cond_shape(encoder, [image], coords.cuda(), **cameras[name])["cond"]
            state = {"coords": coords, "global": condition["global"].cpu(),
                     "proj": condition["proj"].feats.cpu(), "camera": cameras[name]}
            temp = folder / f"conditions_{stage}.pt.partial"
            torch.save(state, temp)
            temp.replace(folder / f"conditions_{stage}.pt")
            print("SAVED", name, stage, len(coords), tuple(state["global"].shape),
                  tuple(state["proj"].shape), flush=True)
            del condition
        del encoder
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("model", "image-root", "work"):
        parser.add_argument("--" + field, required=True, type=Path)
    parser.add_argument("--stage", choices=("lr", "hr"))
    parser.add_argument("--cameras", type=Path)
    parser.add_argument("images", nargs="+")
    capture(parser.parse_args())
