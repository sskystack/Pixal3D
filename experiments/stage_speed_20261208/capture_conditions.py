"""Recreate image conditions on the official active voxel coordinates."""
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
    with Image.open(args.image) as source:
        image = pipe.preprocess_image(source)
    image_file = args.output / "preprocessed.png"
    image.save(image_file)
    moge = inference.load_moge_model()
    camera = inference.get_camera_params_wild_moge(image_file, moge)
    print("CAMERA", camera, flush=True)
    del moge
    torch.cuda.empty_cache()
    for stage, res in (("lr", 512), ("hr", 1024)):
        coords, _ = torch.load(args.coords / f"shape_{stage}.pt", weights_only=True)
        encoder = inference.build_image_cond_model(inference.IMAGE_COND_CONFIGS[f"shape_{res}"])
        condition = pipe.get_proj_cond_shape(encoder, [image], coords.cuda(), **camera)["cond"]
        state = {"coords": coords, "global": condition["global"].cpu(),
                 "proj": condition["proj"].feats.cpu(), "camera": camera}
        torch.save(state, args.output / f"conditions_{stage}.pt")
        print("SAVED", stage, len(coords), tuple(state["global"].shape), tuple(state["proj"].shape),
              flush=True)
        del encoder, condition
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("model", "image", "coords", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    capture(parser.parse_args())
