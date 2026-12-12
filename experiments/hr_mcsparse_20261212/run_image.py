"""Run Pixal3D's real image -> textured GLB path with an optional HR-only override.

Unlike the controlled replay scripts, the generation path has no dependency on
previous noise/latent fixtures. Reference files are for optional checks only.
"""
import argparse
from contextlib import ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
import inference
from pipeline_mc import use_hr_mc


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(2**20), b""):
            h.update(data)
    return h.hexdigest()


def save(path, data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def compare(folder, stage, target):
    co, x=torch.load(folder/f"shape_{stage}.pt", map_location="cpu", weights_only=True)
    tc, y=torch.load(target, map_location="cpu", weights_only=True)
    same=torch.equal(co,tc)
    return dict(coords_equal=same, features_equal=same and torch.equal(x,y),
                mse=float((x-y).square().mean()) if same else None, reference_sha256=digest(target))


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--image",required=True,type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--mode",choices=["sdpa","mc15","mc42"],default="mc15")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--backend",choices=["ada","hopper","sm8x"],default="ada")
    p.add_argument("--reference",type=Path,help="Optional SDPA folder with shape_lr.pt and shape_hr.pt")
    p.add_argument("--expect-hr",type=Path,help="Optional controlled trajectory .pt")
    p.add_argument("--paired",action="store_true",help="Also sample SDPA on the identical HR inputs")
    p.add_argument("--splitk-log",type=Path,help="Pin sparse VAE choices from a previous native log")
    p.add_argument("--alternate-log",type=Path,help="Probe upsampling with another set of choices")
    args=p.parse_args()
    if args.paired and args.mode=="sdpa":
        p.error("--paired requires an MC policy")
    if args.alternate_log and not args.splitk_log:
        p.error("An alternate configuration requires --splitk-log")
    work=args.output/"natural"/args.image.stem/args.mode
    work.mkdir(exist_ok=True,parents=True)
    output=work/"mesh.glb"
    if output.exists():
        raise FileExistsError(f"Choose a new output for this run: {output}")
    torch.set_float32_matmul_precision("highest")
    orig=inference.init_pipeline
    report=dict(image=args.image.name, image_sha256=digest(args.image), mode=args.mode,
                seed=args.seed, resolution=1024, low_vram=True, device=torch.cuda.get_device_name(), stages={})
    with ExitStack() as stack:
        def init(*a,**kw):
            pipe=orig(*a,**kw)
            dense_sample=pipe.shape_slat_sampler.sample
            if args.splitk_log:
                from pair_image import pin_splitk
                pin_splitk(stack,pipe,args.splitk_log,args.alternate_log,report)
            if args.mode!="sdpa":
                report["mc"]=stack.enter_context(use_hr_mc(
                    pipe, density=int(args.mode[2:])/100,backend=args.backend))
            sampler=pipe.shape_slat_sampler
            orig_sample=sampler.sample
            names={id(pipe.models[f"shape_slat_flow_model_{res}"]):stage
                   for stage,res in [("lr",512),("hr",1024)]}

            @wraps(orig_sample)
            def capture(model,noise,*a,**kw):
                stage=names[id(model)]
                if stage in report["stages"]:
                    raise RuntimeError("Duplicate shape stage")
                if args.paired and stage=="hr":
                    from pair_image import dense_pair
                    report["paired"]=dense_pair(dense_sample,model,noise,a,kw,work)
                    if args.reference:
                        report["paired"]["historical"]=compare(work/"matched_sdpa",stage,args.reference/f"shape_{stage}.pt")
                    print("MATCHED_SDPA",report["paired"].get("historical"),flush=True)
                torch.cuda.synchronize()
                start=time.perf_counter()
                out=orig_sample(model,noise,*a,**kw)
                torch.cuda.synchronize()
                t=time.perf_counter()-start
                x=out.samples
                assert len(out.pred_x_t)==12 and torch.equal(x.coords,noise.coords)
                assert torch.isfinite(x.feats).all()
                torch.save((x.coords.cpu(),x.feats.float().cpu()),work/f"shape_{stage}.pt")
                report["stages"][stage]=dict(tokens=len(x.coords),seconds=t)
                if args.reference:
                    report["stages"][stage]["sdpa"]=compare(work,stage,args.reference/f"shape_{stage}.pt")
                if args.paired and stage=="hr":
                    from pair_image import inputs
                    assert inputs(noise,kw)==report["paired"]["inputs"]
                    report["paired"]["identical_inputs"]=True
                    report["paired"]["mc_vs_sdpa"]=compare(work,stage,work/"matched_sdpa"/"shape_hr.pt")
                if args.expect_hr and stage=="hr":
                    report["replay"]=compare(work,stage,args.expect_hr)
                save(work/"progress.json",report)
                print("NATURAL",stage,report["stages"][stage],report.get("replay"),flush=True)
                return out

            stack.enter_context(patch.object(sampler,"sample",capture))
            return pipe

        stack.enter_context(patch.object(inference,"init_pipeline",init))
        start=time.perf_counter()
        inference.run_inference(image_path=str(args.image),output_path=str(output),
            model_path=str(args.model),seed=args.seed,resolution=1024,low_vram=True)
        torch.cuda.synchronize()
        report["elapsed_s"]=time.perf_counter()-start
    assert output.is_file() and len(report["stages"])==2
    if args.mode!="sdpa":
        assert len(report["mc"])==1 and report["mc"][0]["calls"]==630
    report.update(glb_sha256=digest(output),bytes=output.stat().st_size,
                  peak_allocated=torch.cuda.max_memory_allocated())
    save(work/"run.json", report)
    print("NATURAL_OK",output,report["glb_sha256"],flush=True)


if __name__=="__main__":
    main()
