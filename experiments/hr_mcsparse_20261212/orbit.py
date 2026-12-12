"""Recheck raw mesh coverage around the object, with 36 fixed camera azimuths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image, features
from visuals import load_mesh, render

ANGLES = list(range(5,360,10))  # Includes all three original cameras
METHODS = ("sdpa","bg","mc15","cache50","mc42")


def one(root, sample):
    dst = root/"orbit"/sample
    dst.mkdir(exist_ok=True, parents=True)
    source = root/sample
    records = [json.loads((root/"show"/f"{sample}-{k}.json").read_text())
               for k in ("main","frozen","budget")]
    center=np.asarray(records[0]["center"])
    extent=records[0]["extent"]
    metrics={k:v for x in records for k,v in x["methods"].items()}
    ext="webp" if features.check("webp") else "png"
    out=dict(sample=sample, angles=ANGLES, elevation=13, extent=extent, center=center.tolist(),
             size=render.SIZE, format=ext, methods={})
    targets=[]
    bases=[]
    with tempfile.TemporaryDirectory() as tmp:
        ctx=render.rasterizer(tmp)
        for mode in METHODS:
            mesh=load_mesh(source/(mode+".npz"))
            rows=[]
            with np.load(source/"cache"/(mode+".npz")) as prior:
                original_depth=prior["depth"]
                original_pixels=prior["shape"]
            for j,az in enumerate(ANGLES):
                frame=render.render(mesh,ctx,render.camera(az),center,extent)
                shape=frame["shape"]
                depth=frame["depth"]
                if az in render.ANGLES:
                    k=render.ANGLES.index(az)
                    assert np.array_equal(depth,original_depth[k])
                    assert np.array_equal(np.asarray(shape),original_pixels[k])
                if mode=="sdpa":
                    targets.append((depth,distance_transform_edt(np.isfinite(depth))>5))
                ref,inside=targets[j]
                missing=inside & ~np.isfinite(depth)
                if mode=="bg":
                    bases.append(missing)
                near=np.zeros_like(inside)
                near[inside]=np.abs(ref[inside]-depth[inside])*1024<=4
                count=int(inside.sum())
                rate=float(missing.sum()/count)
                if az in render.ANGLES:
                    assert abs(rate-metrics[mode]["rates"][k]) < 1.e-12
                name=f"{mode}-{az}"
                shape.save(dst/f"{name}.{ext}", lossless=True, method=3)
                with Image.open(dst/f"{name}.{ext}") as image:
                    assert np.array_equal(np.asarray(image),np.asarray(shape))
                if mode!="sdpa":
                    side=render.SIZE
                    small=missing.reshape(side,2,side,2).any(axis=(1,3))
                    Image.fromarray(small).save(dst/f"{name}-mask.png")
                rows.append(dict(az=az, count=count, missing=int(missing.sum()), rate=rate,
                                 depth_out=int((inside & ~near).sum()),
                                 restored=int(near[bases[j]].sum()) if mode!="sdpa" else 0))
            out["methods"][mode]=rows
            print("ORBIT",sample,mode,"rate",float(np.mean([r["rate"] for r in rows])),flush=True)
            del mesh
    temp=dst/"summary.tmp"
    temp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
    temp.replace(dst/"summary.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("samples",nargs="+")
    p.add_argument("--jobs",type=int,default=2)
    a=p.parse_args()
    with ProcessPoolExecutor(max_workers=min(a.jobs,len(a.samples))) as workers:
        jobs=[workers.submit(one,a.root,s) for s in a.samples]
        for job in jobs:
            job.result()
    print("ORBIT_OK",flush=True)
