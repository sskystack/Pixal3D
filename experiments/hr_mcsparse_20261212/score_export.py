"""Use the unchanged Pixal3D metric on final GLBs, separately from raw HR meshes."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import numpy as np
from scipy.ndimage import distance_transform_edt
from cd_audit import original, digest, write
from score_pair import compare

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"optimized_geometry_20261208"))
import export_mesh_channels as render


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("draft", type=Path)
    args=parser.parse_args()
    dest=args.root/"paired"/"natural"/"0_img"
    src=dest/"mc15"
    files=[args.root/"legacy-1208-sdpa.glb",args.draft,src/"mesh.glb"]
    run=json.loads((src/"run.json").read_text())
    assert digest(files[2])==run["glb_sha256"] and run["mode"]=="mc15"
    assert run["stages"]["lr"]["sdpa"]["features_equal"]
    assert run["stages"]["hr"]["sdpa"]["coords_equal"]
    assert run["paired"]["identical_inputs"] and run["paired"]["historical"]["features_equal"]
    hist=json.loads((args.root/"legacy-pair.json").read_text())
    assert hist["sha256"]==list(map(digest,files[:2]))
    ref=original.load_mesh(files[0])
    result=dict(scorer_sha256=digest(Path(original.__file__)),methods={})
    for m,pred in zip(("historical_draft","mc15"),files[1:]):
        numbers=original.evaluate(ref,original.load_mesh(pred),100000,128,.01,42)
        extra=hist if m=="historical_draft" else compare(files[0],pred)
        assert extra["point_to_point"]["cd_mean_unsquared"]==numbers["cd_mean_unsquared"]
        if m=="historical_draft":
            previous=json.loads((args.root/"legacy-eval.json").read_text())
            assert all(previous[k]==v for k,v in numbers.items())
        result["methods"][m]=dict(original=numbers,additional=extra)
        print(m,numbers["cd_mean_unsquared"],extra["point_to_triangles"]["cd_mean_unsquared"],
              numbers["surface_f1"],numbers["voxel_iou"],flush=True)
    del ref
    labels=("SDPA   |   reference 0_img   /   final GLB",
            "DraftAttention2   |   historical neighbor BF16   /   final GLB",
            "MC-Sparse   |   15%   /   final GLB")
    meshes=[render.load_mesh(path) for path in files]
    center,extent=render.framed(meshes[:1])
    result.update(center=center.tolist(),extent=extent,angles=render.ANGLES)
    with tempfile.TemporaryDirectory() as temp:
        engine=render.rasterizer(temp)
        pics=[[render.render(mesh,engine,render.camera(a),center,extent) for a in render.ANGLES]
              for mesh in meshes]
    for channel in ("shape","textured"):
        render.gallery([[v[channel] for v in row] for row in pics],labels,dest/f"{channel}.png",
                       [f"{a} deg" for a in render.ANGLES])
    for m,row in zip(("historical_draft","mc15"),pics[1:]):
        rates=[]
        for a,b in zip(pics[0],row):
            interior=distance_transform_edt(a["visible"])>5
            rates.append(float((interior & ~b["visible"]).sum()/interior.sum()))
        result["methods"][m].update(visible_miss=rates,mean_visible_miss=float(np.mean(rates)))
    write(dest/"comparison.json",result)
    print("Final GLB comparison passed")


if __name__=="__main__":
    main()
