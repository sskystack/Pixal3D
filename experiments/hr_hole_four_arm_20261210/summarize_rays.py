"""Compare every arm at the exact child gate that fails first in the dynamic BF16 baseline."""
import argparse
import json
from pathlib import Path


def summarize(trace, coverage, extra):
    modes = trace["modes"]
    rays = trace["targets"]
    if extra is not None:
        name = "dynamic_dense_first"
        modes[name] = extra["modes"][name]
        for ray, target in rays.items():
            assert target["cells"] == extra["targets"][ray]["cells"]
            ref = target["replay_hits"]["sdpa"]["depth"]
            assert abs(ref-extra["targets"][ray]["replay_hits"]["sdpa"]["depth"]) < 1e-5
            target["replay_hits"][name] = extra["targets"][ray]["replay_hits"][name]
    output = {}
    for ray, target in rays.items():
        dynamic = modes["dynamic"][ray]
        first_failure = next((stage, corner, gate)
                             for stage in ("64", "128", "256", "512")
                             for corner, gate in enumerate(dynamic["stages"][stage])
                             if gate["parent_present"] and not gate["child_present"])
        stage, corner, gate = first_failure
        row = {"gate_parent_resolution":int(stage), "parent":gate["parent"], "child":gate["child"],
               "corner":corner, "pixel":target["pixel"], "arms":{}}
        for name, values in modes.items():
            data = values[ray]
            hit = target["replay_hits"][name]
            if name in coverage:
                assert (hit is not None) == coverage[name]["six_rays"][ray]
            row["arms"][name] = {
                "local_latent_rmse_at_corner": data["initial_latent_delta_rms"][corner],
                "same_child_logit": data["stages"][stage][corner]["logit"],
                "final_cells": data["final_count"], "quad_emitted":data["quad_emitted"],
                "original_quad_covers":data["same_quad_covers_pixel"],
                "first_hit_original_quad": hit and hit["hit_original_quad"],
                "depth_delta_voxels": hit and hit["depth_delta_voxels"],
            }
        output[ray]=row
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    args=parser.parse_args()
    base=args.folder
    read=lambda name:json.loads((base/name).read_text())
    extra=read("dense_first_decoder.json") if (base/"dense_first_decoder.json").is_file() else None
    (base/"rays.json").write_text(json.dumps(summarize(read("trace.json"),read("coverage.json"),extra),indent=2)+"\n")
