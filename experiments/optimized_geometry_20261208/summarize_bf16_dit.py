"""Summarize first divergence and controlled block-rescue attention replays."""
import argparse
import json
from math import sqrt
from pathlib import Path


def summarize(data):
    features={(x["forward"],x["layer"],x["stage"]):x for x in data["model_features"]}
    forwards=data["forwards"]
    probes={}
    for item in data["routes"]:
        f,i=item["forward"],item["layer"]
        buckets=item["tokens"]
        per_token=[]
        for heads in buckets:
            denominator=sum(x["dense_energy"] for x in heads)
            def relrmse(field):
                return sqrt(sum(x[field] for x in heads)/denominator) if denominator else None
            worst=max(heads,key=lambda h:h["mask_sse"])
            worst_lost=max(heads,key=lambda h:h["largest_missed_mass"] or 0)
            per_token.append({
                "retained_dense_mass":sum(x["retained_dense_mass"] for x in heads)/len(heads),
                "missed_top1_heads":sum(not x["top1_kept"] for x in heads),
                "relative_rmse_mask":relrmse("mask_sse"),
                "relative_rmse_native":relrmse("mixed_sse"),
                "relative_rmse_numeric":relrmse("numeric_sse"),
                "relative_rmse_rescued":relrmse("rescued_sse"),
                "dominant_head":worst,"largest_missed_head":worst_lost,
            })
        probes[f,i]=per_token
    tokens=[]
    for n,token in enumerate(data["tokens"]):
        earliest=next((s,l,stage,features[f,l,stage]["rmse"][n])
                      for f,(s,branch,_) in enumerate(forwards) for l in range(30)
                      for stage in ("self_input","self_output","block_output")
                      if features[f,l,stage]["rmse"][n]>0)
        table=[]
        for f in (0,1,2,10,20):
            s,branch,time=forwards[f]
            for l in (0,14,29):
                if (f,l) not in probes:
                    continue
                table.append({"forward":f,"layer":l,"step":s,"branch":branch,"t":time,
                    "self_input_rmse":features[f,l,"self_input"]["rmse"][n],
                    "self_output_rmse":features[f,l,"self_output"]["rmse"][n],
                    "block_output_rmse":features[f,l,"block_output"]["rmse"][n],
                    **probes[f,l][n]})
        max_route=max((p[n]["relative_rmse_mask"],f,l) for (f,l),p in probes.items())[1:]
        max_probe=probes[max_route][n]
        tokens.append({**token,"earliest":earliest,
            "update_rmse":[d["rmse"][n] for d in data["latent_by_step"]],
            "peak_route_error":{"forward":max_route[0],"layer":max_route[1],
                               "step":forwards[max_route[0]][0],"branch":forwards[max_route[0]][1],**max_probe},
            "selected_probes":table})
    return {"earliest_qkv_max_abs_diff":data["earliest_qkv_max_abs_diff"],
            "historical_latent_exact":data["historical_latent_exact"],
            "historical_latent_max_abs_diff":data["historical_latent_max_abs_diff"],
            "tokens":tokens}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(summarize(json.loads(a.source.read_text())),indent=2,allow_nan=False)+"\n")
