"""Extract per-query head 5 and aggregate head errors for the late controlled swaps."""
import gzip
import json
import math
from pathlib import Path

P = Path(__file__).resolve().parent
meta = json.loads((P/"summary.json").read_text())
late = []
for mode in meta["modes"]:
    with gzip.open(P/(mode+".json.gz"),"rt") as src:
        results=json.load(src)
    for row in results:
        for j,tag in enumerate(meta["query_order"]):
            power = row["dense_energy"]
            tot = sum(a[j] for a in power)
            def errors(r,field):
                return [math.sqrt(sum(a[j] for a in r[field])/tot),
                        math.sqrt(r[field][5][j]/power[5][j])]
            entry=dict(mode=mode,step=row["step"],layer=row["layer"],**tag,
                       qblock=meta["q_blocks"][j],h5_top1=row["dense_top1_token"][5][j],
                       h5_top1_weight=row["dense_top1_weight"][5][j],routes={})
            for name,r in row["routes"].items():
                e=entry["routes"][name] = dict(h5_self_kept=r["self_kept"][5][j],h5_mass=r["dense_mass"][5][j],
                    mean_head_mass=sum(a[j] for a in r["dense_mass"])/len(r["dense_mass"]))
                for field in ("fp32_mask_sse","mixed_sse","mixed_plus_residual_sse"):
                    e[field.replace("sse","all_head5_relrmse")]=errors(r,field)
                b = r["physical_keys_by_qblock_head"][str(entry["qblock"])][5]
                e["h5_keys_int8_fp8_fp16"]=[len(b["int8_fp8"]),len(b["fp16"])]
                e["h5_self_tier"] = "FP16" if entry["qblock"] in b["fp16"] else "INT8/FP8" if entry["qblock"] in b["int8_fp8"] else "skipped"
            late.append(entry)
(P/"query_results.json").write_text(json.dumps(late,indent=1,allow_nan=False)+"\n")
