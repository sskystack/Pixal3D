"""Restore three skipped self K blocks at the last layer-0 call without changing the budget."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor
from bench import models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride
from pixal3d.models.sc_vaes.fdg_vae import SparseUnetVaeDecoder
from pixal3d.modules.sparse import SparseTensor
from run_neighbor import build_layout
from trace_decoder import covers, lookup, mesh_rays, world


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    cfg=json.loads((args.model/"pipeline.json").read_text())["args"]
    sc=cfg["shape_slat_sampler"]
    sampler=getattr(samplers,sc["name"])(**sc["args"])
    model=models.from_pretrained(str(args.model/cfg["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise,cond,neg=stage_input(model,"hr",args.coords,args.conditions)
    route_input=json.loads(args.trajectory.read_text())
    original=json.loads(args.decoder_trace.read_text())
    info=json.loads(args.rays.read_text())
    targets=original["targets"]
    native=executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,
                width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_=build_layout(noise.coords,native)
    last=next(r for r in route_input["routes"] if r["forward"]==20 and r["layer"]==0)
    edits={}
    for i,t in enumerate(route_input["tokens"]):
        head=last["tokens"][i][5]
        slot=head["q_block"]
        if head["top1_block"] == slot and not head["top1_kept"]:
            assert head["top1_weight"]>.999 and head["top1_block_draft_score"]==0
            drop=head["dropped_block_in_swap"]
            assert slot not in edits or edits[slot]==drop
            edits[slot]=drop
    assert edits=={173:9,138:9,91:9}
    for layer,block in enumerate(model.blocks):
        block.self_attn.draft_attention2_options={"backend":"anemoi","layer":layer,
            "sparse_config":SparseConfig(sparsity_ratio=.5),
            "quant_config":QuantConfig(int8_ratio=.75,fp16_ratio=.25)}
    states={}
    cpu_rng,gpu_rng=torch.get_rng_state(),torch.cuda.get_rng_state()
    for selected in ((),(173,),(138,),(91,),(173,138,91)):
        torch.set_rng_state(cpu_rng); torch.cuda.set_rng_state(gpu_rng)
        runner=ScoreOverride("bf16")
        swap_log=[]
        def route(scores,anchors,anchor_ids,**options):
            plan=runner.route(scores,anchors,anchor_ids,**options)
            if runner.calls!=601:
                return plan
            ids=plan.block_ids.clone()
            for add in selected:
                drop=edits[add]
                n8=int(plan.fp8_counts[0,5,add])
                n16=int(plan.fp16_counts[0,5,add])
                row=ids[0,5,add,:n8+n16]
                where=(row==drop).nonzero().flatten()
                assert len(where)==1 and not bool((row==add).any())
                slot=int(where[0])
                row[slot]=add
                assert int(row.unique().numel())==n8+n16
                swap_log.append({"q_block":add,"removed_k_block":drop,"inserted_k_block":add,
                                 "phase":"INT8/FP8" if slot<n8 else "FP16","kept_blocks":n8+n16})
            return replace(plan,block_ids=ids)
        with patch.object(executor,"materialize_ragged_2d_layout",return_value=layout), patch.object(
            executor,"sm89_h3_draft_probability",runner.score
        ), patch.object(executor,"_route_sm89_probability",route):
            result=sampler.sample(model,noise,cond=cond,neg_cond=neg,verbose=False,**sc["params"])
        assert runner.calls==630 and len(swap_log)==len(selected)
        coords,reference=torch.load(args.sdpa,map_location="cpu",weights_only=True)
        assert torch.equal(result.samples.coords.cpu(),coords)
        feats=result.samples.feats.float().cpu()
        delta=feats-reference.float()
        rec={"swaps":swap_log,"latent_relative_rmse":float(delta.square().mean().sqrt()/reference.square().mean().sqrt()),
             "local_latent_rmse":[{"coord":t["coord"],"token":t["token"],
                                   "rmse":float(delta[t["token"]].square().mean().sqrt())}
                                  for t in route_input["tokens"]]}
        print("RESCUE_SAMPLE",json.dumps(rec),flush=True)
        name=','.join(map(str,selected)) or 'control'
        states[name]=(rec,feats)
        if not selected:
            bc,bf=torch.load(args.bf16,map_location='cpu',weights_only=True)
            assert torch.equal(bc,coords) and torch.equal(bf.float(),feats)
        del result
    del model,noise,cond,neg
    torch.cuda.empty_cache()

    decoder=models.from_pretrained(str(args.model/cfg["models"]["shape_slat_decoder"])).eval().cuda()
    decoder.low_vram=True
    decoder.set_resolution(1024)
    norm=cfg["shape_slat_normalization"]
    std,mean=(torch.tensor(norm[n],device="cuda") for n in ("std","mean"))
    results={}
    for name,(rec,feats) in states.items():
        x=SparseTensor(coords=coords.cuda(),feats=feats.cuda()*std+mean)
        saved={}
        parent=SparseUnetVaeDecoder.forward
        def capture(self,*a,**kw):
            out=parent(self,*a,**kw)
            saved["final"]=out[0]
            return out
        with patch.object(SparseUnetVaeDecoder,"forward",capture):
            meshes,subs=decoder(x,return_subs=True)
        final=saved["final"]
        hits=mesh_rays(meshes[0],targets,info)
        cells=torch.tensor([t["cells"] for t in targets.values()],device="cuda",dtype=coords.dtype).reshape(-1,3)
        aligned=[lookup(obj.coords[:,1:],cells//(1024//r))
                 for r,obj in zip((64,128,256,512,1024),[*subs,final])]
        rec["decoder"]={}
        for n,(tag,target) in enumerate(targets.items()):
            sl=slice(n*4,n*4+4)
            fi,fp=aligned[-1]
            final_ids,present=fi[sl],fp[sl]
            score=final.feats[final_ids[0],3+target["axis"]].item() if present[0] else None
            emitted=bool(present.all()) and score>0
            first_fail=None
            for i,res in enumerate((64,128,256,512)):
                row,available=aligned[i]
                available_next=aligned[i+1][1]
                if not bool(available_next[sl].all()):
                    offset=(cells//(1024//(2*res))-2*(cells//(1024//res)))[sl]
                    channel=offset[:,0]+2*offset[:,1]+4*offset[:,2]
                    logs=subs[i].feats[row[sl],channel].float().tolist()
                    first_fail={"resolution":res,"logits":[ell if a else None for ell,a in zip(logs,available[sl].tolist())]}
                    break
            rec["decoder"][tag]={"hit_depth":float(hits[tag]["depth"]) if hits[tag] is not None else None,"sdpa_depth":target["depth"]["sdpa"],"ray_covered":hits[tag] is not None,"final_cells":int(present.sum()),
                "intersected_logit":score,"sdpa_quad_covers_pixel":bool(emitted and covers(
                  world(final,final_ids,decoder.voxel_margin),F.softplus(final.feats[final_ids,6]),target,info)),
                "first_failed_gate":first_fail}
        results[name]=rec
        del meshes,subs,final,x,saved
        torch.cuda.empty_cache()
        args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
        print('GEOMETRY_DONE',name,flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("model","coords","conditions","trajectory","decoder_trace","rays","sdpa","bf16","output"):
        p.add_argument("--"+name.replace("_","-"),type=Path,required=True)
    run(p.parse_args())
