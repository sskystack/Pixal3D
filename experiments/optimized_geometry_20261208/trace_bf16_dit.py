"""Trace the actual trajectory and BF16 DraftMap routes of the hole-associated tokens."""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import torch
from anemoi.layers.attention import QuantConfig, SparseConfig
from anemoi.layers.attention.mpa import executor
from analyze_morton import route_mask
from bench import models, samplers, stage_input
from bench_fp32_draftmap import ScoreOverride
from pixal3d.modules.sparse.attention import modules as attention
from run_neighbor import build_layout


def mapping(trace, coords):
    by_coord = {}
    for label, item in trace["modes"]["sdpa"].items():
        for gate in item["stages"]["64"]:
            by_coord.setdefault(tuple(gate["parent"]), set()).add(label)
    indexed = {tuple(p):i for i,p in enumerate(coords[:,1:].tolist())}
    rows = [{"coord":xyz,"token":indexed[xyz],"holes":sorted(names)} for xyz,names in by_coord.items()]
    tokens = torch.tensor([r["token"] for r in rows],device=coords.device)
    return rows,tokens


def masked_attention(logits, mask, values):
    active = mask.any(-1,keepdim=True)
    scores = logits.masked_fill(~mask,-torch.inf).masked_fill(~active,0.)
    return (scores.softmax(-1)*active) @ values


def audit(qkv, native_out, plan, options, tokens, block_id, xyz):
    q,k,v = [x.transpose(0,1).float().contiguous() for x in qkv]
    h,l,d = q.shape
    b = int(plan.fp8_counts.shape[-1])
    scores, actual = options
    ids, int8, fp16 = actual
    mask = route_mask(ids,int8+fp16,b)
    logical = route_mask(plan.block_ids,plan.fp8_counts+plan.fp16_counts,b)
    assert torch.equal(mask,logical)
    logits = (q[:,tokens] @ k.transpose(-1,-2)) * d**-.5
    probabilities = logits.softmax(-1)
    dense = probabilities @ v
    selected = mask[:,block_id[tokens]]
    selected_tokens = selected[:,:,block_id]
    sparse = masked_attention(logits,selected_tokens,v)
    mixed = native_out[tokens].transpose(0,1).float()
    masses = torch.zeros((h,len(tokens),b),device=q.device).scatter_add_(
        -1,block_id.expand(h,len(tokens),l),probabilities)
    max_key = probabilities.argmax(-1)
    max_missed = masses.masked_fill(selected,-1).argmax(-1)
    swap_out = masses.masked_fill(~selected,2.).argmin(-1)
    have_keep = selected.any(-1)
    can_swap = have_keep & (~selected).any(-1)
    candidate = selected.clone()
    head_dims,token_dims = torch.where(can_swap)
    candidate[head_dims,token_dims,swap_out[can_swap]] = False
    candidate[head_dims,token_dims,max_missed[can_swap]] = True
    assert torch.equal(candidate.sum(-1),selected.sum(-1))
    oracle = masked_attention(logits,candidate[:,:,block_id],v)
    power = dense.square().sum(-1)
    mask_error = (dense-sparse).square().sum(-1)
    mixed_error = (dense-mixed).square().sum(-1)
    numeric_error = (sparse-mixed).square().sum(-1)
    rescue_error = (dense-oracle).square().sum(-1)
    results = []
    for t, token in enumerate(tokens.tolist()):
        qblock = int(block_id[token])
        hd = []
        for a in range(h):
            top = int(max_key[a,t])
            top_block = int(block_id[top])
            miss = int(max_missed[a,t])
            omitted = bool(can_swap[a,t])
            hd.append({
                "head":a,"q_block":qblock,"kept_blocks":int(selected[a,t].sum()),
                "retained_dense_mass":float(masses[a,t,selected[a,t]].sum()),
                "top1_token":top,"top1_coord":xyz[top].tolist(),
                "top1_weight":float(probabilities[a,t,top]),"top1_block":top_block,
                "top1_kept":bool(selected[a,t,top_block]),"self_block_kept":bool(selected[a,t,qblock]),
                "top1_block_dense_mass":float(masses[a,t,top_block]),
                "top1_block_draft_score":float(scores[0,a,qblock,top_block]),
                "largest_missed_block":miss if omitted else None,
                "largest_missed_mass":float(masses[a,t,miss]) if omitted else None,
                "dropped_block_in_swap":int(swap_out[a,t]) if omitted else None,
                "dense_energy":float(power[a,t]),"mask_sse":float(mask_error[a,t]),
                "mixed_sse":float(mixed_error[a,t]),"numeric_sse":float(numeric_error[a,t]),
                "rescued_sse":float(rescue_error[a,t]),
            })
        results.append(hd)
    return results


class Capture:
    def __init__(self, tokens, coords, cond, neg, layout, candidate):
        self.tokens = tokens
        self.coords = coords
        self.cond = cond
        self.neg = neg
        self.layout = layout
        self.candidate = candidate
        self.features = {}
        self.timing = []
        self.routes = {}
        self.qkv_first = {}
        self.step = 0
        self.last_t = None
        self.layer = None
        self.scorer = ScoreOverride("bf16")
        self.current = None
        self.materialized = None

    def sample(self,x):
        return x.feats[self.tokens].detach().float().cpu()

    def model_entry(self, _, inputs):
        x,time,cond = inputs[:3]
        assert cond is self.cond or cond is self.neg
        assert torch.equal(x.coords,self.coords)
        time = float(time[0])
        if time != self.last_t:
            self.step += 1
            self.last_t = time
        branch = "positive" if cond is self.cond else "negative"
        self.timing.append((self.step,branch,time))
        self.fwd = len(self.timing)-1
        self.features[self.fwd,-1,"model_input"] = self.sample(x)

    def self_pre(self, i, _, inputs):
        self.layer = i
        self.features[self.fwd,i,"self_input"] = self.sample(inputs[0])

    def save_output(self,i,stage,_,inputs,out):
        self.features[self.fwd,i,stage] = self.sample(out)

    def wants_probe(self):
        return self.layer==0 or (self.layer in (14,29) and self.step in (1,6,12))

    def probe_dense(self, real, *args, **kwargs):
        out = real(*args,**kwargs)
        if len(args)==1 and self.layer==0 and self.step==1:
            self.qkv_first[self.fwd]=tuple(x.detach().cpu() for x in args[0].feats.unbind(1))
        return out

    def routed(self,real,qkv,*,operands=None,**kwargs):
        self.current = None
        self.materialized = None
        out = real(qkv,operands=operands,**kwargs)
        if self.wants_probe():
            parts = operands if operands is not None else qkv.feats.unbind(1)
            if self.layer==0 and self.step==1:
                self.qkv_first[self.fwd]=tuple(x.detach().cpu() for x in parts)
            scores,plan = self.current
            self.routes[self.fwd,self.layer] = audit(
                parts,out.feats,plan,(scores,self.materialized),self.tokens,
                self.layout.inverse//64,self.coords[:,1:])
        return out

    def pick(self,scores,anchors,anchor_ids,**kwargs):
        result = self.scorer.route(scores,anchors,anchor_ids,**kwargs)
        if self.wants_probe():
            self.current=scores,result
        return result

    def materialize(self,real,*args,**kwargs):
        result=real(*args,**kwargs)
        if self.wants_probe():
            self.materialized=result
        return result

    def install(self,stack,model):
        hooks=[model.register_forward_pre_hook(self.model_entry),
               model.register_forward_hook(partial(self.save_output,-1,"model_output"))]
        for i,block in enumerate(model.blocks):
            hooks.append(block.self_attn.register_forward_pre_hook(partial(self.self_pre,i)))
            hooks.append(block.self_attn.register_forward_hook(partial(self.save_output,i,"self_output")))
            hooks.append(block.register_forward_hook(partial(self.save_output,i,"block_output")))
        for hook in hooks:
            stack.callback(hook.remove)
        if self.candidate:
            for name,fn in (
                ("materialize_ragged_2d_layout",lambda *a,**kw:self.layout),
                ("sm89_h3_draft_probability",self.scorer.score),
                ("_route_sm89_probability",self.pick),
                ("sm89_h3_materialize_route",partial(self.materialize,executor.sm89_h3_materialize_route)),
            ):
                stack.enter_context(patch.object(executor,name,fn))
            stack.enter_context(patch.object(attention,"draft_attention2",partial(self.routed,attention.draft_attention2)))
        else:
            stack.enter_context(patch.object(attention,"sparse_scaled_dot_product_attention",
                                            partial(self.probe_dense,attention.sparse_scaled_dot_product_attention)))


@torch.inference_mode()
def run(args):
    torch.set_float32_matmul_precision("highest")
    c=json.loads((args.model/"pipeline.json").read_text())["args"]
    sc=c["shape_slat_sampler"]
    sampler=getattr(samplers,sc["name"])(**sc["args"])
    model=models.from_pretrained(str(args.model/c["models"]["shape_slat_flow_model_1024"])).eval().cuda()
    torch.manual_seed(42)
    noise,cond,neg=stage_input(model,"hr",args.coords,args.conditions)
    info,tokens=mapping(json.loads(args.holes.read_text()),noise.coords)
    native=executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,
              width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_=build_layout(noise.coords,native)
    cpu_rng,gpu_rng=torch.get_rng_state(),torch.cuda.get_rng_state()
    arms=[]
    for name,reference in (("sdpa",args.sdpa),("bf16",args.bf16)):
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        candidate=name=="bf16"
        for i,block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options = {"backend":"anemoi","layer":i,
                "sparse_config":SparseConfig(sparsity_ratio=.5),
                "quant_config":QuantConfig(int8_ratio=.75,fp16_ratio=.25)} if candidate else None
        cap=Capture(tokens,noise.coords,cond,neg,layout,candidate)
        with ExitStack() as stack:
            cap.install(stack,model)
            result=sampler.sample(model,noise,cond=cond,neg_cond=neg,verbose=False,**sc["params"])
        assert len(cap.timing)==21 and len(result.pred_x_t)==12 and len(cap.qkv_first)==2
        assert not candidate or (cap.scorer.calls==630 and len(cap.routes)==31)
        coords,latent=torch.load(reference,map_location="cpu",weights_only=True)
        assert torch.equal(result.samples.coords.cpu(),coords)
        reference_delta=float((result.samples.feats.cpu().float()-latent.float()).abs().max())
        exact=reference_delta==0
        print("TRAJECTORY",name,"historical_latent_max_abs_diff",reference_delta,flush=True)
        arms.append((cap,[cap.sample(x) for x in result.pred_x_t],exact,reference_delta))
    (a,a_latent,a_exact,a_diff),(b,b_latent,b_exact,b_diff)=arms
    assert a.timing==b.timing and set(a.features)==set(b.features)
    first_qkv={str(f):[float((x.float()-y.float()).abs().max()) for x,y in zip(a.qkv_first[f],b.qkv_first[f])]
               for f in (0,1)}
    def compare(base,test):
        delta=(base-test).square().mean(-1).sqrt()
        return {"rmse":delta.tolist(),"relative_rmse":(delta/base.square().mean(-1).sqrt().clamp_min(1e-10)).tolist()}
    features=[{"forward":f,"layer":i,"stage":stage,**compare(a.features[f,i,stage],v)}
              for (f,i,stage),v in b.features.items()]
    payload={"tokens":info,"forwards":a.timing,"earliest_qkv_max_abs_diff":first_qkv,
             "model_features":features,"latent_by_step":[compare(x,y) for x,y in zip(a_latent,b_latent)],
             "routes":[{"forward":f,"layer":i,"tokens":rows} for (f,i),rows in b.routes.items()],
             "historical_latent_exact":[a_exact,b_exact],"historical_latent_max_abs_diff":[a_diff,b_diff]}
    args.output.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
    print("DIT_TRACE_DONE",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("model","coords","conditions","holes","sdpa","bf16","output"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
