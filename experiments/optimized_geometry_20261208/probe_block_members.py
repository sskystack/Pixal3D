"""Invoke with the trace_dit.py arguments; --output receives only this probe."""
import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import math
import torch
import trace_bf16_dit as t
import bench_fp32_draftmap as scoring

def rank(matrix, b):
    flat = matrix.flatten()
    i = b * matrix.shape[-1] + b
    return 1 + int((flat > flat[i]).sum()) + int((flat[:i] == flat[i]).sum())

@torch.inference_mode()
def run(a):
    torch.set_float32_matmul_precision('highest')
    cfg = json.loads((a.model/'pipeline.json').read_text())['args']
    sc = cfg['shape_slat_sampler']
    sampler = getattr(t.samplers, sc['name'])(**sc['args'])
    model = t.models.from_pretrained(str(a.model/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    torch.manual_seed(42)
    noise,cond,neg = t.stage_input(model,'hr',a.coords,a.conditions)
    native = t.executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_ = t.build_layout(noise.coords,native)
    scorer = t.ScoreOverride('bf16')
    rows = []
    live = {}
    original_attention = t.attention.draft_attention2
    def score(q,k,qmax,kmax,*,maxpool_weight):
        out=scorer.score(q,k,qmax,kmax,maxpool_weight=maxpool_weight)
        if scorer.calls in (570,600):
            live["scores"]=out[0,5].detach()
        return out
    def routed(qkv,*,operands=None,**kw):
        out=original_attention(qkv,operands=operands,**kw)
        if scorer.calls not in (571,601):
            return out
        step={571:11,601:12}[scorer.calls]
        q,k,v = operands if operands is not None else qkv.feats.unbind(1)
        q,k=(x[:,5].float().contiguous() for x in (q,k))
        block=layout.inverse//64
        approx=live.pop("scores")
        nb=approx.shape[0]
        points=(173,138,91,189)
        grouped={b:[] for b in points}
        # True block importance = average over valid queries of token-level dense softmax mass.
        block_sum=q.new_zeros((nb,nb))
        for lo in range(0,len(q),192):
            qi=torch.arange(lo,min(lo+192,len(q)),device=q.device)
            pr=((q[qi]@k.T)*(q.shape[-1]**-.5)).softmax(-1)
            mass=q.new_zeros((len(qi),nb)).scatter_add_(1,block.expand(len(qi),-1),pr)
            block_sum.index_add_(0,block[qi],mass)
            for b in points:
                live_q=(block[qi]==b)
                if live_q.any():
                    ix=qi[live_q]; own=mass[live_q,b]; top=mass[live_q].argmax(-1)
                    grouped[b].extend(zip(ix.tolist(),own.tolist(),top.tolist(),pr[live_q].argmax(-1).tolist()))
        counts=block.bincount(minlength=nb)
        truth=block_sum/counts[:,None]
        for b in points:
            g=grouped[b]; vals=[x[1] for x in g]
            best=int(approx[b].argmax())
            rows.append(dict(step=step,block=b,n=len(g),q_members=g,mean=sum(vals)/len(vals),
                minimum=min(vals),maximum=max(vals),above_50=sum(x>.5 for x in vals),
                above_99=sum(x>.99 for x in vals),own_top1=sum(x[2]==b for x in g),
                token_top1_is_self=sum(x[0]==x[3] for x in g),
                true_rank_in_row=1+int((truth[b]>truth[b,b]).sum()),
                draft_probability=float(approx[b,b]),draft_rank_global=rank(approx,b),
                draft_topblock=best,draft_top_score=float(approx[b,best]),true_mass_draft_top=float(truth[b,best])))
        return out
    for i,blk in enumerate(model.blocks):
        blk.self_attn.draft_attention2_options=dict(backend='anemoi',layer=i,sparse_config=t.SparseConfig(sparsity_ratio=.5),quant_config=t.QuantConfig(int8_ratio=.75,fp16_ratio=.25))
    with ExitStack() as stack:
        for name,fn in [('materialize_ragged_2d_layout',lambda *args,**kw:layout),('sm89_h3_draft_probability',score),('_route_sm89_probability',scorer.route)]:
            stack.enter_context(patch.object(t.executor,name,fn))
        stack.enter_context(patch.object(t.attention,"draft_attention2",routed))
        out=sampler.sample(model,noise,cond=cond,neg_cond=neg,verbose=False,**sc['params'])
    coords,latent=torch.load(a.bf16,map_location='cpu',weights_only=True)
    assert len(rows)==8 and scorer.calls==630 and torch.equal(out.samples.coords.cpu(),coords) and torch.equal(out.samples.feats.cpu(),latent)
    a.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for n in ('model','coords','conditions','bf16','output'):
        p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())
