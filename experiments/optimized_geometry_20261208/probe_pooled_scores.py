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
    def audit(q,k,qmax,kmax,*,maxpool_weight):
        actual = scorer.score(q,k,qmax,kmax,maxpool_weight=maxpool_weight)
        if scorer.calls not in (570,600):
            return actual
        step = {570:11,600:12}[scorer.calls]
        w = float(maxpool_weight)
        raw = [z[0,5] for z in scoring.score_variants(q,k,qmax,kmax,w)]
        rounded = [z.bfloat16().float() for z in raw]
        p = [z.softmax(-1) for z in rounded]
        blend = (1-w)*p[0]+w*p[1]
        live = actual[0,5]
        assert torch.equal(blend.bfloat16().float(), live)
        def mixlog(pair):
            x,y = [z.double().log_softmax(-1) for z in pair]
            return torch.logaddexp(x+math.log1p(-w), y+math.log(w))
        logmix = mixlog(rounded)
        rawmix = mixlog(raw)
        for b in (173,138,91):
            row = dict(step=step,block=b,maxpool_weight=w,fp32_mix=float(blend[b,b]),bf16_mix=float(live[b,b]),
                       pooled_raw_log_rank=rank(rawmix,b),rounded_log_rank=rank(logmix,b),fp32_mix_rank=rank(blend,b),
                       bf16_global_rank=rank(live,b),log10_pooled_score=float(logmix[b,b])/math.log(10))
            for label,r,z,prob in zip(('mean','max'),raw,rounded,p):
                lp=z.double().log_softmax(-1)
                row[label]=dict(raw_logit=float(r[b,b]),bf16_logit=float(z[b,b]),row_max=float(z[b].max()),
                                fp32_probability=float(prob[b,b]),log10_probability=float(lp[b,b])/math.log(10),
                                global_log_rank=rank(lp,b))
            rows.append(row)
        return actual
    for i,blk in enumerate(model.blocks):
        blk.self_attn.draft_attention2_options=dict(backend='anemoi',layer=i,sparse_config=t.SparseConfig(sparsity_ratio=.5),quant_config=t.QuantConfig(int8_ratio=.75,fp16_ratio=.25))
    with ExitStack() as stack:
        for name,fn in [('materialize_ragged_2d_layout',lambda *args,**kw:layout),('sm89_h3_draft_probability',audit),('_route_sm89_probability',scorer.route)]:
            stack.enter_context(patch.object(t.executor,name,fn))
        out=sampler.sample(model,noise,cond=cond,neg_cond=neg,verbose=False,**sc['params'])
    coords,latent=torch.load(a.bf16,map_location='cpu',weights_only=True)
    assert len(rows)==6 and scorer.calls==630 and torch.equal(out.samples.coords.cpu(),coords) and torch.equal(out.samples.feats.cpu(),latent)
    a.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for n in ('model','coords','conditions','bf16','output'):
        p.add_argument('--'+n,type=Path,required=True)
    run(p.parse_args())
