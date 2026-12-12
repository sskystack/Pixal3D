"""Match MC's dense first step and first block in neighbor BF16 DraftAttention2.

The warm, step and layer series are dynamic without residuals. The cache
series freezes the original routes and adds the BF16 dense-minus-sparse
difference from step 1. Retained tiles always use the same FP16 kernel.
"""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import time
from unittest.mock import patch
import torch
from factor import (MODEL, WORK, models, samplers, stage_input, load_ref, attention,
                    dump, decode, build_layout, executor, full_precision_tiles,
                    SparseConfig, QuantConfig, ScoreOverride, unpack)


def run(model, sc, base, s, modes):
    work=base/s
    x,c,neg=stage_input(model,'hr',WORK/'results'/s/'sdpa',WORK/'sparse-fixed-fixtures'/s)
    coords,ref=load_ref(s,'sdpa')
    assert torch.equal(x.coords.cpu(),coords)
    n=len(coords)
    native=executor.materialize_ragged_2d_layout(x.coords.device,frames=1,height=1,
           width=n,logical_block=64,enable_anchors=False)
    layout,_=build_layout(x.coords,native)
    sizes=layout.counts.long()
    draft=attention.draft_attention2
    for m in modes:
        if (work/f'{m}.json').exists() and (work/f'{m}.pt').exists():
            continue
        scorer=ScoreOverride('bf16')
        sampler=getattr(samplers,sc['name'])(**sc['args'])
        orig=sampler.sample_once
        frac=int(m[-2:])/100
        step=calls=full=0
        stats=[]
        cached=m.startswith('cache')
        anchor=m.startswith(('step','warm','cache'))
        first_layer=m.startswith(('layer','warm'))
        plans,corrections={},{}
        key=None
        def score(*a,**kw):
            return None if cached and step>1 else scorer.score(*a,**kw)
        def take(*args,**kwargs):
            nonlocal step
            step+=1
            y=orig(*args,**kwargs)
            assert calls==30*(2*min(step,9)+max(0,step-9))
            return y
        def enter(qkv,*,operands=None,**kw):
            nonlocal calls,full,key
            assert calls%30==kw['layer']
            branch=calls//30-2*min(step-1,9)-max(0,step-10)
            assert branch in (0,1) and (step<=9 or branch==0)
            key=(branch,kw['layer'])
            calls+=1
            if (step==1 and anchor) or (kw['layer']==0 and first_layer):
                full+=1
                q,k,v=operands if operands is not None else qkv.feats.unbind(1)
                out=torch.nn.functional.scaled_dot_product_attention(
                    *[t.transpose(0,1).unsqueeze(0) for t in (q,k,v)])
                dense=out.squeeze(0).transpose(0,1).contiguous()
                if cached:
                    assert key not in corrections and step==1
                    sparse=draft(qkv,operands=operands,**kw)
                    assert dense.dtype==sparse.feats.dtype==torch.bfloat16
                    corrections[key]=dense-sparse.feats
                return qkv.replace(dense)
            sparse=draft(qkv,operands=operands,**kw)
            if cached:
                return sparse.replace(sparse.feats+corrections[key])
            return sparse
        def route(*a,**kw):
            if cached and step>1:
                plan=plans[key]
            else:
                plan=scorer.route(*a,**kw)
                if cached:
                    assert key not in plans
                    plans[key]=plan
            mask,count=unpack(plan)
            pairs=(mask[0]*sizes[None,:,None]*sizes[None,None,:]).sum()
            stats.append(torch.stack([pairs,(count==0).sum(),count.sum(),
                                      (mask.sum(-1)!=count).sum()]))
            return plan
        with ExitStack() as stack:
            for i,block in enumerate(model.blocks):
                stack.enter_context(patch.object(block.self_attn,'draft_attention2_options',
                    dict(layer=i,backend='anemoi',sparse_config=SparseConfig(sparsity_ratio=1-frac),
                         quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))))
            stack.enter_context(patch.object(executor,'sm89_h3_draft_probability',score))
            stack.enter_context(patch.object(executor,'_route_sm89_probability',route))
            counts=stack.enter_context(full_precision_tiles(layout))
            stack.enter_context(patch.object(attention,'draft_attention2',enter))
            stack.enter_context(patch.object(sampler,'sample_once',take))
            print('BEGIN',s,m,flush=True)
            torch.cuda.synchronize()
            start=time.perf_counter()
            res=sampler.sample(model,x,cond=c,neg_cond=neg,verbose=False,**sc['params'])
            torch.cuda.synchronize()
            sec=time.perf_counter()-start
        nfull=60*int(anchor)+21*int(first_layer)-2*int(anchor and first_layer)
        nsparse=630-nfull
        ncal=60 if cached else 0
        nexec=nsparse+ncal
        assert (step,calls,full,scorer.calls)==(12,630,nfull,60 if cached else nsparse)
        assert counts==[nexec,nexec] and len(stats)==nexec
        assert len(plans)==len(corrections)==ncal
        allstats=torch.stack(stats)
        total,z,blocks,bad=allstats[ncal:].sum(0).tolist()
        extra=allstats[:ncal,0].sum().item()/(n*n*12*630)
        assert not allstats[:ncal,3].sum().item()
        assert bad==0
        h=res.samples.feats.float().cpu()
        assert torch.isfinite(h).all() and torch.equal(res.samples.coords.cpu(),coords)
        frac_actual=total/(n*n*12*nsparse)
        info=dict(mode=m,sample=s,n=n,calls=calls,full=full,fp16_calls=counts[0],empty=z,
                  sparse_rows=nsparse*12*len(sizes),selected_blocks=blocks,selected_fraction=frac_actual,
                  attention_pair_ratio=(full+nsparse*frac_actual)/630,flow_s=sec,score_calls=scorer.calls,
                  calibration_pair_ratio=extra,calibrations=ncal,residual_entries=len(corrections),
                  mse=float((h-ref).square().mean()),rel_rmse=float((h-ref).norm()/ref.norm()))
        torch.save((coords,h),work/f'{m}.pt')
        dump(work/f'{m}.json',info)
        print('RESULT',s,m,'MSE',info['mse'],'empty',z,'ratio',info['attention_pair_ratio'],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',choices=['warm15','warm50','step50','layer50','cache15','cache50'],default=['warm50','warm15'])
    p.add_argument('--decode',action='store_true')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    if not a.decode:
        model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        for s in a.samples:
            run(model,cfg['shape_slat_sampler'],a.root,s,a.modes)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    decode(cfg,a.root,a.samples,a.modes)
    print('FINISHED',flush=True)


if __name__=='__main__':
    main()
