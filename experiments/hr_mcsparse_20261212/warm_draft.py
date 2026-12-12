"""Match MC's dense first step and first block in neighbor BF16 DraftAttention2.

Separate control for the warm-up schedule. No residual, cached route, new
ranking or fallback. Keep the original sparse FP16 arithmetic. Count actual
token pairs and empty rows for the ragged 64-token block layout.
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
        def take(*args,**kwargs):
            nonlocal step
            step+=1
            y=orig(*args,**kwargs)
            assert calls==30*(2*min(step,9)+max(0,step-9))
            return y
        def enter(qkv,*,operands=None,**kw):
            nonlocal calls,full
            assert calls%30==kw['layer']
            calls+=1
            if step==1 or kw['layer']==0:
                full+=1
                q,k,v=operands if operands is not None else qkv.feats.unbind(1)
                out=torch.nn.functional.scaled_dot_product_attention(
                    *[t.transpose(0,1).unsqueeze(0) for t in (q,k,v)])
                return qkv.replace(out.squeeze(0).transpose(0,1).contiguous())
            return draft(qkv,operands=operands,**kw)
        def route(*a,**kw):
            plan=scorer.route(*a,**kw)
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
            stack.enter_context(patch.object(executor,'sm89_h3_draft_probability',scorer.score))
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
        assert (step,calls,full,scorer.calls)==(12,630,79,551)
        assert counts==[551,551] and len(stats)==551
        total,z,blocks,bad=torch.stack(stats).sum(0).tolist()
        assert bad==0
        h=res.samples.feats.float().cpu()
        assert torch.isfinite(h).all() and torch.equal(res.samples.coords.cpu(),coords)
        frac_actual=total/(n*n*12*551)
        info=dict(mode=m,sample=s,n=n,calls=calls,full=full,fp16_calls=counts[0],empty=z,
                  sparse_rows=551*12*len(sizes),selected_blocks=blocks,selected_fraction=frac_actual,
                  attention_pair_ratio=(79+551*frac_actual)/630,flow_s=sec,
                  mse=float((h-ref).square().mean()),rel_rmse=float((h-ref).norm()/ref.norm()))
        torch.save((coords,h),work/f'{m}.pt')
        dump(work/f'{m}.json',info)
        print('RESULT',s,m,'MSE',info['mse'],'empty',z,'ratio',info['attention_pair_ratio'],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',choices=['warm15','warm50'],default=['warm50','warm15'])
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
