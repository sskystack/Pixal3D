"""Interleaved, paired HR-only latency. Regenerate routes and MC metadata each trial."""
import argparse
from contextlib import ExitStack
import gc
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch
import torch
from factor import (MODEL, WORK, models, samplers, stage_input, attention, dump, build_layout,
                    executor, full_precision_tiles, ScoreOverride, SparseConfig, QuantConfig)
from pixal_mc import POLICIES, install


def draft(stack, model, x):
    native=executor.materialize_ragged_2d_layout(x.coords.device,frames=1,height=1,
                 width=len(x.coords),logical_block=64,enable_anchors=False)
    neighbor,_=build_layout(x.coords,native)
    for i,block in enumerate(model.blocks):
        stack.enter_context(patch.object(block.self_attn,'draft_attention2_options',
           dict(backend='anemoi',layer=i,sparse_config=SparseConfig(sparsity_ratio=.5),
                quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))))
    scorer=ScoreOverride('bf16')
    stack.enter_context(patch.object(executor,'sm89_h3_draft_probability',scorer.score))
    stack.enter_context(patch.object(executor,'_route_sm89_probability',scorer.route))
    return stack.enter_context(full_precision_tiles(neighbor))


def trial(mode, model, sc, x, c, n, work):
    sampler=getattr(samplers, sc['name'])(**sc['args'])
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    with ExitStack() as stack:
        if mode=='bg':
            counts=draft(stack,model,x)
        elif mode!='sdpa':
            ctrl=stack.enter_context(install(model,sampler,attention,POLICIES[mode],x.feats.size(0)))
        else:
            assert all(b.self_attn.draft_attention2_options is None for b in model.blocks)
        events=[]
        original=sampler.sample_once
        def measured(*a,**kw):
            start_ev=torch.cuda.Event(enable_timing=True)
            end_ev=torch.cuda.Event(enable_timing=True)
            start_ev.record()
            out=original(*a,**kw)
            end_ev.record()
            events.append((start_ev,end_ev))
            return out
        stack.enter_context(patch.object(sampler,'sample_once',measured))
        torch.cuda.synchronize()
        setup=time.perf_counter()-start
        tt=time.perf_counter()
        res=sampler.sample(model,x,cond=c,neg_cond=n,verbose=False,**sc['params'])
        torch.cuda.synchronize()
        wall=time.perf_counter()-tt
        peak=torch.cuda.max_memory_allocated()
        if mode=='bg':
            assert counts==[630,630]
        elif mode!='sdpa':
            ctrl.finish()
    co,h=torch.load(work/(mode+'.pt'),weights_only=True,map_location='cpu')
    y=res.samples.feats.float().cpu()
    assert torch.equal(co,res.samples.coords.cpu()) and torch.isfinite(y).all()
    # Never silently benchmark another path.
    err=float((y-h).square().mean())
    assert err==0, (mode,err)
    step_ms=[a.elapsed_time(b) for a,b in events]
    assert len(step_ms)==12 and min(step_ms)>0
    return dict(mode=mode,setup_s=setup,hr_s=wall,total_s=wall+setup,peak_bytes=peak,replay_mse=err,
                step_ms=step_ms,first_s=step_ms[0]/1000,reuse_phase_s=sum(step_ms[1:])/1000)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('sample')
    p.add_argument('--modes',nargs='+',default=['sdpa','mc15','bg'])
    p.add_argument('--rounds',type=int,default=3)
    args=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    s=args.sample
    x,c,n=stage_input(model,'hr',WORK/'results'/s/'sdpa',WORK/'sparse-fixed-fixtures'/s)
    work=args.root/s
    rows=[]
    result=dict(sample=s,n=len(x.coords),device=torch.cuda.get_device_name(),
                modes=args.modes,rounds=args.rounds,rows=rows)
    for r in range(-1,args.rounds):
        i=max(0,r)%len(args.modes)
        for m in args.modes[i:]+args.modes[:i]:
            row=trial(m,model,cfg['shape_slat_sampler'],x,c,n,work)
            row.update(warmup=r<0,trial=r)
            rows.append(row)
            print('TRIAL',r,m,round(row['hr_s'],3),round(row['total_s'],3),row['replay_mse'],flush=True)
            dump(work/'timing-partial.json',result)
    result['medians']={m:{k:statistics.median(z[k] for z in rows if z['mode']==m and not z['warmup'])
                          for k in ('hr_s','total_s','peak_bytes','first_s','reuse_phase_s')} for m in args.modes}
    dump(work/'timing.json',result)
    print('MEDIAN',result['medians'],flush=True)


if __name__=='__main__':
    main()
