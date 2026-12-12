"""Record x0 at every HR step and cross the state history with the current predictor."""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from run_sparse_only import full_precision_tiles
from test_routes import (ROOT, WORK, MODEL, ScoreOverride, SparseConfig, QuantConfig,
    attention, executor, models, samplers, build_layout, route_mask, stage_input,
    errors, SparseTensor)

PREV = Path('/tmp/zhouchongtian-pixal-hr-x0-1212')

def dump(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

class Observe:
    def __init__(self, layout):
        self.layout = layout
        self.blocks = layout.inverse.long()//64
        self.b = layout.counts.numel()
        self.scorer = ScoreOverride('bf16')
        self.pack = executor.sm89_h3_materialize_route
        self.attn = attention.draft_attention2
        self.scan = []
        self.diags = []
        self.subset = torch.randperm(len(self.blocks),generator=torch.Generator().manual_seed(1212))[:64].cuda()
        self.mode = ''
        self.step = 0

    def materialize(self,*a,**kw):
        self.current = self.pack(*a,**kw)
        return self.current

    def route(self,scores,anc,anc_ids,**kw):
        plan = self.scorer.route(scores,anc,anc_ids,**kw)
        if self.layer != 0:
            return plan
        ids = plan.block_ids
        count = plan.fp8_counts + plan.fp16_counts
        raw = route_mask(ids,count,self.b)[5]
        missing = (~raw.diag()).nonzero().flatten()
        changed = self.mode in ('sh','dh')
        if changed:
            assert self.step in (10,11,12)
            if len(missing):
                assert raw[missing].any(-1).all()
                drop = scores[0,5].masked_fill(~raw,torch.inf)[missing].argmin(-1)
                ids = ids.clone()
                rows = ids[0,5,missing]
                slots = torch.arange(ids.size(-1),device=ids.device)
                valid = slots[None] < count[0,5,missing,None]
                where = (rows==drop[:,None]) & valid
                assert (where.sum(-1)==1).all()
                ids[0,5,missing,where.long().argmax(-1)] = missing.to(ids.dtype)
                plan = replace(plan,block_ids=ids)
                after = route_mask(ids,count,self.b)[5]
                assert after.diag().all() and torch.equal(after.sum(-1),raw.sum(-1))
        self.diags.append(dict(mode=self.mode, step=self.step, branch=self.branch,
            missing_before=missing.tolist(), zero_scores=int((scores[0,5].diag()[missing]==0).sum()),
            swaps=len(missing) if changed else 0))
        return plan

    def call(self,qkv,*,operands=None,**kw):
        self.layer=kw['layer']
        out = self.attn(qkv,operands=operands,**kw)
        if self.mode=='ss':
            ids,lo,hi = self.current
            mask = route_mask(ids,lo+hi,self.b)
            parts=operands if operands is not None else qkv.feats.unbind(1)
            self.scan.append((self.step,self.branch,self.layer,errors(parts,out.feats,mask,self.blocks,self.subset)))
        return out

    def attach(self,model,cond,neg,stack):
        def entry(_,args):
            assert args[2] is cond or args[2] is neg
            self.branch = 'pos' if args[2] is cond else 'neg'
        stack.callback(model.register_forward_pre_hook(entry).remove)
        for obj,key,fn in [(executor,'sm89_h3_draft_probability',self.scorer.score),
                           (executor,'_route_sm89_probability',self.route),
                           (executor,'sm89_h3_materialize_route',self.materialize),
                           (attention,'draft_attention2',self.call)]:
            stack.enter_context(patch.object(obj,key,fn))
        self.count = stack.enter_context(full_precision_tiles(self.layout))

@torch.inference_mode()
def sample(dst,cfg):
    sc=cfg['shape_slat_sampler']
    sampler=getattr(samplers,sc['name'])(**sc['args'])
    model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    torch.manual_seed(42)
    noise,c,n=stage_input(model,'hr',WORK/'results/0_img/sdpa',WORK/'sparse-fixed-fixtures/0_img')
    native=executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,
             width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_=build_layout(noise.coords,native)
    obs=Observe(layout)
    def policy(sparse):
        for i,b in enumerate(model.blocks):
            b.self_attn.draft_attention2_options=dict(backend='anemoi',layer=i,
                sparse_config=SparseConfig(sparsity_ratio=.5),
                quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25)) if sparse else None

    original=sampler.sample_once
    getpred=sampler._get_model_prediction
    times=[]
    states={}
    values={}
    counts={}
    def predict(model,state,t,*a,**kw):
        x0,eps,v=getpred(model,state,t,*a,**kw)
        expect=(1-sampler.sigma_min)*state.feats-(sampler.sigma_min+(1-sampler.sigma_min)*t)*v.feats
        assert torch.equal(x0.feats,expect)
        assert torch.equal(x0.coords,noise.coords)
        assert torch.isfinite(x0.feats).all()
        values[obs.mode,obs.step]=[f.feats.float().cpu() for f in (state,v,x0)]
        return x0,eps,v
    def step(model,state,*args,**kwargs):
        obs.step+=1
        states[obs.mode,obs.step]=state
        if obs.mode=='dd':
            times.append((args,kwargs.copy()))
        else:
            assert args[:2]==times[obs.step-1][0][:2]
        return original(model,state,*args,**kwargs)
    with ExitStack() as stack:
        obs.attach(model,c,n,stack)
        stack.enter_context(patch.object(sampler,'_get_model_prediction',predict))
        for mode in ('dd','ss','sd','ds','sh','dh'):
            obs.mode=mode
            obs.step=0
            policy(mode[1]!='d')
            before=obs.scorer.calls
            if mode in ('dd','ss'):
                with patch.object(sampler,'sample_once',step):
                    result=sampler.sample(model,noise,cond=c,neg_cond=n,verbose=False,**sc['params'])
                assert obs.step==12
                xs=torch.stack([s.feats.float().cpu() for s in result.pred_x_0])
                if mode=='dd':
                    old=torch.load(PREV/'sdpa.pt',map_location='cpu',weights_only=True)
                    assert torch.equal(noise.coords.cpu(),old['coords'])
                    assert torch.equal(xs,old['x0']) and torch.equal(old['euler_final'],result.samples.feats.cpu())
                else:
                    assert len(obs.scan)==630
                    np.savez_compressed(dst/'results/scan.npz',query_ids=obs.subset.cpu().numpy(),
                        steps=[z[0] for z in obs.scan],branches=[z[1] for z in obs.scan],
                        layers=[z[2] for z in obs.scan],squares=np.array([z[3] for z in obs.scan]))
                torch.save(result.samples.feats.float().cpu(),dst/(mode+'-final.pt'))
            else:
                for k in ([12] if mode[1]=='h' else range(1,13)):
                    obs.step=k
                    args,kwargs=times[k-1]
                    original(model,states[mode[0]*2,k],*args,**kwargs)
                    assert torch.equal(values[mode,k][0],values[mode[0]*2,k][0])
            counts[mode]=obs.scorer.calls-before
            assert counts[mode]==dict(d=0,s=630,h=30)[mode[1]]
            assert obs.count==[obs.scorer.calls]*2
            print('VERIFIED', mode, 'count',counts[mode],'FP16-only cumulative',obs.count,flush=True)
            selected = [12] if mode.endswith('h') else list(range(1,13))
            packed={name:torch.stack([values[mode,k][j] for k in selected]) for j,name in enumerate(('state','v','x0'))}
            torch.save(dict(**packed,steps=selected,coords=noise.coords.cpu()),dst/(mode+'.pt'))
            if mode in ('ss','dd','sd','ds'):
                np.savez_compressed(dst/'results'/(mode+'-predictions.npz'),
                                    **{k:v.numpy() for k,v in packed.items()})
    assert torch.equal(values['dd',1][2],values['sd',1][2])
    assert torch.equal(values['ss',1][2],values['ds',1][2])
    diag={(r['mode'],r['step'],r['branch']):r for r in obs.diags}
    for a,b in [('sh','ss'),('dh','ds')]:
        assert diag[a,12,'pos']['missing_before']==diag[b,12,'pos']['missing_before']
    dump(dst/'results/capture.json',dict(sample='0_img',seed=42,n=len(noise.coords),
       sigma_min=sampler.sigma_min,times=[list(a[:2]) for a,kw in times],
       sdpa_x0_exact=True,direct_formula_exact=True,all_fp16_calls=obs.count[0],routes=counts,
       keep_fraction=0.5,layout='26-neighbor 64',score='bf16',diags=obs.diags))
    print('DONE_CAPTURE',flush=True)

@torch.inference_mode()
def decode(dst,cfg):
    model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_decoder'])).eval().cuda()
    model.low_vram=True
    model.set_resolution(1024)
    std,mean=[torch.tensor(cfg['shape_slat_normalization'][k],device='cuda') for k in ('std','mean')]
    for mode in ('ss','sh','dh','sd','ds'):
        data=torch.load(dst/(mode+'.pt'),map_location='cpu',weights_only=True)
        coords=data['coords'].cuda()
        for k,latent in zip(data['steps'],data['x0']):
            name=dst/f'{mode}-{k:02}.npz'
            if name.is_file():
                continue
            if k==1 and mode in ('sd','ds'):
                name.symlink_to(dst/('dd-01.npz' if mode=='sd' else 'ss-01.npz'))
                continue
            mesh=model(SparseTensor(coords=coords,feats=latent.cuda()*std+mean))[0]
            v,f=mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy()
            assert len(f) and np.isfinite(v).all()
            tmp=name.with_suffix('.tmp.npz')
            np.savez(tmp,vertices=v,faces=f)
            tmp.replace(name)
            print('MESH',mode,k,len(v),len(f),flush=True)
            del mesh
    print('DONE_MESH',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dir',type=Path)
    dst=p.parse_args().dir.resolve()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    (dst/'results').mkdir(exist_ok=True,parents=True)
    if not (dst/'results/capture.json').exists():
        sample(dst,cfg)
    gc.collect()
    torch.cuda.empty_cache()
    decode(dst,cfg)
