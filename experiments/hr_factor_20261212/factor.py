"""Full HR trajectories. G and U control per-row quotas. T scores are diagnostic."""
import argparse
import gc
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from trace_x0 import (MODEL,WORK,SparseConfig, QuantConfig, attention,executor,models,samplers,
                      SparseTensor,build_layout,stage_input,full_precision_tiles)
from test_routes import load_ref
from bench_fp32_draftmap import (ScoreOverride,phase_route,probabilities,score_variants,
                                bf16_probabilities)
from mass import true_mass

PREV=Path('/tmp/zhouchongtian-hr-x0-split-1212')
MODES=('bg','bu','tg','tu','tt','log','self','full','replay','tg_live','lg','lu','native',
       'safe','tsafe','tt75','bg75','self75','e_bg','e_tg','e_bu','e_tu','e_tt','e_self','e_sdpa',
       'ntt','tbf','flog','nmin')

def dump(path,data):
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)

def order_mask(score,num):
    order=score.argsort(dim=-1,descending=True,stable=True)
    idx=torch.arange(score.size(-1),device=score.device)
    return torch.zeros_like(score,dtype=torch.bool).scatter_(-1,order,idx<num[...,None])

def flat(score,k):
    return order_mask(score.flatten(-2),torch.full(score.shape[:-2],k,device=score.device)).reshape_as(score)

def unpack(plan):
    counts=plan.fp8_counts+plan.fp16_counts
    ids=plan.block_ids.long()
    active=torch.arange(ids.shape[-1],device=ids.device)<counts[...,None]
    mask=torch.zeros((*counts.shape,counts.shape[-1]+1),dtype=torch.bool,device=ids.device)
    mask.scatter_(-1,ids.masked_fill(~active,counts.shape[-1]),True)
    return mask[...,:-1],counts

class Factor:
    def __init__(self,layout,mode,quota=None):
        self.layout=layout
        self.mode=mode
        self.b=layout.counts.numel()
        self.saved=quota
        self.native=attention.draft_attention2
        self.scorer=ScoreOverride('bf16')
        self.calls=0
        self.quotas=[]
        self.stats=[]
        self.checks=[]
        self.qkv=None
        self.step=0
        self.audits=[]
        self.floor=[]
        self.iq=torch.randperm(len(layout.inverse),generator=torch.Generator().manual_seed(1212))[:64].cuda()
        self.blocks=layout.inverse.long()//64
        self.counts=layout.counts.long()
    def enter(self,qkv,*,operands=None,**kw):
        self.layer=kw['layer']
        self.qkv=operands if operands is not None else qkv.feats.unbind(1)
        return self.native(qkv,operands=operands,**kw)
    def score(self,q,k,qmax,kmax,*,maxpool_weight):
        m,x=score_variants(q,k,qmax,kmax,maxpool_weight)
        if self.mode=='flog':
            return probabilities(m,x,maxpool_weight,log=True)
        if self.mode in ('log','lg','lu'):
            return probabilities(m.bfloat16().float(),x.bfloat16().float(),maxpool_weight,log=True)
        return bf16_probabilities(m,x,maxpool_weight)
    def audit(self,b,t,uniform,k):
        # Same Q/K/V, identical dense reference, no intervention in the baseline.
        bg=flat(b,k)
        masks={'bg':bg,'bu':order_mask(b,uniform),'tg':order_mask(t,bg.sum(-1)),
               'tu':order_mask(t,uniform),'tt':flat(t,k)}
        q,key,v=self.qkv
        ix=self.iq
        logits=(q[ix].transpose(0,1).float()@key.transpose(0,1).float().transpose(-1,-2))*(q.shape[-1]**-.5)
        value=v.transpose(0,1).float()
        dense=logits.softmax(-1)@value
        all_err=[]
        for name,mask in masks.items():
            valid=mask[0][:,self.blocks[ix]][:,:,self.blocks]
            sparse=logits.masked_fill(~valid,-torch.inf).softmax(-1).nan_to_num()@value
            missed=(t*(~mask)).sum(-1)[0]
            all_err.append(torch.stack([(sparse-dense).square().sum((1,2)),dense.square().sum((1,2)),
                 (missed*self.counts).sum(-1)/self.counts.sum(),(~mask[0].diagonal(dim1=-2,dim2=-1)).sum(-1),
                 (~mask[0].any(-1)).sum(-1)],dim=-1))
        self.audits.append((self.calls,self.step,self.layer,torch.stack(all_err)))
    def route(self,scores,anc,anc_ids,**kw):
        assert anc is anc_ids is None and self.layer==self.calls%30
        b=self.b
        n16,n8,n4=executor._route_counts(b*b,sparsity_ratio=kw['sparsity_ratio'],
            nvfp4_ratio=0.,fp8_ratio=kw['int8_ratio'],fp16_ratio=kw['fp16_ratio'])
        k=n16+n8
        assert n4==0
        self.k=k
        uniform=(torch.arange(b,device=scores.device)<k%b).long()+k//b
        uniform=uniform.expand(scores.shape[:-1])
        audit=self.mode=='bg' and self.layer in (0,1,8,15,23,26,28,29)
        token=self.mode in ('tg','tu','tt','tg_live','tsafe','tt75','ntt','tbf')
        if token or audit:
            check=(self.calls==0 or (self.step in (6,8,12) and self.layer==0))
            t,err=true_mass(*self.qkv[:2],self.layout,check)
            if check:
                self.checks.append([self.calls,err])
            if audit:
                self.audit(scores,t,uniform,k)
        ranking=t if token else scores
        if self.mode=='tbf':
            ranking=t.bfloat16().float()
        requested=None
        if self.mode in ('tg','replay','lg','safe','tsafe','tbf'):
            requested=self.saved[self.calls]
        elif self.mode in ('tu','bu','lu'):
            requested=uniform
        elif self.mode=='tg_live':
            requested=flat(scores,k).sum(-1)
        if requested is not None:
            choosing=ranking
            if self.mode in ('safe','tsafe'):
                choosing=ranking.clone()
                choosing.diagonal(dim1=-2,dim2=-1).fill_(2.)
            selected=order_mask(choosing,requested)
            ranking=ranking.masked_fill(~selected,-torch.inf)
        elif self.mode in ('self','self75'):
            ranking=scores.clone()
            ranking.diagonal(dim1=-2,dim2=-1).fill_(2.)
        elif self.mode=='nmin' and self.calls==570:
            before=flat(scores,k)
            empty=~before.any(-1)
            assert int(empty.sum())==15 and self.step==11 and self.layer==0
            best=scores.argmax(-1,keepdim=True)
            # Prioritize each row's winner. With a stable sort the original
            # winners stay in, and the lowest surplus slots fund the 15 additions.
            protected=scores.clone().scatter_(-1,best,2.)
            selected=flat(protected,k)
            added=selected&~before
            assert torch.equal(added.sum(-1),empty.long())
            assert int((before&~selected).sum())==15
            assert selected.any(-1).all()
            ranking=scores.masked_fill(~selected,-torch.inf)
            self.floor=dict(added=added.nonzero().tolist(),removed=(before&~selected).nonzero().tolist())
        plan=phase_route(ranking,self.scorer.router,kw)
        used,count=unpack(plan)
        mismatch=(used.sum(-1)!=count).sum()+(count.sum(-1)!=k).sum()
        if requested is not None:
            mismatch=mismatch+(count!=requested).sum()+(used!=selected).sum()
        elif self.mode=='nmin' and self.calls==570:
            mismatch=mismatch+(used!=selected).sum()
        elif audit:
            mismatch=mismatch+(used!=flat(scores,k)).sum()
        diag=used.diagonal(dim1=-2,dim2=-1)
        if self.mode in ('self','self75','safe','tsafe'):
            mismatch=mismatch+(~diag).sum()
        alive=used[0].long()
        pairs=(alive*self.counts[None,None,:]*self.counts[None,:,None]).sum()
        self.stats.append(torch.stack([mismatch,(count==0).sum(),(~diag).sum(),
              (~diag[0,5]).sum(),pairs, count.min(), count.max(), (~torch.isfinite(scores)).sum()]))
        self.quotas.append(count.to(torch.int16))
        self.calls+=1
        return plan
    def install(self,stack):
        for obj,key,fn in [(executor,'sm89_h3_draft_probability',self.score),
                           (executor,'_route_sm89_probability',self.route),
                           (attention,'draft_attention2',self.enter)]:
            stack.enter_context(patch.object(obj,key,fn))
        self.counter=stack.enter_context(full_precision_tiles(self.layout))

def dense_tail(model,sc,x,c,n,work,mode,ref):
    # Recreate exactly the sampler's time/guidance kwargs. Resume *after* step 9.
    from types import SimpleNamespace
    sampler=getattr(samplers,sc['name'])(**sc['args'])
    for block in model.blocks:
        block.self_attn.draft_attention2_options=None
    params=[]
    def collect(model,state,*args,**kw):
        params.append((args,kw))
        return SimpleNamespace(pred_x_prev=state,pred_x_0=state)
    with patch.object(sampler,'sample_once',collect):
        sampler.sample(model,x,cond=c,neg_cond=n,verbose=False,**sc['params'])
    assert len(params)==12
    if mode=='sdpa':
        state=x
        start=0
    else:
        coords,state9=torch.load(work/f'{mode}-after9.pt',map_location='cpu',weights_only=True)
        assert torch.equal(coords,x.coords.cpu())
        state=x.replace(state9.cuda())
        start=9
    for args,kw in params[start:]:
        state=sampler.sample_once(model,state,*args,**kw).pred_x_prev
    h=state.feats.float().cpu()
    assert torch.isfinite(h).all()
    if mode=='sdpa':
        assert torch.equal(h,ref)
    torch.save((x.coords.cpu(),h),work/f'e_{mode}.pt')
    data=dict(mode='e_'+mode,start=start,mse=float((h-ref).square().mean()))
    print('TAIL',work.name,data,flush=True)
    dump(work/f'e_{mode}.json',data)

def sample(model,sc,base,sample_id,modes):
    work=base/sample_id
    work.mkdir(exist_ok=True,parents=True)
    x,c,n=stage_input(model,'hr',WORK/'results'/sample_id/'sdpa',WORK/'sparse-fixed-fixtures'/sample_id)
    coords,ref=load_ref(sample_id,'sdpa')
    assert torch.equal(x.coords.cpu(),coords)
    if not (work/'sdpa.pt').exists():
        torch.save((coords,ref),work/'sdpa.pt')
    else:
        old=torch.load(work/'sdpa.pt',map_location='cpu',weights_only=True)
        assert torch.equal(coords,old[0]) and torch.equal(ref,old[1])
    native=executor.materialize_ragged_2d_layout(x.coords.device,frames=1,height=1,width=len(coords),
                                                 logical_block=64,enable_anchors=False)
    neighbor,_=build_layout(x.coords,native)
    layout=neighbor
    print('CASE',sample_id,len(coords),len(layout.counts),layout.counts.min().item(),flush=True)
    for requested in modes:
        if (work/f'{requested}.json').exists():
            continue
        is_tail=requested.startswith('e_')
        mode=requested[2:] if is_tail else requested
        if is_tail and (mode=='sdpa' or (work/f'{mode}-after9.pt').exists()):
            dense_tail(model,sc,x,c,n,work,mode,ref)
            continue
        layout=native if mode in ('native','ntt','nmin') else neighbor
        start=time.monotonic()
        sampler=getattr(samplers,sc['name'])(**sc['args'])
        for i,block in enumerate(model.blocks):
            block.self_attn.draft_attention2_options=dict(backend='anemoi',layer=i,
                  sparse_config=SparseConfig(sparsity_ratio=0. if mode=='full' else (.25 if mode.endswith('75') else .5)),
                  quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
        saved=torch.load(work/'quota.pt',map_location='cuda',weights_only=True) if mode in ('tg','lg','replay','safe','tsafe','tbf') else None
        a=Factor(layout,mode,saved)
        orig=sampler.sample_once
        def take(model,state,*args,**kw):
            a.step+=1
            o=orig(model,state,*args,**kw)
            if mode=='nmin' and a.step==9:
                prev=torch.load(work/'native-after9.pt',map_location='cpu',weights_only=True)
                assert torch.equal(o.pred_x_prev.feats.cpu(),prev[1])
            if a.step==9:
                torch.save((x.coords.cpu(),o.pred_x_prev.feats.cpu()),work/f'{mode}-after9.pt')
            if a.step in (1,6,9,12):
                print('STEP',sample_id,mode,a.step,round(time.monotonic()-start,2),flush=True)
            return o
        with ExitStack() as stack:
            a.install(stack)
            stack.enter_context(patch.object(sampler,'sample_once',take))
            res=sampler.sample(model,x,cond=c,neg_cond=n,verbose=False,**sc['params'])
        assert a.step==12 and a.calls==630 and a.counter==[630,630],(a.step,a.calls,a.counter)
        h=res.samples.feats.float().cpu()
        assert torch.isfinite(h).all()
        stats=torch.stack(a.stats).cpu().numpy()
        assert not stats[:,0].any() and not stats[:,-1].any(),stats.max(0)
        if is_tail:
            assert torch.equal(h,torch.load(work/f'{mode}.pt',map_location='cpu',weights_only=True)[1])
            dense_tail(model,sc,x,c,n,work,mode,ref)
            continue
        if mode=='bg':
            if sample_id=='0_img':
                assert torch.equal(h,torch.load(PREV/'ss-final.pt',weights_only=True,map_location='cpu'))
            torch.save(torch.stack(a.quotas).cpu(),work/'quota.pt')
            np.savez_compressed(work/'audit.npz',steps=[x[1] for x in a.audits],
                layers=[x[2] for x in a.audits],calls=[x[0] for x in a.audits],
                values=torch.stack([x[3] for x in a.audits]).cpu().numpy())
        if mode=='replay':
            assert torch.equal(h,torch.load(work/'bg.pt',weights_only=True,map_location='cpu')[1])
        if mode=='full':
            assert a.k==a.b*a.b and (stats[:,5]==a.b).all()
        info=dict(mode=mode,sample=sample_id,n=len(coords),b=a.b,k=a.k,fp16_calls=a.calls,
            budget_or_mask_errors=int(stats[:,0].sum()),empty=int(stats[:,1].sum()),
            missed_self=int(stats[:,2].sum()),last_h5=int(stats[600,3]),
            mean_token_fraction=float(stats[:,4].mean()/(12*len(coords)**2)),
            mse=float((h-ref).square().mean()),checks=a.checks)
        if mode=='nmin':
            pre=np.load(work/'native-stats.npz')['counts']
            assert np.array_equal(stats[:570],pre[:570]) and a.floor
            assert int(stats[570,1])==0
            info['floor']=a.floor
        torch.save((coords,h),work/f'{mode}.pt')
        np.savez_compressed(work/f'{mode}-stats.npz',counts=stats)
        dump(work/f'{mode}.json',info)
        print('RESULT',json.dumps(info),round(time.monotonic()-start,1),flush=True)

def decode(cfg,base,samples,modes):
    dec=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_decoder'])).eval().cuda()
    dec.set_resolution(1024)
    dec.low_vram=True
    std,mean=[torch.tensor(cfg['shape_slat_normalization'][name],device='cuda') for name in ('std','mean')]
    for s in samples:
        work=base/s
        targets=modes if all(m.startswith('e_') for m in modes) else ['sdpa',*modes]
        for m in targets:
            dest=work/f'{m}.npz'
            if dest.exists() or m in ('replay','e_sdpa'): continue
            co,h=torch.load(work/f'{m}.pt',map_location='cpu',weights_only=True)
            mesh=dec(SparseTensor(coords=co.cuda(),feats=h.cuda()*std+mean))[0]
            v,f=mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy()
            assert np.isfinite(v).all() and len(f)
            tmp=dest.with_suffix('.part.npz')
            np.savez(tmp,vertices=v,faces=f)
            tmp.replace(dest)
            print('MESH',s,m,len(f),flush=True)
            del mesh

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',choices=MODES,default=['bg','bu','tg','tu','tt'])
    p.add_argument('--decode',action='store_true')
    p.add_argument('--only-flow',action='store_true')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    if not a.decode:
        model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        for s in a.samples:
            sample(model,cfg['shape_slat_sampler'],a.root,s,a.modes)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if not a.only_flow: decode(cfg,a.root,a.samples,a.modes)
    print('FINISHED',flush=True)

if __name__=='__main__':
    main()
