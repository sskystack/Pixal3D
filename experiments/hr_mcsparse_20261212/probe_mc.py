"""Audit cached token selections on unchanged MC15 states, sampling query positions.

For each positive-branch layer and step, evaluate the same Q against all K in FP32.
The sparse output captured from the actual forward, its cached correction and their
sum are compared with the local dense output. This does not sample a new trajectory.
"""
import argparse
import gc
import json
from pathlib import Path
from unittest.mock import patch
import torch
from factor import MODEL, WORK, models, samplers, stage_input, attention, dump, decode
from pixal_mc import install, POLICIES


class Probe:
    def __init__(self, ctrl, n, rows):
        self.ctrl = ctrl
        self.query = torch.randperm(n, generator=torch.Generator().manual_seed(1212))[:rows].cuda()
        self.values = []
        self.orig_sp = ctrl.ctx._be._sp
        self.raw = None
        self._first = {}

    def observe_sparse(self,*args,**kwargs):
        # Capture in grouped query order without changing the backend output.
        out = self.orig_sp(*args,**kwargs)
        if self.ctrl.step_calls < 30:
            self.raw = out
        return out

    def call(self,qkv,*,operands=None,layer,**kw):
        positive = self.ctrl.step_calls < 30
        result = self.ctrl.attention(qkv,operands=operands,layer=layer,**kw)
        if not positive or layer==0:
            return result
        q,k,v=operands if operands is not None else qkv.feats.unbind(1)
        j=self.query
        h=torch.arange(q.shape[1],device=j.device)[:,None]
        cache = self.ctrl.ctx._cache_slots['cond'][layer]
        index = cache._cached_indices
        perm = cache._cached_perm
        resid = cache.get_residual(q.device)
        if self.ctrl.step==1:
            self._first[layer]=(index.data_ptr(),perm.data_ptr(),resid.data_ptr())
        assert self._first[layer]==(index.data_ptr(),perm.data_ptr(),resid.data_ptr())
        # perm maps grouped positions to original tokens. Invert this map per head.
        pos=perm.argsort(-1)[:,j]
        assert self.raw is not None
        before=self.raw[0,h,pos].float()
        correction=resid[0,h,pos].float()
        corrected=(before+correction).bfloat16().float()
        out=result.feats[j].transpose(0,1).float()
        self.raw=None
        logits=(q[j].transpose(0,1).float()@k.permute(1,2,0).float())*q.size(-1)**-.5
        probs=logits.softmax(-1)
        values=v.transpose(0,1).float()
        dense=probs@values
        chosen=index[0,h,pos//128].long()
        mass=probs.gather(-1,chosen).sum(-1)
        selfhit=(chosen==j[None,:,None]).any(-1)
        mask=torch.zeros_like(logits,dtype=torch.bool).scatter_(-1,chosen,True)
        explicit=logits.masked_fill(~mask,-torch.inf).softmax(-1)@values
        def ss(x):
            return x.square().sum((1,2))
        self.values.append(torch.stack([
            mass.mean(1),selfhit.float().mean(1),ss(dense),ss(before-dense),
            ss(corrected-dense),ss(out-dense),ss(before-explicit),ss(explicit),
            ss(out-corrected),ss(correction),
        ],dim=1))
        return result

    def summary(self):
        d=torch.stack(self.values).view(12,29,12,10).double().cpu()
        assert torch.isfinite(d).all() and d.min()>=0 and d[:,:,:,:2].max()<1.001
        assert d[1:,:,:,8].max()==0, 'Corrected output mismatch on reuse'
        assert torch.equal(d[0,:,:,1].expand_as(d[:,:,:,1]),d[:,:,:,1])
        def aggregate(t):
            z=t.view(-1,t.size(-1)).sum(0)
            return dict(kept_mass=float(t[...,0].mean()),selfhit=float(t[...,1].mean()),
                        err_sparse=float((z[3]/z[2]).sqrt()),
                        err_corrected=float((z[4]/z[2]).sqrt()),
                        err_forward=float((z[5]/z[2]).sqrt()),
                        err_gather_vs_fp32=float((z[6]/z[7]).sqrt()),
                        correction_over_dense=float((z[9]/z[2]).sqrt()),
                        heads_helped=float((t[...,4]<t[...,3]).double().mean()))
        return dict(positive_only=True,steps=list(range(1,13)),layers=list(range(1,30)),
                    heads=12,positions=self.query.cpu().tolist(),
                    by_step=[aggregate(t) for t in d],reuse=aggregate(d[1:]),
                    by_layer_reuse=[aggregate(d[1:,l].contiguous()) for l in range(29)])


def probe(model,sc,root,s,rows):
    work=root/s
    x,c,neg=stage_input(model,'hr',WORK/'results'/s/'sdpa',WORK/'sparse-fixed-fixtures'/s)
    sampler=getattr(samplers,sc['name'])(**sc['args'])
    with install(model,sampler,attention,POLICIES['mc15'],len(x.coords)) as ctrl:
        a=Probe(ctrl,len(x.coords),rows)
        with patch.object(ctrl.ctx._be,'_sp',a.observe_sparse), patch.object(attention,'draft_attention2',a.call):
            result=sampler.sample(model,x,cond=c,neg_cond=neg,verbose=False,**sc['params'])
        torch.cuda.synchronize()
        ctrl.finish()
    co,h=torch.load(work/'mc15.pt',map_location='cpu',weights_only=True)
    assert torch.equal(co,result.samples.coords.cpu()) and torch.equal(h,result.samples.feats.float().cpu())
    data=a.summary()
    data.update(sample=s,replay_mse=0,n=len(x.coords))
    dump(work/'probe.json',data)
    print('PROBE',s,data['reuse'],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--rows',type=int,default=48)
    p.add_argument('--with-warm',action='store_true')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    for s in a.samples:
        if not (a.root/s/'probe.json').exists():
            probe(model,cfg['shape_slat_sampler'],a.root,s,a.rows)
            gc.collect()
    if a.with_warm:
        import warm_draft
        modes=['warm50','warm15']
        for s in a.samples:
            warm_draft.run(model,cfg['shape_slat_sampler'],a.root,s,modes)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        decode(cfg,a.root,a.samples,modes)
    print('FINISHED',flush=True)


if __name__=='__main__':
    main()
