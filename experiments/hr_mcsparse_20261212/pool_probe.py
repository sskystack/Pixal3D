"""Matched 2 x 2 check: exact token mass vs mean-Q scores with/without residual.

Only these two new pooled arms patch the public scorer. The reference MC15
and nores15 trajectories never use this patch. All KV tokens remain separate.
"""
import argparse
from contextlib import ExitStack
import gc
import hashlib
import json
from pathlib import Path
from unittest.mock import patch
import torch
from factor import MODEL, WORK, models, samplers, stage_input, attention, dump, decode, load_ref
from pixal_mc import install, POLICIES, mc


class PooledQueries:
    def __init__(self):
        self.exact=mc._compute_token_probs
        self.selector=mc._select_topk_tokens
        self.hash=hashlib.sha256()
        self.records=[]

    def scores(self,q,k,lse,BLKQ,scale):
        # Use the upstream mass only to audit both masks. The pooled selection
        # below is independent of it. Keep the tail query group's true divisor.
        self.truth=self.exact(q,k,lse,BLKQ,scale)
        b,h,n,d=q.shape
        assert BLKQ==128
        g=(n+127)//128
        self.lengths=(n-128*torch.arange(g,device=q.device)).clamp(max=128)
        pooled=torch.nn.functional.pad(q.float(),(0,0,0,128*g-n)).view(b,h,g,128,d)
        pooled=pooled.sum(-2)/self.lengths[None,None,:,None]
        score=((pooled@k.float().transpose(-1,-2))*scale).softmax(-1).to(q.dtype)
        assert score.shape==self.truth.shape
        return score

    def select(self,score,*args,**kw):
        picked,lens=self.selector(score,*args,**kw)
        ref,lr=self.selector(self.truth,*args,**kw)
        assert lr is lens is None and picked.shape==ref.shape
        z=self.truth.float()
        hscore=z.gather(-1,ref.long()).sum(-1)
        pscore=z.gather(-1,picked.long()).sum(-1)
        mark=torch.zeros_like(z,dtype=torch.bool).scatter_(-1,ref.long(),True)
        common=mark.gather(-1,picked.long()).float().mean(-1)
        w=self.lengths/self.lengths.sum()
        self.records.append(torch.stack([(v*w).sum(-1).mean() for v in (hscore,pscore,common)]))
        self.truth=None
        self.hash.update(picked.cpu().numpy().tobytes())
        return picked,lens


def run(model,sc,root,s):
    work=root/s
    x,c,neg=stage_input(model,'hr',WORK/'results'/s/'sdpa',WORK/'sparse-fixed-fixtures'/s)
    co,ref=load_ref(s,'sdpa')
    assert torch.equal(co,x.coords.cpu())
    hashes=[]
    anchors=[]
    for m,policy in [('pool15','mc15'),('poolnr15','nores15')]:
        sampler=getattr(samplers,sc['name'])(**sc['args'])
        monitor=PooledQueries()
        with ExitStack() as stack:
            stack.enter_context(patch.object(mc,'_compute_token_probs',monitor.scores))
            stack.enter_context(patch.object(mc,'_select_topk_tokens',monitor.select))
            ctrl=stack.enter_context(install(model,sampler,attention,POLICIES[policy],len(co)))
            original=sampler.sample_once
            def once(*a,**kw):
                y=original(*a,**kw)
                if ctrl.step==1:
                    anchors.append(y.pred_x_prev.feats.cpu())
                return y
            stack.enter_context(patch.object(sampler,'sample_once',once))
            print('BEGIN',s,m,flush=True)
            result=sampler.sample(model,x,cond=c,neg_cond=neg,verbose=False,**sc['params'])
            torch.cuda.synchronize()
            info=ctrl.finish()
        h=result.samples.feats.float().cpu()
        assert torch.isfinite(h).all() and torch.equal(co,result.samples.coords.cpu())
        a=torch.stack(monitor.records).cpu().double()
        assert len(a)==58 and (a[:,0]+1.e-5>=a[:,1]).all()
        hashes.append(monitor.hash.hexdigest())
        info.update(sample=s,mode=m,n=len(co),mse=float((h-ref).square().mean()),
                    rel_rmse=float((h-ref).norm()/ref.norm()),score='mean_query_softmax',
                    calibration=dict(zip(['exact_mass','pooled_mass','overlap'],a.mean(0).tolist())),
                    masks_sha256=hashes[-1])
        torch.save((co,h),work/f'{m}.pt')
        dump(work/f'{m}.json',info)
        print('RESULT',s,m,info['mse'],info['calibration'],flush=True)
        del ctrl,result,sampler,monitor
        gc.collect()
    assert hashes[0]==hashes[1] and torch.equal(*anchors)
    print('ANCHOR_MATCH',s,hashes[0],flush=True)


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--decode',action='store_true')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    if not a.decode:
        model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        for s in a.samples:
            run(model,cfg['shape_slat_sampler'],a.root,s)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    decode(cfg,a.root,a.samples,['pool15','poolnr15'])
    print('FINISHED',flush=True)


if __name__=='__main__':
    main()
