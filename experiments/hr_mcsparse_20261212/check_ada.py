"""Test LSE, grouping, top-k and reuse vs explicit attention, including a partial group."""
import json
from contextlib import ExitStack
from pathlib import Path
import sys
import torch
from mcsparse.kernels.flash_mcsa import token_sparse as mc
import ada


def rel(a, b):
    return ((a.float()-b.float()).norm()/b.float().norm()).item()


def dense(q, k, v):
    logits = q.float() @ k.float().transpose(-2,-1) / q.size(-1)**.5
    return logits.softmax(-1)@v.float(), logits.logsumexp(-1), logits.softmax(-1)


def ref_sparse(q,k,v,perm,idx):
    b,h,n,d = q.shape
    groups = (n+127)//128
    pq = mc._apply_perm_bhld(q,perm)
    hits = torch.zeros(b,h,groups,n,device=q.device,dtype=torch.bool).scatter_(-1,idx.long(),True)
    mask = hits.repeat_interleave(128,dim=-2)[...,:n,:]
    proj = pq.float() @ k.float().transpose(-2,-1) / d**.5
    out = proj.masked_fill(~mask,-torch.inf).softmax(-1)@v.float()
    return out, mc._invert_perm_bhld(out,perm)


@torch.inference_mode()
def check(n,d):
    torch.manual_seed(42)
    b,h=2,3
    def rnd():
        return torch.randn(b,h,n,d,device='cuda',dtype=torch.bfloat16)
    q,k,v=rnd(),rnd(),rnd()
    y,lse,prob = dense(q,k,v)
    fy,flse = ada.flash_lse(q,k,v)
    stats={'n':n,'d':d,'max_abs_lse':(lse-flse).abs().max().item(),'dense_rel':rel(fy,y)}
    assert stats['max_abs_lse']<.0001 and stats['dense_rel']<.01,stats
    cfg = mc.TokenSparseConfig(topk=.25,full_steps=[0],calibrate_steps=[0],pca_reorder=True,
                               bias_correction=True)
    ctx=mc.TokenSparseContext(cfg)
    with ExitStack() as st:
        ada.install(st,ctx)
        with ctx.cache_context('cond'):
            anchor=ctx.forward(1,q,k,v)
            cache=ctx._gc(1)
            perm=cache._cached_perm
            idx=cache._cached_indices
            assert torch.equal(perm.sort(-1).values,torch.arange(n,device=q.device).expand(b*h,-1))
            assert idx.shape[-1]%128==0 and idx.max()<n and idx.min()>=0
            assert not (idx.sort(-1).values.diff(dim=-1)==0).any()
            qp=mc._apply_perm_bhld(q,perm).contiguous()
            ep,el,pa=dense(qp,k,v)
            truth=torch.stack([u.mean(-2) for u in pa.split(128,-2)],dim=2)
            mass=mc._compute_token_probs(qp,k,cache._cached_lse,128,d**-.5)
            assert torch.equal(idx,torch.topk(mass,idx.shape[-1],dim=-1,sorted=False).indices.int())
            stats['mass_rel']=rel(mass,truth)
            stats['max_sum_error']=(mass.float().sum(-1)-1).abs().max().item()
            stats['anchor_rel']=rel(anchor,y)
            a0,b0=ref_sparse(q,k,v,perm,idx)
            actual=ctx._be._sp(qp,k,v,idx)
            stats['gather_rel']=rel(actual,a0)
            stats['gather_tail_rel']=rel(actual[:,:,-1],a0[:,:,-1])
            assert torch.equal(cache.get_residual(q.device),ada.flash_lse(qp,k,v)[0]-actual)
        ctx.step()
        with ctx.cache_context('cond'):
            q1,k1,v1=rnd(),rnd(),rnd()
            out=ctx.forward(1,q1,k1,v1)
            a1,b1=ref_sparse(q1,k1,v1,perm,idx)
            stats['reuse_rel']=rel(out,b1+y-b0)
            stats['selected']=idx.shape[-1]
            assert torch.isfinite(out).all() and cache._cached_indices is idx
        assert all(v<.012 for k,v in stats.items() if k.endswith('_rel')),stats
    print('CHECK',stats,flush=True)
    return stats


if __name__=='__main__':
    torch.set_float32_matmul_precision('highest')
    r=[check(n,d) for n,d in [(517,128),(1024,128),(931,64)]]
    Path(sys.argv[1],'check_ada.json').write_text(json.dumps(r,indent=2)+'\n')
