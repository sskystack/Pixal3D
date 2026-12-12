"""Reference token-attention mass per block pair, with no full N x N allocation."""
import torch
import triton
import triton.language as tl

@triton.jit
def _tile_lse(Q,K,M,Y,B:tl.constexpr,D:tl.constexpr):
    # contiguous [H,B,64,D], validity is independent of head
    hq = tl.program_id(0)
    h = hq // B
    j = tl.program_id(1)
    offs = tl.arange(0,64)
    d = tl.arange(0,D)
    x = tl.load(Q+(hq*64+offs[:,None])*D+d[None,:])
    y = tl.load(K+((h*B+j)*64+offs[:,None])*D+d[None,:])
    good = tl.load(M+j*64+offs)
    z = tl.dot(x,tl.trans(y),input_precision="ieee") * (1.0 / tl.sqrt(float(D)))
    z = tl.where(good[None,:],z,-float('inf'))
    a = tl.max(z,axis=1)
    lse = a + tl.log(tl.sum(tl.exp(z-a[:,None]),axis=1))
    tl.store(Y+(hq*64+offs)*B+j,lse)


def true_mass(q,k,layout,check=False):
    b = layout.counts.numel()
    n,h,d=q.shape
    valid=layout.slot_valid.reshape(b,64).contiguous()
    order=layout.indices.long().flatten()
    assert d in (64,128) and q.dtype in (torch.float16,torch.bfloat16,torch.float32)
    # Input precision is the model's pre-kernel Q/K. Dot accumulates in FP32.
    a=q.index_select(0,order).transpose(0,1).contiguous()
    c=k.index_select(0,order).transpose(0,1).contiguous()
    lse=torch.empty((h,b,64,b),device=q.device,dtype=torch.float32)
    _tile_lse[(h*b,b)](a,c,valid,lse,b,d,num_warps=4)
    per=lse.softmax(-1)
    per.masked_fill_(~valid[None,:,:,None],0.)
    scores=per.sum(-2)/layout.counts.float()[None,:,None]
    if check:
        assert (layout.counts==valid.sum(1)).all() and layout.counts.sum()==n
        assert (scores.sum(-1)-1.).abs().max()<1e-4
        ids=torch.tensor([0,b//2,b-1],device=q.device)
        queries=a.reshape(h,b,64,d)[:,ids].float().reshape(h,-1,d)
        logits=(queries@c.float().transpose(1,2))*(d**-.5)
        logits.masked_fill_(~valid.flatten()[None,None,:],-torch.inf)
        p=logits.softmax(-1).view(h,3,64,b,64).sum(-1)
        p.masked_fill_(~valid[ids][None,:,:,None],0.)
        truth=p.sum(-2)/layout.counts[ids].float()[None,:,None]
        err=float((scores[:,ids]-truth).abs().max())
        assert err<.0005,err
        return scores.unsqueeze(0),err
    return scores.unsqueeze(0),None
