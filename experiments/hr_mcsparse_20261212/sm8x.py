"""Exact MC-Sparse reuse for the batch-one Pixal3D BF16 attention interface.

A warp group loads queries in the cached PDDP order and writes directly back
to their original NHD positions. K/V remain in original token order. All
matrix products, running maximum and sums match ada._gather (BK=64).
"""
import math
from functools import partial

import torch
import triton
import triton.language as tl

if __package__:
    from .pixal_mc import portable_forward
else:
    from pixal_mc import portable_forward


@triton.jit
def _ordered_sum(p, BQ: tl.constexpr):
    # A 64x64 tile with 4 warps in Triton 3.2 places four warps along
    # the key dimension. Each lane reduces 0,1,32,33 in that order, then
    # both cross-lane and cross-warp reductions use XOR offsets 2 and 1.
    even, odd = tl.split(tl.reshape(p, (BQ, 32, 2)))
    a, c = tl.split(tl.permute(tl.reshape(even, (BQ, 2, 16)), (0, 2, 1)))
    b, d = tl.split(tl.permute(tl.reshape(odd, (BQ, 2, 16)), (0, 2, 1)))
    lanes = ((a + b) + c) + d
    x, y = tl.split(tl.reshape(lanes, (BQ, 4, 2, 2)))
    sums = tl.sum(x, 2) + tl.sum(y, 2)
    u, v = tl.split(tl.reshape(sums, (BQ, 2, 2)))
    return tl.sum(u, 1) + tl.sum(v, 1)


@triton.jit
def _reuse(Q, K, V, Perm, Ind, R, Y, n, top, scale,
           SQ: tl.constexpr, SK: tl.constexpr, SV: tl.constexpr,
           SRH: tl.constexpr, SRN: tl.constexpr,
           H: tl.constexpr, D: tl.constexpr,
           BQ: tl.constexpr, BK: tl.constexpr, HEAD_MAJOR: tl.constexpr,
           ORDERED: tl.constexpr):
    if HEAD_MAJOR:
        h = tl.program_id(1)
        group = tl.program_id(0)
    else:
        h = tl.program_id(0)
        group = tl.program_id(1)
    row = group * BQ + tl.arange(0, BQ)
    col = tl.arange(0, D)
    orig = tl.load(Perm + h*n + row, mask=row < n, other=0).to(tl.int32)
    q_addr = orig[:, None] * SQ + (h*D + col)[None, :]
    # Invalid lanes of the final block reuse a valid row, then skip the store.
    # Attention is row-local so they cannot affect valid output rows.
    q = tl.load(Q + q_addr)
    start = (h * tl.cdiv(n, 128) + group // (128 // BQ)) * top
    m = tl.full((BQ,), -float('inf'), tl.float32)
    norm = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ,D), tl.float32)
    for off in range(0, top, BK):
        idx = tl.load(Ind + start + off + tl.arange(0, BK))
        k = tl.load(K + idx[:, None] * SK + (h*D + col)[None, :])
        logits = tl.dot(q,tl.trans(k)) * (scale * 1.4426950408889634)
        m1 = tl.maximum(m,tl.max(logits,1))
        p = tl.exp2(logits - m1[:,None])
        alpha = tl.exp2(m-m1)
        if ORDERED:
            norm = norm * alpha + _ordered_sum(p, BQ)
        else:
            norm = norm * alpha + tl.sum(p,1)
        v = tl.load(V + idx[:, None] * SV + (h*D + col)[None, :])
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:,None])
        m = m1
    # The unfused path stores a BF16 attention result before adding the residual.
    sparse = (acc / norm[:,None]).to(tl.bfloat16)
    rhead = n*D if SRH == -1 else SRH
    delta = tl.load(R + h*rhead + row[:,None]*SRN + col[None,:],
                    mask=row[:,None] < n, other=0.)
    y = sparse.to(tl.float32) + delta.to(tl.float32)
    dst = orig[:,None] * (H*D) + (h*D + col)[None,:]
    tl.store(Y + dst, y.to(tl.bfloat16), mask=row[:,None] < n)


def _forward(ctx, layer, q, k, v, *, bq, warps, stages, head_major, ordered, native):
    cache = ctx._gc(layer)
    if cache.mode=='full_calibrate':
        return portable_forward(ctx, layer, q, k, v)
    cfg = ctx.config
    if (cache.mode!='reuse' or cfg.offload_indices or ctx._residual_offload_enabled()
        or ctx._siblings or cfg.share_lse or cfg.BLKQ!=128 or not cfg.pca_reorder
        or not cfg.bias_correction or not cache.residual_matches_perm()
        or cache._cached_lengths is not None):
        raise ValueError('SM8x reuse requires resident fixed-K PDDP metadata with a matching residual')
    n,h,d = q.shape
    perm,idx = cache._cached_perm,cache._cached_indices
    delta = cache.get_residual(q.device)
    if not all(x is not None and x.is_cuda and x.device==q.device for x in (q,k,v,perm,idx,delta)):
        raise ValueError('Inputs and metadata must be on the same CUDA device')
    if d!=128 or not all(x.dtype==torch.bfloat16 and x.shape==q.shape and
                         x.stride(1)==d and x.stride(2)==1 and 0<x.stride(0)*n<2**31
                         for x in (q,k,v)):
        raise ValueError('Expected BF16 [N,H,128] with packed heads')
    if (perm.shape!=(h,n) or not perm.is_contiguous() or perm.dtype not in (torch.int32,torch.int64)
        or idx.ndim!=4 or idx.shape[:3]!=(1,h,triton.cdiv(n,128)) or idx.dtype!=torch.int32
        or not idx.is_contiguous() or idx.numel()>=2**31 or not 0<idx.size(-1)<=n
        or idx.size(-1)%128 or delta.shape!=(1,h,n,d) or delta.dtype!=q.dtype
        or delta.stride(-1)!=1 or n*h*d>=2**31):
        raise ValueError('Invalid token-sparse reuse state')
    ctx._forward_called_this_step = True
    out = torch.empty(q.shape,device=q.device,dtype=q.dtype)
    if native:
        if __package__:
            from .cuda_reuse import get_kernel
        else:
            from cuda_reuse import get_kernel
        get_kernel(q.device.index)(q,k,v,perm,idx,delta,out)
        ctx._record_density(layer,'reuse',cache)
        return out
    grid = (triton.cdiv(n,bq),h) if head_major else (h,triton.cdiv(n,bq))
    _reuse[grid](q,k,v,perm,idx,delta,out,n,idx.size(-1),1.0/math.sqrt(d),
                 SQ=q.stride(0),SK=k.stride(0),SV=v.stride(0),SRH=-1 if delta.stride(1)==n*d else delta.stride(1),
                 SRN=delta.stride(2),H=h,D=d,BQ=bq,BK=64,HEAD_MAJOR=head_major,
                 ORDERED=ordered,num_warps=warps,num_stages=stages)
    ctx._record_density(layer,'reuse',cache)
    return out


def make_runner(*, bq=64, warps=4, stages=2, head_major=True, ordered=False, native=False):
    cap = torch.cuda.get_device_capability()
    if cap not in ((8,0),(8,9)):
        raise ValueError(f'Unvalidated device {cap}')
    if bq not in (32,64,128) or warps not in (2,4,8) or stages not in (1,2,3,4):
        raise ValueError('Unsupported launch options')
    return partial(_forward,bq=bq,warps=warps,stages=stages,head_major=head_major,ordered=ordered,native=native)
