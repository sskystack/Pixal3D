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
           ORDERED: tl.constexpr, CALIBRATE: tl.constexpr):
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
    dst = orig[:,None] * (H*D) + (h*D + col)[None,:]
    if CALIBRATE:
        full = tl.load(R + dst)
        y = full.to(tl.float32) - sparse.to(tl.float32)
        dst = h*n*D + row[:,None]*D + col[None,:]
    else:
        rhead = n*D if SRH == -1 else SRH
        delta = tl.load(R + h*rhead + row[:,None]*SRN + col[None,:],
                        mask=row[:,None] < n, other=0.)
        y = sparse.to(tl.float32) + delta.to(tl.float32)
    tl.store(Y + dst, y.to(tl.bfloat16), mask=row[:,None] < n)


@triton.jit
def _token_probs_loop(Q, K, LSE, Out, n, scale,
                      SKH: tl.constexpr, SKN: tl.constexpr, D: tl.constexpr,
                      BQ: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr):
    # One CTA holds a whole query group while walking over a partition of K.
    # No score depends on another K tile. Preserve the upstream reduction over Q.
    group, part, h = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = tl.cdiv(n,BQ)
    qid = group*BQ + tl.arange(0,BQ)
    d = tl.arange(0,D)
    q = tl.load(Q+(h*n+qid)[:,None]*D+d[None,:],mask=qid[:,None]<n,other=0.)
    lse = tl.load(LSE+h*n+qid,mask=qid<n,other=1.e12)
    count = tl.minimum(BQ,n-group*BQ)
    tiles = tl.cdiv(n,BK)
    # Adjacent CTAs stage the same K tile for neighboring PDDP groups.
    for t in range(part,tiles,SPLITS):
        kid = t*BK + tl.arange(0,BK)
        k = tl.load(K+h*(n*D if SKH == -1 else SKH)+kid[:,None]*SKN+d[None,:],mask=kid[:,None]<n,other=0.)
        score = tl.dot(q,tl.trans(k))*scale
        p = tl.where(qid[:,None]<n,tl.exp(score-lse[:,None]),0.)
        probs = tl.sum(p,axis=0)/count
        tl.store(Out+(h*m+group)*n+kid,probs,mask=kid<n)


def _score(qp, kh, lp, tile, parts, depth, pack):
    # The original BF16 scoring kernel accepts arbitrary BHLD strides for
    # batch one. Every output position is assigned, including partial blocks.
    from mcsparse.kernels.flash_mcsa.ops.triton.block_probs import _token_probs_kernel_bf16
    _,h,n,d = qp.shape
    m = triton.cdiv(n,128)
    out = torch.empty((1,h,m,n),device=qp.device,dtype=qp.dtype)
    if pack:
        kh = kh.contiguous()
    if parts:
        assert qp.is_contiguous() and lp.is_contiguous()
        _token_probs_loop[(m,parts,h)](qp,kh,lp,out,n,1./math.sqrt(d),
                    SKH=-1 if pack else kh.stride(1),SKN=kh.stride(2),D=d,
                    BQ=128,BK=tile,SPLITS=parts,num_warps=4,num_stages=depth)
        return out
    _token_probs_kernel_bf16[(m,triton.cdiv(n,tile),h)](
        qp,kh,lp,out,*qp.stride()[1:],*kh.stride()[1:],*lp.stride()[1:],
        *out.stride()[1:],n,n,d,m,128,tile,d,1./math.sqrt(d))
    return out


def _calibrate(ctx, cache, q, k, v, scoring):
    if __package__:
        from .ada import flash_lse
    else:
        from ada import flash_lse
    from mcsparse.kernels.flash_mcsa import token_sparse as mc
    cfg = ctx.config
    n,h,d = q.shape
    if cfg.use_chunk_selector or cfg.tile_n!=128 or cfg.selection_mode!='topk' or cfg.pca_whiten:
        raise ValueError('Expected fixed-K unwhitened PDDP calibration')
    qh,kh,vh = (t.transpose(0,1)[None] for t in (q,k,v))
    # Each output and LSE is an independent query row. Move only Q and the
    # small LSE to PDDP order for scoring, keep the dense output in NHD.
    dense,lse = flash_lse(qh,kh,vh)
    dense = dense[0].transpose(0,1).contiguous()
    grouped = qh.contiguous()
    perm = cache.get_or_make_perm(grouped,recompute=True,k=kh)
    qp = mc._apply_perm_bhld(grouped,perm).contiguous()
    lp = torch.gather(lse,-1,perm[None])
    tp = _score(qp,kh,lp,*scoring)
    ratio = ctx._be._resolve_topk(tp,cache)
    idx,lengths = mc._select_topk_tokens(tp,ratio,128,ds_k=1,orig_L_K=n,
                selection_mode=cfg.selection_mode,topp=cfg.topp,sink_ranges=cfg.sink_ranges)
    cache._cached_lse = lp
    cache._cached_indices,cache._cached_lengths = idx,lengths
    return dense


def _forward(ctx, layer, q, k, v, *, bq, warps, stages, head_major, ordered, native, anchor, scoring):
    cache = ctx._gc(layer)
    cal = cache.mode=='full_calibrate'
    if cal and not anchor:
        return portable_forward(ctx, layer, q, k, v)
    cfg = ctx.config
    if (cache.mode not in ('reuse','full_calibrate') or cfg.offload_indices or ctx._residual_offload_enabled()
        or ctx._siblings or cfg.share_lse or cfg.BLKQ!=128 or not cfg.pca_reorder
        or not cfg.bias_correction or (not cal and not cache.residual_matches_perm())
        or cache._cached_lengths is not None):
        raise ValueError('SM8x reuse requires resident fixed-K PDDP metadata with a matching residual')
    n,h,d = q.shape
    if not all(x.is_cuda and x.device==q.device for x in (q,k,v)):
        raise ValueError('Expected CUDA tensors on the same device')
    if d!=128 or not all(x.dtype==torch.bfloat16 and x.shape==q.shape and
                         x.stride(1)==d and x.stride(2)==1 and 0<x.stride(0)*n<2**31
                         for x in (q,k,v)):
        raise ValueError('Expected BF16 [N,H,128] with packed heads')
    ctx._forward_called_this_step = True
    if cal:
        dense = _calibrate(ctx,cache,q,k,v,scoring)
        delta = torch.empty((1,h,n,d),device=q.device,dtype=q.dtype)
    else:
        delta = cache.get_residual(q.device)
    perm,idx = cache._cached_perm,cache._cached_indices
    if not all(x is not None and x.device==q.device for x in (perm,idx,delta)):
        raise ValueError('Metadata must be on the same device')
    if (cache._cached_lengths is not None or perm.shape!=(h,n) or not perm.is_contiguous() or perm.dtype not in (torch.int32,torch.int64)
        or idx.ndim!=4 or idx.shape[:3]!=(1,h,triton.cdiv(n,128)) or idx.dtype!=torch.int32
        or not idx.is_contiguous() or idx.numel()>=2**31 or not 0<idx.size(-1)<=n
        or idx.size(-1)%128 or delta.shape!=(1,h,n,d) or delta.dtype!=q.dtype
        or delta.stride(-1)!=1 or n*h*d>=2**31):
        raise ValueError('Invalid token-sparse reuse state')
    out = dense if cal else torch.empty(q.shape,device=q.device,dtype=q.dtype)
    if native and not cal:
        if __package__:
            from .cuda_reuse import get_kernel
        else:
            from cuda_reuse import get_kernel
        get_kernel(q.device.index)(q,k,v,perm,idx,delta,out)
        ctx._record_density(layer,'reuse',cache)
        return out
    grid = (triton.cdiv(n,bq),h) if head_major else (h,triton.cdiv(n,bq))
    _reuse[grid](q,k,v,perm,idx,out if cal else delta,delta if cal else out,n,idx.size(-1),1.0/math.sqrt(d),
                 SQ=q.stride(0),SK=k.stride(0),SV=v.stride(0),SRH=-1 if delta.stride(1)==n*d else delta.stride(1),
                 SRN=delta.stride(2),H=h,D=d,BQ=bq,BK=64,HEAD_MAJOR=head_major,
                 ORDERED=ordered,CALIBRATE=cal,num_warps=warps,num_stages=stages)
    if cal:
        cache._store_residual(delta)
    ctx._record_density(layer,cache.mode,cache)
    return out


def make_runner(*, bq=64, warps=4, stages=2, head_major=True, ordered=False, native=False,
                anchor=False, tile=64, parts=0, depth=2, pack=False):
    cap = torch.cuda.get_device_capability()
    if cap not in ((8,0),(8,9)):
        raise ValueError(f'Unvalidated device {cap}')
    if tile not in (32,64) or parts not in (0,1,2,4,8,16) or depth not in (1,2,3,4):
        raise ValueError('Unsupported score tile')
    if bq not in (32,64,128) or warps not in (2,4,8) or stages not in (1,2,3,4):
        raise ValueError('Unsupported launch options')
    return partial(_forward,bq=bq,warps=warps,stages=stages,head_major=head_major,ordered=ordered,native=native,
                   anchor=anchor,scoring=(tile,parts,depth,pack))
