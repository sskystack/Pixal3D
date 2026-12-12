"""Two kernel substitutions for MC-Sparse on Ada, no selection logic here.

The pinned upstream TokenSparseBackend calls full_attention_with_lse(BHLD)
and flash_attn_gather_kv_func(BLHD). The latter implements fixed-length
top-K only. Never fall back to dense attention on an unsupported invocation.
"""
import math
import torch
import triton
import triton.language as tl


def flash_lse(q, k, v):
    # PyTorch's CUDA flash forward returns natural-log LSE, just like FA3.
    out, lse = torch.ops.aten._scaled_dot_product_flash_attention.default(
        q, k, v, 0., False, False)[:2]
    assert lse.shape == q.shape[:3] and lse.dtype == torch.float32
    return out, lse


@triton.jit
def _gather(Q, K, V, Ind, O, size, top, scale,
            H:tl.constexpr, D:tl.constexpr, BQ:tl.constexpr, BK:tl.constexpr):
    group = tl.program_id(0)
    bh = tl.program_id(1)
    batch = bh // H
    head = bh % H
    qidx = group * BQ + tl.arange(0, BQ)
    dim = tl.arange(0, D)
    base = (batch * size * H + head) * D
    stride = H * D
    offsets = base + qidx[:,None]*stride + dim[None,:]
    q = tl.load(Q + offsets, mask=qidx[:,None] < size, other=0.)
    n_groups = tl.cdiv(size,128)
    start = (bh * n_groups + group // (128 // BQ)) * top
    m = tl.full((BQ,), -float('inf'), tl.float32)
    norm = tl.zeros((BQ,), tl.float32)
    acc = tl.zeros((BQ,D), tl.float32)
    for off in range(0, top, BK):
        # Upstream selects actual, distinct tokens, rounded to a whole tile.
        idx = tl.load(Ind + start + off + tl.arange(0, BK))
        at = base + idx[:,None] * stride + dim[None,:]
        k = tl.load(K+at)
        logits = tl.dot(q,tl.trans(k)) * (scale * 1.4426950408889634)
        m1 = tl.maximum(m,tl.max(logits,1))
        p = tl.exp2(logits - m1[:,None])
        alpha = tl.exp2(m-m1)
        norm = norm * alpha + tl.sum(p,1)
        v = tl.load(V+at)
        acc = tl.dot(p.to(tl.bfloat16), v, acc * alpha[:,None])
        m = m1
    tl.store(O + offsets, acc / norm[:,None], mask=qidx[:,None] < size)


def gather_kv(q, k, v, gi, *, softmax_scale, return_lse, gather_kv_lengths):
    assert not return_lse and gather_kv_lengths is None
    assert q.shape == k.shape == v.shape
    assert all(x.is_cuda and x.is_contiguous() and x.dtype==torch.bfloat16 for x in (q,k,v))
    b,n,h,d = q.shape
    assert gi.shape[:3] == (b,h,(n+127)//128) and gi.dtype == torch.int32
    assert d in (64,128) and gi.size(-1)%128==0 and 0 < gi.size(-1) <= n
    out = torch.empty_like(q)
    _gather[(triton.cdiv(n,64),b*h)](q,k,v,gi.contiguous(),out,n,gi.size(-1),
          softmax_scale,H=h,D=d,BQ=64,BK=64,num_warps=4,num_stages=2)
    return out, None


def install(stack, ctx):
    from unittest.mock import patch
    from mcsparse.kernels.flash_mcsa.ops import full_attn
    stack.enter_context(patch.object(full_attn, 'full_attention_with_lse', flash_lse))
    ctx._be._fn = gather_kv
