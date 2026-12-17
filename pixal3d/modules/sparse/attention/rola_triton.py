"""Inference-only, rank-64 rotary linear compensation for Pixal3D HR Shape.

The fixed projection selects whole complex Q/K pairs, with no new parameters.
Per head: S + alpha * rms(S) * RMSNorm(R(SiLU(PQ)) @ (R(SiLU(PK)).T @ V)).
Never forms a token-by-token attention matrix. Strided V is supported directly.
"""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rotated(X, Phases, rows, head, n, stride_n, stride_h, STEP: tl.constexpr):
    # Pixal3D stores adjacent real/imaginary channels, [X:21, Y:21, Z:21, pad:1] pairs.
    col = tl.arange(0, 32) * (2 * STEP)
    x = X + rows[:, None] * stride_n + head * stride_h + col[None, :]
    phase = Phases + rows[:, None] * 128 + col[None, :]
    valid = rows[:, None] < n
    a = tl.load(x, mask=valid, other=0.).to(tl.float32)
    b = tl.load(x + 1, mask=valid, other=0.).to(tl.float32)
    c = tl.load(phase, mask=valid, other=0.)
    s = tl.load(phase + 1, mask=valid, other=0.)
    a = a * tl.sigmoid(a)
    b = b * tl.sigmoid(b)
    return (a * c - b * s).to(tl.bfloat16), (a * s + b * c).to(tl.bfloat16)


@triton.jit
def _context_partials(K, V, Phases, Partial, n, skn, skh, svn, svh,
                      STEP: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    head, part, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    dv = tile * 64 + tl.arange(0, 64)
    even = tl.zeros((32, 64), dtype=tl.float32)
    odd = tl.zeros((32, 64), dtype=tl.float32)
    # Interleaved key tiles parallelize long reductions across SMs.
    for start in range(part * BLOCK, n, SPLITS * BLOCK):
        rows = start + tl.arange(0, BLOCK)
        ke, ko = _rotated(K, Phases, rows, head, n, skn, skh, STEP)
        v = tl.load(V + rows[:, None] * svn + head * svh + dv[None, :],
                    mask=rows[:, None] < n, other=0.).to(tl.bfloat16)
        even = tl.dot(tl.trans(ke), v, even)
        odd = tl.dot(tl.trans(ko), v, odd)
    base = Partial + (head * SPLITS + part) * 8192
    offs = tl.arange(0, 32)[:, None] * 128 + dv[None, :]
    tl.store(base + offs, even)
    tl.store(base + 4096 + offs, odd)


@triton.jit
def _merge_context(Partial, Context, SPLITS: tl.constexpr, WIDTH: tl.constexpr):
    head, tile = tl.program_id(0), tl.program_id(1)
    col = tile * WIDTH + tl.arange(0, WIDTH)
    sid = tl.arange(0, SPLITS)
    x = tl.load(Partial + (head * SPLITS + sid[:, None]) * 8192 + col[None, :])
    tl.store(Context + head * 8192 + col, tl.sum(x, 0))


@triton.jit
def _read_fuse(Q, Phases, Context, Sparse, Output, alpha, n, sqn, sqh, ssn, ssh,
               STEP: tl.constexpr, BLOCK: tl.constexpr):
    pid, head = tl.program_id(0), tl.program_id(1)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    dv = tl.arange(0, 128)
    qe, qo = _rotated(Q, Phases, rows, head, n, sqn, sqh, STEP)
    ptrs = Context + head * 8192 + tl.arange(0, 32)[:, None] * 128 + dv[None, :]
    ce = tl.load(ptrs)
    co = tl.load(ptrs + 4096)
    z = tl.dot(qo, co, tl.dot(qe, ce))
    s = tl.load(Sparse + rows[:, None] * ssn + head * ssh + dv[None, :],
                mask=rows[:, None] < n, other=0.).to(tl.float32)
    rs = tl.sqrt(tl.sum(s * s, 1) * (1. / 128.) + 1.e-6)
    iz = tl.rsqrt(tl.sum(z * z, 1) * (1. / 128.) + 1.e-6)
    y = s + (alpha * rs * iz)[:, None] * z
    offsets = (rows[:, None] * tl.num_programs(1) + head) * 128 + dv[None, :]
    tl.store(Output + offsets, y, mask=rows[:, None] < n)


def linear_fusion(q, k, v, phases, sparse, alpha, *, pair_step=1):
    """Fuse one object's [N,H,128] sparse output, normalized pre-RoPE Q/K and raw V.

    pair_step=1 preserves the paper's prefix. 2 samples alternate pairs for an
    XYZ sensitivity check. Both use exactly 32 rotary pairs and the same formula.
    Inputs and the output are in native voxel order, including the rank selector.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0. <= alpha <= 1. or pair_step not in (1, 2):
        raise ValueError("Expected finite alpha in [0,1] and pair_step 1 or 2")
    if alpha == 0.:
        return sparse
    if q.ndim != 3 or q.shape[-1] != 128 or not q.is_cuda:
        raise ValueError("Expected CUDA [N,H,128] tensors")
    n, heads, _ = q.shape
    for x in (q, k, v, sparse):
        if (x.shape != q.shape or x.device != q.device or x.stride(-1) != 1 or
                x.dtype not in (torch.bfloat16, torch.float16)):
            raise ValueError("Q/K/V/S must be colocated BF16/FP16 tensors with unit channel stride")
    if (phases.dtype != torch.complex64 or phases.shape != (n, 64) or
            phases.device != q.device or not phases.is_contiguous()):
        raise ValueError("Expected native contiguous [N,64] complex64 RoPE phases")
    if torch.is_grad_enabled() and any(x.requires_grad for x in (q, k, v, sparse, phases)):
        raise RuntimeError("This rotary linear attention kernel supports inference only")
    if not n or not heads:
        return sparse
    splits = 16
    phase = torch.view_as_real(phases)
    with torch.cuda.device(q.device):
        partial = torch.empty((heads, splits, 64, 128), device=q.device, dtype=torch.float32)
        context = torch.empty((heads, 64, 128), device=q.device, dtype=torch.bfloat16)
        output = torch.empty(q.shape, device=q.device, dtype=sparse.dtype)
        _context_partials[(heads, splits, 2)](
            k, v, phase, partial, n, k.stride(0), k.stride(1), v.stride(0), v.stride(1),
            pair_step, splits, 64, num_warps=4, num_stages=2)
        _merge_context[(heads, 8192 // 256)](partial, context, splits, 256, num_warps=4)
        _read_fuse[(triton.cdiv(n, 64), heads)](
            q, phase, context, sparse, output, alpha, n, q.stride(0), q.stride(1),
            sparse.stride(0), sparse.stride(1), pair_step, 64, num_warps=4)
    return output
