"""Run against the patched Anemoi checkout on a single A100."""
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from anemoi.layers.attention import anemoi_attention, VisualLayout, SparseConfig, QuantConfig
from anemoi.layers.attention.mpa import _cuda_sm80

torch.manual_seed(42)
for dim in (64, 128):
    q, k, v = [torch.randn(2, 3, 192, dim, device="cuda", dtype=torch.float16)
               for _ in range(3)]
    ids = torch.tensor([[2, 0, 1], [1, 0, 2], [0, 2, 1]], device="cuda",
                       dtype=torch.int32).expand(2, 3, 3, 3).contiguous()
    valid = torch.tensor([[64, 64, 1], [35, 63, 64]], device="cuda", dtype=torch.int32)
    for low_counts, high_counts in [([2, 1, 0], [0, 0, 0]), ([0, 0, 0], [2, 1, 0]),
                                    ([1, 0, 2], [1, 1, 1])]:
        low, high = [torch.tensor(vals, device="cuda", dtype=torch.int32)
                     .expand(2, 3, 3).contiguous() for vals in (low_counts, high_counts)]
        out = _cuda_sm80.forward(q, k, v, ids, low, high, valid)
        slots = torch.arange(3, device="cuda")
        mask = torch.zeros_like(ids, dtype=torch.bool).scatter_(
            -1, ids.long(), slots < (low + high).unsqueeze(-1))
        mask = mask.repeat_interleave(64, -2).repeat_interleave(64, -1)
        offsets = torch.arange(192, device="cuda") % 64
        mask &= offsets < valid.repeat_interleave(64, -1)[:, None, None, :]
        ref = sdpa(q.float(), k.float(), v.float(), attn_mask=mask)
        err = (out - ref).norm() / ref.norm()
        print("fixed route", dim, low_counts, high_counts, err.item(), flush=True)
        assert torch.isfinite(out).all() and err < (0.025 if any(low_counts) else 0.002)
        assert (out.masked_select(~mask.any(-1, keepdim=True)) == 0).all()

for n in (1, 65, 257):
    q, k, v = [torch.randn(1, n, 4, 128, device="cuda", dtype=torch.bfloat16)
               for _ in range(3)]
    out = anemoi_attention(q, k, v, layout=VisualLayout((1, 1, n)), layer=0,
                           sparse_config=SparseConfig(sparsity_ratio=0),
                           quant_config=QuantConfig(int8_ratio=.75, fp16_ratio=.25))
    ref = sdpa(*(t.float().transpose(1, 2) for t in (q, k, v))).transpose(1, 2)
    err = (out - ref).norm() / ref.norm()
    print("public dispatcher", n, err.item(), flush=True)
    assert out.dtype == q.dtype and out.shape == q.shape and err < 0.025

# Check the fused transforms separately: pooling must exclude padded slots,
# including when every real value in the block is negative.
from anemoi.layers.attention.mpa.backends.sm80_layout import pack, unpack
from anemoi.layers.attention.mpa.executor import _pool_query
from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout

for dtype in (torch.float16, torch.bfloat16):
    layout = materialize_ragged_2d_layout(q.device, frames=2, height=11,
                                          width=13, logical_block=64)
    for d in (64, 128):
        batch, heads = 2, 3
        tensor = -torch.rand(batch, layout.inverse.numel(), 3, heads, d, device=q.device, dtype=dtype)
        operand = tensor[:, :, 1]
        reference = operand.index_select(1, layout.indices).transpose(1, 2).half()
        reference = reference.masked_fill(~layout.slot_valid[:, None], 0).contiguous()
        counts = layout.counts.expand(batch, -1).contiguous()
        for maximum in (False, True):
            packed, high = pack(operand, layout, maximum=maximum)
            assert torch.equal(packed, reference)
            if maximum:
                assert torch.equal(high, _pool_query(reference, counts, maximum=True))
            else:
                assert high is None
            expected = reference.index_select(2, layout.inverse).transpose(1, 2).to(dtype)
            assert torch.equal(unpack(packed, layout.inverse, dtype), expected)
print("Strided pack, negative MaxPool, padding and unpack passed.")
