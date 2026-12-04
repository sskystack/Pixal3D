import torch
from anemoi.layers.attention import QuantConfig, SparseConfig, VisualLayout, anemoi_attention
from torch.nn.functional import scaled_dot_product_attention
assert torch.cuda.get_device_capability() == (8,9)
torch.manual_seed(42)
for n, sparsity in [(257,0.), (13769,.5)]:
    q,k,v = [t.contiguous() for t in torch.randn(1,n,3,12,128,device='cuda',dtype=torch.bfloat16).unbind(2)]
    out = anemoi_attention(q,k,v,layout=VisualLayout(video_shape=(1,1,n)),layer=0,
                           sparse_config=SparseConfig(sparsity_ratio=sparsity),
                           quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
    torch.cuda.synchronize()
    assert out.shape == q.shape and torch.isfinite(out).all()
    if not sparsity:
        ref=scaled_dot_product_attention(*(t.transpose(1,2) for t in (q,k,v))).transpose(1,2)
        error=((out.float()-ref.float()).norm()/ref.float().norm()).item()
        assert error < .1, error
    print('SM89 PASS', n, sparsity, flush=True)
