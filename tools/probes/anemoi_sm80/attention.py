import sys
import torch
from anemoi.layers.attention.mpa.backends.sm89_k64 import native_k64_mixed_attention
torch.manual_seed(42)
print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), flush=True)
q,k,v = [torch.randn(1,12,128,128,device="cuda",dtype=torch.float16) for _ in range(3)]
route=torch.tensor([0,1,1,0],device="cuda",dtype=torch.int32).view(1,1,2,2).expand(1,12,2,2).contiguous()
valid=torch.full((1,2),64,device="cuda",dtype=torch.int32)
zero=torch.zeros_like(route[...,0]).contiguous()
for n in (1,2):
    quant=sys.argv[1]=="quant"
    counts=zero+n
    out,_=native_k64_mixed_attention(q,k,v,route,counts if quant else zero,route,zero if quant else counts,valid,active_int8=quant,active_fp16=not quant)
    torch.cuda.synchronize()
    ids=torch.arange(128,device="cuda")//64
    mask=(ids[:,None]==ids[None,:]) if n==1 else None
    ref=torch.nn.functional.scaled_dot_product_attention(q.float(),k.float(),v.float(),attn_mask=mask)
    diff=out.float()-ref
    print("blocks",n,"rel_l2",(diff.norm()/ref.norm()).item(),"max_abs",diff.abs().max().item(),flush=True)
    assert diff.norm()/ref.norm()<0.03
