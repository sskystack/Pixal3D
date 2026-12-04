import inspect, statistics,torch,itertools,json
from anemoi.layers.attention import anemoi_attention,VisualLayout,SparseConfig,QuantConfig
from anemoi.layers.attention.mpa import executor
from pathlib import Path
x=[t.cuda().unsqueeze(0) for t in torch.load(Path(__file__).with_name('qkv.pt'),weights_only=True)]
ada=torch.cuda.get_device_capability()==(8,9)
packed=torch.stack(x,dim=2).unbind(2)
x=packed if ada else (x[0],x[1],packed[2])
kw=dict(layout=VisualLayout(video_shape=(1,1,x[0].shape[1])),layer=0,sparse_config=SparseConfig(sparsity_ratio=.8),quant_config=QuantConfig())
def online():return anemoi_attention(*[v.contiguous() if ada else v for v in x],**kw)
def dense():return torch.nn.functional.scaled_dot_product_attention(*(v.transpose(1,2) for v in packed))
if ada:
 owner=executor; name='sm89_ragged_h3_attention'; start='    moments = diag_jensen'; end='    _warmup_sync("native DraftMap'; ids='ids, fp8_counts, fp16_counts'; opowner=executor; opname='native_k64_mixed_attention'
else:
 from anemoi.layers.attention.mpa.backends import sm80 as owner
 from anemoi.layers.attention.mpa import _cuda_sm80 as opowner
 name='sm80_attention'; start='    qmean, kmean ='; end='    output ='; ids='ids, low, high'; opname='forward'
fn=getattr(owner,name); src=inspect.getsource(fn); a=src.index(start);b=src.index(end,a)
origop=getattr(opowner,opname)
def catch(*args,**kwargs):
 global op,route
 caller=sys._getframe(1).f_locals;route=tuple(caller[k.strip()] for k in ids.split(','))
 op=lambda:origop(*args,**kwargs);return op()
setattr(opowner,opname,catch)
import sys
ref=online();setattr(opowner,opname,origop)
src=(src[:a]+'    '+ids+' = cached_route\n'+src[b:]).replace('del q_second, k_second, probability, route','pass').replace('maximum=bool(maxpool_weight)','maximum=False')
env=dict(fn.__globals__,cached_route=route);exec(src,env);patched=env[name]
def fixed():
 setattr(owner,name,patched)
 try:return online()
 finally:setattr(owner,name,fn)
assert torch.equal(ref,fixed())
tasks=dict(sdpa=dense,fixed=fixed,online=online,core=op);times={k:[] for k in tasks}
for i,order in enumerate(itertools.islice(itertools.cycle(itertools.permutations(tasks)),120)):
 for k in order:
  a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)];a.record()
  for _ in range(8):tasks[k]()
  b.record();b.synchronize()
  if i>=24:times[k].append(a.elapsed_time(b)/8)
print('RESULT',x[0].shape,json.dumps({k:statistics.median(v) for k,v in times.items()}))
