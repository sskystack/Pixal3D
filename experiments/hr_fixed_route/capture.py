from tools import profile_baseline as p
import os,torch
from pixal3d.modules.sparse.attention import modules
def capture(qkv,operands=None,**kwargs):
    q,k,v=qkv.feats.unbind(1) if operands is None else operands
    torch.save(tuple(t.detach().cpu() for t in (q,k,v)),'/data/zhouchongtian/hr-replay-1204/qkv.pt')
    print('CAPTURED',q.shape,flush=True)
    raise SystemExit
modules.draft_attention2=capture
p.inference.run_inference(image_path='assets/images/0_img.png',output_path='/tmp/unused.glb',seed=42,model_path=os.environ['BENCH_MODEL'],resolution=1024,low_vram=True,draftattention2_lr=False,draftattention2_hr=True,draftattention2_sparsity=.8,draftattention2_fp16_ratio=0.)
