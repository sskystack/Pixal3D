"""Factor early history and step 10/11 changes while protecting L0/H5 at step 12."""
import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import gc
import json

import numpy as np
import torch
from trace_x0 import (MODEL, WORK, Observe, QuantConfig, SparseConfig, SparseTensor, build_layout,
                      executor, models, samplers, stage_input, dump)

# First character: history up to step 9. Others: predictors at steps 10, 11, 12.
# h=fresh same-budget self-block swaps in L0/H5, s=unprotected sparse, d=SDPA.
ARMS=('sssh','shsh','sshh','shhh','sdsh','ssdh','sddh','dssh','dddh')
SINGLES=tuple(f'only{i:02}' for i in range(1,10))

@torch.inference_mode()
def replay(root,cfg,singles=False):
    sc=cfg['shape_slat_sampler']
    sampler=getattr(samplers,sc['name'])(**sc['args'])
    model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
    torch.manual_seed(42)
    noise,c,n=stage_input(model,'hr',WORK/'results/0_img/sdpa',WORK/'sparse-fixed-fixtures/0_img')
    native=executor.materialize_ragged_2d_layout(noise.coords.device,frames=1,height=1,
             width=len(noise.coords),logical_block=64,enable_anchors=False)
    layout,_=build_layout(noise.coords,native)
    obs=Observe(layout)
    old={m:torch.load(root/(m+'.pt'),map_location='cpu',weights_only=True) for m in ('dd','ss','sh','dh')}
    for v in old.values():
        assert torch.equal(noise.coords.cpu(),v['coords'])
    params=[]
    def capture(model,state,*args,**kw):
        params.append((args,kw))
        return SimpleNamespace(pred_x_prev=state,pred_x_0=state)
    with patch.object(sampler,'sample_once',capture):
        sampler.sample(model,noise,cond=c,neg_cond=n,verbose=False,**sc['params'])
    assert len(params)==12
    details={}
    with ExitStack() as stack:
        obs.attach(model,c,n,stack)
        for name in (SINGLES if singles else ARMS):
            before=len(obs.diags)
            if singles:
                start=int(name[-2:])
                source='ss'
                policies='d'+'s'*(11-start)+'h'
            else:
                start=10
                source=name[0]*2
                policies=name[1:]
            assert start+len(policies)==13
            state=noise.replace(old[source]['state'][start-1].cuda())
            for k,policy in enumerate(policies,start):
                obs.step=k
                obs.mode='sh' if policy=='h' else 'ds'
                for i,b in enumerate(model.blocks):
                    b.self_attn.draft_attention2_options=None if policy=='d' else dict(
                        backend='anemoi',layer=i,sparse_config=SparseConfig(sparsity_ratio=.5),
                        quant_config=QuantConfig(int8_ratio=.75,fp16_ratio=.25))
                args,kw=params[k-1]
                out=sampler.sample_once(model,state,*args,**kw)
                state=out.pred_x_prev
                if singles and start==k==1:
                    assert torch.equal(state.feats.cpu(),old['dd']['state'][1])
                if name in ('sssh','dddh') and k<12:
                    assert torch.equal(state.feats.cpu(),old[name[0]*2]['state'][k])
            feat=out.pred_x_0.feats.float().cpu()
            if name in ('sssh','dddh'):
                assert torch.equal(feat,old[name[0]+'h']['x0'][0])
            assert obs.count[0]==obs.count[1]==obs.scorer.calls
            torch.save((noise.coords.cpu(),feat),root/(name+'.pt'))
            details[name]=dict(mse_to_dd=float((feat-old['dd']['x0'][-1]).square().mean()),
                  swaps={rec['step']:rec['swaps'] for rec in obs.diags[before:] if rec['mode']=='sh'})
            print('REPLAY',name,details[name],flush=True)
    record='single_inputs.json' if singles else 'tail_inputs.json'
    dump(root/'results'/record,dict(controls_match=True,arms=details,fp16_only=obs.count[0]))

@torch.inference_mode()
def decode(root,cfg,singles=False):
    decoder=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_decoder'])).eval().cuda()
    decoder.low_vram=True
    decoder.set_resolution(1024)
    std,mean=[torch.tensor(cfg['shape_slat_normalization'][k],device='cuda') for k in ('std','mean')]
    for name in (SINGLES if singles else ARMS[1:-1]):
        final=root/f'{name}-12.npz'
        if final.is_file():
            continue
        coords,feat=torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)
        mesh=decoder(SparseTensor(coords=coords.cuda(),feats=feat.cuda()*std+mean))[0]
        temp=final.with_suffix('.partial.npz')
        v,f=mesh.vertices.float().cpu().numpy(),mesh.faces.int().cpu().numpy()
        assert len(f) and np.isfinite(v).all()
        np.savez(temp,vertices=v,faces=f)
        temp.replace(final)
        print('MESH',name,len(f),flush=True)
        del mesh

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--singles',action='store_true')
    args=p.parse_args()
    root=args.root
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    record='single_inputs.json' if args.singles else 'tail_inputs.json'
    if not (root/'results'/record).exists():
        replay(root,cfg,args.singles)
    gc.collect()
    torch.cuda.empty_cache()
    decode(root,cfg,args.singles)
