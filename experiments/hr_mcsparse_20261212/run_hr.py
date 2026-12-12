"""Run normal 12-step Pixal3D HR Euler trajectories from matched frozen inputs."""
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from factor import (MODEL, WORK, models, samplers, stage_input, load_ref, attention,
                    dump, decode)
from pixal_mc import POLICIES, install


def sample(model, sc, base, sample_id, modes, backend):
    work=base/sample_id
    work.mkdir(exist_ok=True,parents=True)
    x,c,n=stage_input(model,'hr',WORK/'results'/sample_id/'sdpa',WORK/'sparse-fixed-fixtures'/sample_id)
    coords,ref=load_ref(sample_id,'sdpa')
    assert torch.equal(x.coords.cpu(),coords)
    if (work/'sdpa.pt').exists():
        old=torch.load(work/'sdpa.pt',map_location='cpu',weights_only=True)
        assert torch.equal(coords,old[0]) and torch.equal(ref,old[1])
    else:
        torch.save((coords,ref),work/'sdpa.pt')
    print('CASE',sample_id,len(coords),'model',model.dtype,'seed',42,flush=True)
    for mode in modes:
        if (work/f'{mode}.json').exists() and (work/f'{mode}.pt').exists():
            assert json.loads((work/f'{mode}.json').read_text())['backend']==backend
            continue
        print('BEGIN',sample_id,mode,flush=True)
        sampler=getattr(samplers,sc['name'])(**sc['args'])
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with install(model,sampler,attention,POLICIES[mode],len(coords),backend) as ctrl:
            start=time.perf_counter()
            res=sampler.sample(model,x,cond=c,neg_cond=n,verbose=False,**sc['params'])
            torch.cuda.synchronize()
            wall=time.perf_counter()-start
            info=ctrl.finish()
            info.update(peak_allocated=torch.cuda.max_memory_allocated(),flow_s=wall,
                        sample=sample_id,n=len(coords),mode=mode,device=torch.cuda.get_device_name())
        h=res.samples.feats.float().cpu()
        assert torch.isfinite(h).all() and torch.equal(res.samples.coords.cpu(),coords)
        info.update(mse=float((h-ref).square().mean()),rel_rmse=float((h-ref).norm()/ref.norm()))
        torch.save((coords,h),work/f'{mode}.pt')
        dump(work/f'{mode}.json',info)
        print('RESULT',sample_id,mode,info['counts'],'MSE',info['mse'],'SEC',round(wall,3),
              'PEAK_GB',round(info['peak_allocated']/1e9,2), flush=True)
        del ctrl, res, sampler


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',choices=sorted(POLICIES),default=['mc15'])
    p.add_argument('--backend',choices=['ada','hopper','sm8x'],default='ada')
    p.add_argument('--decode',action='store_true')
    p.add_argument('--only-flow',action='store_true')
    a=p.parse_args()
    torch.set_float32_matmul_precision('highest')
    cfg=json.loads((MODEL/'pipeline.json').read_text())['args']
    if not a.decode:
        model=models.from_pretrained(str(MODEL/cfg['models']['shape_slat_flow_model_1024'])).eval().cuda()
        for s in a.samples:
            sample(model,cfg['shape_slat_sampler'],a.root,s,a.modes,a.backend)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    if not a.only_flow:
        decode(cfg,a.root,a.samples,[m for m in a.modes if m!='dense'])
    print('FINISHED',flush=True)


if __name__=='__main__':
    main()
