"""Read raw geometry for the same six fixed rays after finite local interventions."""
import contextlib, json, os, sys
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from bench import models
from pixal3d.models.sc_vaes.fdg_vae import SparseUnetVaeDecoder
from pixal3d.modules.sparse import SparseTensor
from trace_decoder import covers, lookup, mesh_rays, world

def dump(file,obj):
    tmp=Path(str(file)+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(file)

def files():
    root=Path('/data/zhouchongtian')
    work=root/'pixal-neighbor-hr-1208'
    return dict(model=root/'pixal3d-4090/models/local-init-20261202/Pixal3D',coords=work/'results/0_img/sdpa',conditions=work/'sparse-fixed-fixtures/0_img',
                tr=root/'pixal-hr-bf16-dit-trace-side-1210/holes.json',rays=root/'pixal-hr-dynamic-subdiv-trace-side-1210/bf16_holes.json',sd=work/'block128-study/sdpa/shape_hr.pt',bf=work/'block128-study/bf16/64_bf16/shape_hr.pt')

class Geometry:
    def __init__(self):
        f=files(); self.f=f
        self.info=json.loads(f['rays'].read_text())
        self.trace=json.loads(f['tr'].read_text())
        self.targets=self.trace['targets']
        cfg=json.loads((f['model']/'pipeline.json').read_text())['args']
        self.net=models.from_pretrained(str(f['model']/cfg['models']['shape_slat_decoder'])).eval().cuda()
        self.net.low_vram=True; self.net.set_resolution(1024)
        self.std,self.mean=(torch.tensor(cfg['shape_slat_normalization'][n],device='cuda') for n in ('std','mean'))
        self.coords,self.sd=torch.load(f['sd'],map_location='cpu',weights_only=True); c,self.bf=torch.load(f['bf'],map_location='cpu',weights_only=True)
        assert torch.equal(self.coords,c)
        self.centers={k:torch.tensor(self.trace['modes']['sdpa'][k]['stages']['64'][0]['parent']) for k in ['head_1','shell_1']}
    def mask(self,rad,keys=('head_1','shell_1')):
        return torch.stack([(self.coords[:,1:]-self.centers[k]).abs().amax(1)<=rad for k in keys]).any(0)
    def test(self,feats):
        x=SparseTensor(coords=self.coords.cuda(),feats=feats.cuda()*self.std+self.mean)
        saved={}; orig=SparseUnetVaeDecoder.forward
        def capture(s,*a,**kw):
            o=orig(s,*a,**kw); saved['f']=o[0]; return o
        with patch.object(SparseUnetVaeDecoder,'forward',capture):
            meshes,subs=self.net(x,return_subs=True)
        h=saved['f']; hits=mesh_rays(meshes[0],self.targets,self.info)
        flat=torch.tensor([t['cells'] for t in self.targets.values()],device='cuda',dtype=x.coords.dtype).reshape(-1,3)
        rs=[64,128,256,512,1024]; grid=[flat//(1024//r) for r in rs]
        aligned=[lookup(o.coords[:,1:],g) for o,g in zip([*subs,h],grid)]
        stages=[]
        for i,r in enumerate(rs[:-1]):
            idx,avail=aligned[i]; off=grid[i+1]-2*grid[i]
            logits=subs[i].feats[idx,off[:,0]+2*off[:,1]+4*off[:,2]]
            assert torch.equal(avail&(logits>0),aligned[i+1][1])
            stages.append([float(z) if a else None for z,a in zip(logits.tolist(),avail.tolist())])
        res={}
        for n,(key,t) in enumerate(self.targets.items()):
            sl=slice(4*n,4*n+4); fi,fp=(v[sl] for v in aligned[-1])
            logit=float(h.feats[fi[0],3+t['axis']]) if bool(fp[0]) else None
            emit=bool(fp.all()) and logit>0
            hit=hits[key]; delta=None if hit is None else 1024*(hit['depth']-t['depth']['sdpa'])
            vox=aligned[0][0][sl].cpu()
            res[key]=dict(gates={str(r):ss[sl] for r,ss in zip(rs[:-1],stages)},final_cells=int(fp.sum()),intersected_logit=logit,
                emitted=emit,quad_covers=bool(emit and covers(world(h,fi,self.net.voxel_margin),F.softplus(h.feats[fi,6]),t,self.info)),
                depth=None if hit is None else hit['depth'],delta_depth_voxels=delta,local_latent_rmse=(feats[vox].float()-self.sd[vox].float()).square().mean(-1).sqrt().tolist())
        return res

@torch.inference_mode()
def patches():
    g=Geometry(); rec={}
    for name,rad,keys in [('bf',-1,()),('r0',0,tuple(g.centers)),('head_r1',1,('head_1',)),('shell_r1',1,('shell_1',)),('r2',2,tuple(g.centers)),('r3',3,tuple(g.centers)),('control',2,tuple(g.centers)),('sd',-1,())]:
        a=g.bf.clone()
        if name=='sd': a=g.sd
        if keys:
            m=g.mask(rad,keys)
            if name=='control':
                dist=torch.stack([(g.coords[:,1:]-p).abs().amax(1) for p in g.centers.values()]).amin(0)
                ids=torch.argsort(dist,descending=True,stable=True)[:int(m.sum())]; m=torch.zeros_like(m); m[ids]=True
            a[m]=g.sd[m]
        rec[name]={'n_patched':int(m.sum()) if keys else 0,'results':g.test(a)}
        print('DECODED',name,[(k,rec[name]['results'][k]['final_cells'],rec[name]['results'][k]['delta_depth_voxels']) for k in g.centers],flush=True)
        dump('latent_patch.json',rec); torch.cuda.empty_cache()

if __name__=='__main__':patches()
