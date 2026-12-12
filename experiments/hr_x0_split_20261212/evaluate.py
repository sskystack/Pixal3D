"""Compare raw x0 meshes at matched times. All geometry numbers are projected rays."""
from pathlib import Path
import argparse
import json
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt, label
import torch
import export_mesh_channels as render
from render import cache_render

ANGLES = (25,115,215)
MODES = ('dd','ss','sd','ds','mix')
HOLES = Path('/data/zhouchongtian/pixal-three-diagonal-1210/holes.json')
PREV = Path('/tmp/zhouchongtian-pixal-hr-x0-1212')
STRUCTURE = np.ones((3,3),bool)

def mse(a,b):
    return float(np.mean(np.square(a.astype('float64')-b)))

def count(a):
    return int(np.count_nonzero(a))

def components(gap):
    ix,n=label(gap,structure=STRUCTURE)
    if n==0:
        return dict(n=0,max_area=0)
    areas=np.bincount(ix.ravel())[1:]
    y,x=np.where(ix==1+areas.argmax())
    return dict(n=int(n),max_area=int(areas.max()),bbox_xyxy=[int(x.min()),int(y.min()),int(x.max()),int(y.max())],
                areas_ge4=count(areas>=4),areas_ge16=count(areas>=16))

def surrounded(depth):
    # Separate internal background islands from open silhouettes in the raw projection.
    labels,_=label(~np.isfinite(depth),structure=STRUCTURE)
    edges=np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]]))
    return (labels>0) & ~np.isin(labels,edges)

def read_cache(root,mode,k):
    with np.load(root/'cache'/f'{mode}-{k:02}.npz') as raw:
        return raw['shape'],raw['depth']

def near_base(ref,other,which):
    diff=(other[which]-ref[which])*1024
    return np.isfinite(diff) & (np.abs(diff)<=4)

def pair_counts(dep,which,arm_history,arm_current):
    saved=near_base(dep['dd'],dep[arm_history],which)
    fixed=near_base(dep['dd'],dep[arm_current],which)
    return dict(n=count(which),history_only=count(saved & ~fixed),current_only=count(fixed & ~saved),
        either=count(fixed & saved),neither=count(~saved & ~fixed))

def metrics(mode,dep,mask,targets):
    z=dep[mode]
    gaps=mask & ~np.isfinite(z)
    interior=[count(a) for a in mask]
    cc=[components(a) for a in gaps]
    islands=[components(g & surrounded(d)) for g,d in zip(gaps,z)]
    hits={}
    for key,item in targets.items():
        x,y=item['pixel']
        v=z[1,y,x]
        ref=dep['dd'][1,y,x]
        hits[key]=dict(hit=bool(np.isfinite(v)),delta=float((v-ref)*1024)
                       if np.isfinite(v) and np.isfinite(ref) else None)
    return dict(gaps=[count(g)/n for g,n in zip(gaps,interior)],counts=[count(g) for g in gaps],
        n=count(gaps),components=cc,islands=islands,rays=sum(not v['hit'] for v in hits.values()),targets=hits)

def head_stats(out):
    scan=np.load(out/'scan.npz')
    tab={}
    for step in range(1,13):
        vals={}
        for branch in ['pos','neg']:
            selected=(scan['steps']==step)&(scan['branches']==branch)
            if not selected.any():
                continue
            assert np.array_equal(scan['layers'][selected],np.arange(30))
            a=scan['squares'][selected]
            err=a[:,:,1]
            rest=err.copy()
            rest[0,5]=0
            ids=np.argsort(-rest.ravel())[:6]
            vals[branch]=dict(h5_share=float(err[0,5]/err.sum()),h5_sse=float(err[0,5]),total_sse=float(err.sum()),
                others_sse=float(rest.sum()),top_other=[[int(i//12),int(i%12),float(rest.ravel()[i]/rest.sum())] for i in ids])
        tab[step]=vals
    return tab

def process(root):
    out=root/'results'
    (out/'panels').mkdir(exist_ok=True)
    camera=json.loads(HOLES.read_text())
    capture=json.loads((out/'capture.json').read_text())
    ss_trace=head_stats(out)
    with tempfile.TemporaryDirectory() as workspace:
        engine=render.rasterizer(workspace)
        for m in ('sh','dh'):
            target=root/'cache'/f'{m}-12.npz'
            if not target.exists():
                cache_render(root/target.name,target,render,engine,np.asarray(camera['center']),camera['extent'])
    obs={m:torch.load(root/f'{m}.pt',map_location='cpu',weights_only=True) for m in (*MODES[:-1],'sh','dh')}
    obs['mix']=torch.load(PREV/'bf16.pt',map_location='cpu',weights_only=True)
    for m,dat in obs.items():
        assert torch.equal(dat['coords'],obs['dd']['coords'])
    assert obs['mix']['time']==capture['times']
    rows=[]
    always=np.ones((3,840,840),bool)
    historic=[]
    for k in range(1,13):
        modes=MODES if k!=12 else (*MODES,'sh','dh')
        shape,dep,x0={},{},{}
        for m in modes:
            shape[m],dep[m]=read_cache(root,m,k)
            x0[m]=obs[m]['x0'][-1 if m in ('dh','sh') else k-1].numpy()
            Image.fromarray(np.concatenate(list(shape[m]),axis=1)).save(out/'panels'/f'{m}-{k:02}.png')
        mask=np.stack([distance_transform_edt(np.isfinite(d))>5 for d in dep['dd']])
        always &= mask
        historic.append(mask & ~np.isfinite(dep['ss']))
        row=dict(step=k,t=capture['times'][k-1][0],interior=[count(a) for a in mask],
                 scan=ss_trace[k],l0h5_missing={d['mode']+'_'+d['branch']:len(d['missing_before'])
                    for d in capture['diags'] if d['step']==k})
        for m in modes:
            row[m]=metrics(m,dep,mask,camera['targets'])
            row[m]['mse']=mse(x0[m],x0['dd'])
            row[m]['gap_mean']=float(np.mean(row[m]['gaps']))
        row['state_mse']=mse(obs['ss']['state'][k-1].numpy(),obs['dd']['state'][k-1].numpy())
        row['predictor_on_sparse_mse']=mse(x0['ss'],x0['sd'])
        row['velocity_on_sparse_mse']=mse(obs['ss']['v'][k-1].numpy(),obs['sd']['v'][k-1].numpy())
        row['cross']=pair_counts(dep,historic[-1],'ds','sd')
        if k==12:
            residual=mask & ~np.isfinite(dep['sh'])
            row['conditional_on_self']=pair_counts(dep,residual,'dh','sd')
            row['conditional_on_self_and_base']=pair_counts(dep,residual & historic[-1],'dh','sd')
            row['new_after_self']=count(residual & ~historic[-1])
            row['coverage_after_self']=count(near_base(dep['dd'],dep['sh'],historic[-1]))
        rows.append(row)
        print(k,'ss,sd,ds,mix',[(row[m]['n'],row[m]['rays']) for m in MODES[1:]], flush=True)
    final=historic[-1]
    tail=final.copy()
    for row,missing in zip(reversed(rows),reversed(historic)):
        tail &= missing
        row['also_missing_at_end']=count(missing & final)
        row['uninterrupted_to_end']=count(tail)
        row['always_inside_n']=count(missing & always)
    record=dict(angles=ANGLES,steps=rows,always_inside=count(always),historical_pixels={
        key:t['pixel'] for key,t in camera['targets'].items()},sample='0_img',seed=42,
        conventions='First letter = state history, second = predictor. d=SDPA, s=sparse FP16, h=s with only current L0/H5 self swaps. mix is old independent low-bit trajectory. Camera 840x840. Gap fraction among SDPA foreground pixels >5 from background, per-view. Islands exclude background connected to frame edges. Components in 8-connectivity. Units for depth: 1/1024. Near is within +/-4. These rays are correlated and not unique 3D holes.')
    (out/'metrics.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(out/'gaps.npz',gaps=np.stack(historic),always_inside=always)
    print('METRICS_DONE',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    process(p.parse_args().root)
