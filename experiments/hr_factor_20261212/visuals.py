"""Matched raw Shape Decoder views, quantitative confirmation using the same rays."""
import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import distance_transform_edt,label
import export_mesh_channels as render

LABELS={'sdpa':'SDPA reference','bg':'Pooled BF16 | original global ranking',
        'bu':'Pooled BF16 | uniform per-row budget','tg':'Token mass | original row budgets',
        'tu':'Token mass | uniform per-row budget','tt':'Token mass | global ranking',
        'log':'Pooled log score | global ranking','self':'Pooled BF16 | reserve diagonal first',
        'full':'All blocks, FP16 kernel','lg':'Log score | original budgets','lu':'Log score | uniform budgets',
        'tg_live':'Token mass | current pooled budgets','native':'Original order | pooled BF16',
        'safe':'Same-row diagonal protection','early':'Steps 10-12 SDPA',
        'tsafe':'Token mass | protect diagonal at fixed quotas',
        'ntt':'Original order | token mass | global','tbf':'Token mass cast to BF16 | frozen quotas',
        'flog':'FP32 logits | pooled log score | global','nmin':'Original order | fill 15 empty rows at step 11',
        'tt75':'Token mass | global | 75% kept','bg75':'Pooled BF16 | global | 75% kept',
        'self75':'Pooled BF16 | diagonal | 75% kept'}
HOLES=Path('/data/zhouchongtian/pixal-three-diagonal-1210/holes.json')
FOCUS=Path('/tmp/zhouchongtian-hr-x0-split-1212/results/focus.json')

def load_mesh(path):
    with np.load(path) as d:
        v,f=d['vertices'],d['faces']
    assert np.isfinite(v).all() and len(f) and f.min()>=0 and f.max()<len(v)
    return trimesh.Trimesh(vertices=v*[-1.,1.,-1.],faces=f,process=False)

def compare(root,s,modes,save,engine):
    dst=root/s
    out=root/'show'
    out.mkdir(exist_ok=True)
    cache=dst/'cache'
    cache.mkdir(exist_ok=True)
    ref=load_mesh(dst/'sdpa.npz')
    center,extent=render.framed([ref])
    del ref
    if s=='0_img':
        historical=json.loads(HOLES.read_text())
        center,extent=np.array(historical['center']),historical['extent']
        focus=json.loads(FOCUS.read_text())
        x,y=np.array(focus['xy']).T
        j=list(render.ANGLES).index(focus['angle'])
    data={}
    views=[]
    titles=[]
    for m in modes:
        src=dst/f'{m}.npz'
        file=cache/src.name
        if not file.exists() or file.stat().st_mtime_ns<src.stat().st_mtime_ns:
            mesh=load_mesh(src)
            results=[render.render(mesh,engine,render.camera(az),center,extent) for az in render.ANGLES]
            shape=np.stack([np.asarray(ang['shape']) for ang in results])
            dep=np.stack([ang['depth'] for ang in results])
            tmp=file.with_suffix('.partial.npz')
            np.savez(tmp,shape=shape,depth=dep)
            tmp.replace(file)
            del mesh,results
        else:
            with np.load(file) as d:
                shape,dep=d['shape'],d['depth']
        if m=='sdpa':
            target=dep
            mask=np.stack([distance_transform_edt(np.isfinite(d))>5 for d in target])
        missing=mask&~np.isfinite(dep)
        if m=='bg':
            base=missing
        both=mask&np.isfinite(dep)
        diff=np.full_like(dep,np.inf)
        diff[both]=np.abs(target[both]-dep[both])*1024
        near=diff<=4
        rates=(missing.sum((1,2))/mask.sum((1,2))).tolist()
        big=[]
        for view in missing:
            ix,_=label(view,np.ones((3,3),bool))
            big.append(int(np.bincount(ix.ravel())[1:].max(initial=0)))
        a=dict(total=int(missing.sum()),rates=rates,rate=float(np.mean(rates)),max_connected=big,
               bad_depth=float(np.mean(((~near)&mask).sum((1,2))/mask.sum((1,2)))))
        if m!='sdpa':
            a.update(base_recovered=int(near[base].sum()),still_missing=int(missing[base].sum()),
                     elsewhere=int((missing&~base).sum()))
        if s=='0_img':
            a.update(focus_near=int(near[j,y,x].sum()),focus_miss=int(missing[j,y,x].sum()))
        data[m]=a
        views.append([Image.fromarray(im) for im in shape])
        method=(LABELS.get(m,m) if not m.startswith('e_') else LABELS.get(m[2:],m)+' | last 3 SDPA')
        titles.append(f"{method}     {a['rate']:.4%}")
        Image.fromarray(np.concatenate(list(shape),axis=1)).save(out/f'{s}-{m}.png')
        print(s,m,round(100*a['rate'],5),a['total'],a.get('focus_near'),flush=True)
    render.gallery(views,titles,out/f'{s}-{save}.png',('25 deg','115 deg','215 deg'))
    (out/f'{s}-{save}.json').write_text(json.dumps(dict(sample=s,methods=data,
          center=center.tolist(),extent=float(extent)),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('samples',nargs='+')
    p.add_argument('--modes',nargs='+',default=['sdpa','bg','bu','tg','tu','tt'])
    p.add_argument('--save',default='factor')
    args=p.parse_args()
    assert args.modes[:2]==['sdpa','bg']
    if args.save in LABELS or args.save in args.modes:
        p.error('Choose a gallery name distinct from the single-method image stems')
    with tempfile.TemporaryDirectory() as tmp:
        engine=render.rasterizer(tmp)
        for s in args.samples:
            compare(args.root,s,args.modes,args.save,engine)
