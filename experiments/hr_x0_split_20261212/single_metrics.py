"""Measure one-step substitutions on fixed final-step residual and reference masks."""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import export_mesh_channels as render
from render import cache_render
from evaluate import HOLES, read_cache, count


def analyze(root):
    out = root / 'results'
    cam = json.loads(HOLES.read_text())
    focus = json.loads((out / 'focus.json').read_text())
    x,y = np.asarray(focus['xy']).T
    j = list(render.ANGLES).index(focus['angle'])
    base = read_cache(root,'dd',12)[1]
    mask = np.stack([distance_transform_edt(np.isfinite(z))>5 for z in base])
    residual = mask & ~np.isfinite(read_cache(root,'sh',12)[1])
    common = residual & ~np.isfinite(read_cache(root,'ss',12)[1])
    scope = np.zeros_like(mask)
    scope[j,y,x] = True
    assert np.all(residual[scope]) and np.all(common[scope])
    arms = ['sh']+[f'only{k:02}' for k in range(1,10)]+['sdsh','ssdh']
    data = dict(residual=count(residual), common=count(common), focus=count(scope), rows=[])
    with tempfile.TemporaryDirectory() as tmp:
        engine = render.rasterizer(tmp)
        for i,name in enumerate(arms):
            dest = root / 'cache' / f'{name}-12.npz'
            if not dest.is_file():
                cache_render(root/dest.name,dest,render,engine,np.asarray(cam['center']),cam['extent'])
            dep = read_cache(root,name,12)[1]
            gaps = mask & ~np.isfinite(dep)
            offset = np.full(base.shape,np.inf)
            offset[mask] = np.abs(dep[mask]-base[mask])*1024
            entry = dict(sdpa_step=i, name=name, total=count(gaps),
                rate=float(np.mean([count(g)/count(m) for g,m in zip(gaps,mask)])),
                new=count(gaps & ~residual), whole_near=count(offset<=4))
            for key,region in [('residual',residual),('common',common),('focus',scope)]:
                entry[key]=dict(open=count(gaps & region),
                    near={str(k):count(offset[region]<=k) for k in [1,4,8]})
            data['rows'].append(entry)
            print(name,entry['total'],entry['new'],entry['residual']['near'],
                  entry['common']['near'],entry['focus'],flush=True)
    tail = json.loads((out/'tail_metrics.json').read_text())
    for i in [0,10,11]:
        row = data['rows'][i]
        check = tail['arms'][row['name']]
        assert row['total']==check['n'] and row['residual']['near']['4']==check['residual_near']
    (out/'single_metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print('SINGLES_DONE',flush=True)


if __name__=='__main__':
    analyze(Path(sys.argv[1]))
