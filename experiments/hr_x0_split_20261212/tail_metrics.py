"""Check whether final-step L0/H5 residual gaps respond to changes at 10 and 11."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt
import export_mesh_channels as render
from render import cache_render
from evaluate import HOLES, near_base, read_cache, metrics, count, pair_counts

LABELS = {'dd':'SDPA reference', 'ss':'Pure sparse', 'sh':'Self block at step 12',
          'shsh':'Self at 10, 12', 'sshh':'Self at 11, 12', 'shhh':'Self at 10-12',
          'sdsh':'SDPA at 10', 'ssdh':'SDPA at 11', 'sddh':'SDPA at 10-11',
          'dssh':'SDPA at 1-9', 'dh':'SDPA at 1-11', 'sd':'SDPA at 12'}
def analyze(root):
    out=root/'results'
    cam=json.loads(HOLES.read_text())
    with tempfile.TemporaryDirectory() as tmp:
        engine=render.rasterizer(tmp)
        for m in LABELS:
            dest=root/'cache'/f'{m}-12.npz'
            if not dest.exists():
                cache_render(root/dest.name,dest,render,engine,np.asarray(cam['center']),cam['extent'])
    shape,dep={},{}
    for m in LABELS:
        shape[m],dep[m]=read_cache(root,m,12)
    mask=np.stack([distance_transform_edt(np.isfinite(z))>5 for z in dep['dd']])
    res=mask & ~np.isfinite(dep['sh'])
    common=res & ~np.isfinite(dep['ss'])
    data=dict(both_missing=count(common),all_after_protection=count(res),arms={})
    for m in LABELS:
        a=metrics(m,dep,mask,cam['targets'])
        a['mean']=float(np.mean(a['gaps']))
        a['residual_near']=count(near_base(dep['dd'],dep[m],res))
        a['common_near']=count(near_base(dep['dd'],dep[m],common))
        a['residual_open']=count(~np.isfinite(dep[m][res]))
        a['new']=a['n']-a['residual_open']
        data['arms'][m]=a
        print(m,round(a['mean']*100,5),a['n'],a['residual_near'],a['residual_open'],a['new'],flush=True)
    data['history_1_9_vs_10_11']=pair_counts(dep,res,'dssh','sddh')
    data['history_1_9_vs_10_11_common']=pair_counts(dep,common,'dssh','sddh')
    data['h10_vs_h11']=pair_counts(dep,res,'shsh','sshh')
    data['dense10_vs_dense11']=pair_counts(dep,res,'sdsh','ssdh')
    (out/'tail_metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    for group,cols in [('h5',('dd','ss','sh','shsh','sshh','shhh')),
                       ('history',('dd','sh','dssh','sddh','dh','sd'))]:
        rows=[[Image.fromarray(s) for s in shape[m]] for m in cols]
        render.gallery(rows,[f"{LABELS[m]}    |    Interior gap {data['arms'][m]['mean']:.4%}" for m in cols],
                 out/f'tail-{group}.png',('25 deg','115 deg','215 deg'))
    print('TAIL_METRICS_DONE',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    analyze(p.parse_args().root)
