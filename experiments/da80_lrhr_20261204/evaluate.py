import csv
import json
from pathlib import Path
from statistics import mean
import numpy as np
import torch
from tools.evaluate_mesh import evaluate,load_mesh

root=Path(__file__).resolve().parent
rows=[]
for image in ('0_img','1_img','4_img','10_img'):
    ref=root/image/'sdpa'
    for mode in ('sdpa','lr','hr','lrhr'):
        folder=root/image/mode
        assert (folder/'complete').exists()
        row={'image':image,'mode':mode}
        if mode=='sdpa':
            row.update(cd=0.,iou=1.,f1=1.)
        else:
            m=evaluate(load_mesh(ref/'mesh.glb'),load_mesh(folder/'mesh.glb'),100000,128,.01,42)
            row.update(cd=m['cd_mean_unsquared'],iou=m['voxel_iou'],f1=m['surface_f1'])
        events=[json.loads(x) for x in (folder/'profile.jsonl').read_text().splitlines()]
        for stage in ('shape_lr','shape_hr'):
            c,a=torch.load(ref/(stage+'.pt'),map_location='cpu',weights_only=True)
            d,b=torch.load(folder/(stage+'.pt'),map_location='cpu',weights_only=True)
            def keys(x):
                v=np.ascontiguousarray(x.numpy())
                return v.view(np.dtype((np.void,v.shape[1]*v.dtype.itemsize))).ravel()
            _,i,j=np.intersect1d(keys(c),keys(d),return_indices=True)
            assert len(i)>0 and len(c)==len(np.unique(keys(c))) and len(d)==len(np.unique(keys(d)))
            row[stage+'_common_coord_mse']=(a[i]-b[j]).square().mean().item()
            row[stage+'_coord_iou']=len(i)/(len(c)+len(d)-len(i))
            event=next(e for e in events if e.get('stage')==stage and e['kind']=='flow')
            assert event['timings']['self_attention_backend']['calls']==630
            row[stage+'_attention_s']=event['timings']['self_attention_backend']['stream_ms']/1000
            row[stage+'_sampler_s']=next(e['wall_s'] for e in events if e.get('name')==stage+'_sampler')
        rows.append(row)
        (folder/'metrics.json').write_text(json.dumps(row,indent=2))
for mode in ('sdpa','lr','hr','lrhr'):
    subset=[r for r in rows if r['image']!='mean' and r['mode']==mode]
    rows.append({'image':'mean','mode':mode,**{k:mean(r[k] for r in subset) for k in subset[0] if k not in ('image','mode')}})
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('ALL_EVALUATED',flush=True)
