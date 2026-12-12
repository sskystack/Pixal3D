"""Aggregate paired image and fixed-QKV diagnostics without pooling unequal sample sizes."""
import argparse
import json
from pathlib import Path
import numpy as np

CORE=('bg','bu','tg','tu','tt')

def aggregate(folder):
    folder=Path(folder)
    summary={}
    for p in sorted(folder.glob('*_img'),key=lambda d:int(d.name.split('_')[0])):
        s=p.name
        if not (p/'audit.npz').is_file(): continue
        audit=np.load(p/'audit.npz')
        assert len(audit['steps'])==168 and audit['values'].shape==(168,5,12,5)
        metrics={}
        v=audit['values'].astype(float)
        for key,ix in [('early',audit['steps']<=9),('late',audit['steps']>=10),('last0',(audit['steps']==12)&(audit['layers']==0))]:
            arr=v[ix]
            metrics[key]={}
            for i,mode in enumerate(CORE):
                m=arr[:,i,:,:]
                val=dict(sse=float(m[:,:,0].sum()),rel_l2=float(np.sqrt(m[:,:,0].sum()/m[:,:,1].sum())),
                         missing_mass=float(m[:,:,2].mean()),missed_self=int(m[:,:,3].sum()),
                         empty_rows=int(m[:,:,4].sum()))
                if key=='last0':
                    val.update(h5_sse=float(m[0,5,0]),h5_nmiss=int(m[0,5,3]),h5_missing_mass=float(m[0,5,2]))
                metrics[key][mode]=val
        flow={f.stem:json.loads(f.read_text()) for f in sorted(p.glob('*.json'))}
        for m,a in flow.items():
            if m.startswith('e_'): continue
            assert a['budget_or_mask_errors']==0 and a['fp16_calls']==630
            assert a['mode']==m and a['sample']==s
            k=round(a['b']**2*(1 if m=='full' else .75 if m.endswith('75') else .5)+1e-8)
            assert a['k']==k
        geo={}
        for f in sorted((folder/'show').glob(f'{s}-*.json')):
            if f.stem.endswith('-detail'): continue
            g=json.loads(f.read_text())
            for k,item in g['methods'].items():
                if k in geo: assert geo[k]==item
                geo[k]=item
        summary[s]=dict(attention=metrics,flow=flow,geo=geo)
    keys=list(summary.keys())
    means={}
    for kind,field in [('flow','mse'),('geo','rate'),('geo','bad_depth')]:
        methods=sorted(set.intersection(*(set(d[kind]) for d in summary.values())))
        means[field]={k:float(np.mean([d[kind][k][field] for d in summary.values()])) for k in methods}
    for period in ['early','late','last0']:
        means[period]={mode:{metric:float(np.mean([d['attention'][period][mode][metric] for d in summary.values()]))
                     for metric in ['rel_l2','missing_mass']} for mode in CORE}
    diffs={}
    for field in ['mse','rate','bad_depth']:
        kind='flow' if field=='mse' else 'geo'
        if not set(CORE)<=set(means[field]): continue
        diffs[field]={}
        for tag,left,right in [('score_at_orig','bg','tg'),('score_at_uniform','bu','tu'),
                               ('uniform_given_pool','bg','bu'),('uniform_given_mass','tg','tu'),
                               ('global_given_mass','tg','tt')]:
            paired=[d[kind][left][field]-d[kind][right][field] for d in summary.values()]
            diffs[field][tag]=dict(paired=paired,mean=float(np.mean(paired)),positive=sum(v>0 for v in paired))
    return dict(order=keys,means=means,reduction=diffs,samples=summary)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    root=ap.parse_args().folder
    report=aggregate(root)
    (root/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['order'])
    for key in ('mse','rate','bad_depth'): print(key,{m:round(x,7) for m,x in report['means'][key].items()})
    for key,d in report['samples'].items():
        print(key,[(m,round(a['rate']*100,4),a['total']) for m,a in d['geo'].items()])
