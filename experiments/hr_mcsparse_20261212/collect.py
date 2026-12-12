"""Build numeric exhibits. Every group of results must have exactly the same reference."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

SAMPLES=['0_img','1_img','4_img','10_img']
CASES=['1','2','3','5']
SELF='same_mesh_seed43'
MODES=['bg','mc15','tg','nores15','nosort15','noL0','mc42','refresh10','warm50','warm15','pool15','poolnr15',
       'step50','layer50','cache15','cache50','fixed15','fixed50','mass15','massnr15','equal15']
PAPER={'ours':.177,'pisa':.976,'solattn':1.901}


def read(p):
    return json.loads(p.read_text())


def write(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def csv_out(p,rows):
    fields=list(dict.fromkeys(k for x in rows for k in x))
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def metric(r,surface=None):
    p=r['point_to_point']
    v=p['100000']
    t=(surface or r)['point_to_triangles']
    result={f'cd{int(n)//1000}k':x['cd_mean_unsquared'] for n,x in p.items()}
    result.update(cd_squared=v['cd_mean_squared'],cd_sum=v['cd_sum_unsquared'],
                  f1_local=v['f1_at_1pct_extent'],f1_point_001=v['f1_at_absolute_001'],
                  triangle=t['cd_mean_unsquared'],triangle_squared=t['cd_mean_squared'],
                  f1_tri_001=t['f1_at_absolute_001'],tri_reference_to_pred=t['reference_to_prediction'],
                  tri_pred_to_reference=t['prediction_to_reference'],tri_p99=t['ref_to_pred_p99'])
    if 'tools_evaluate_mesh' in r:
        orig=r['tools_evaluate_mesh']
        assert orig['cd_mean_unsquared']==result['cd100k']
        assert orig['surface_f1']==result['f1_local']
        result.update(iou128=orig['voxel_iou'])
    return result


def means(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]
            if all(k in r and isinstance(r[k],(int,float)) for r in rows)}


def gallery(root):
    rows=[]
    for s in CASES:
        orig,tri=[read(root/d/(s+'.json')) for d in ('gallery','surface')]
        assert orig['case']==tri['case']==s and orig['files']==tri['files']
        assert orig['scorer_sha256']==tri['scorer_sha256']
        for m in [SELF,*PAPER]:
            a,b=orig['methods'][m],tri['methods'][m]
            assert a['point_to_point']['100000']==b['point_to_point']['100000']
            r=metric(a,b)
            assert (m==SELF)==('tools_evaluate_mesh' not in a)
            if m==SELF:
                assert r['triangle']<1.e-12
            rows.append(dict(case=s,method=m,extent=orig['extent'],**r))
    csv_out(root/'gallery.csv',rows)
    return dict(rows=rows,means={m:means([r for r in rows if r['method']==m]) for m in [SELF,*PAPER]},
                paper_table2=PAPER,sha256=orig['scorer_sha256'],gallery_rev=orig['project_page_commit'])


def generate(root, partial):
    old=read(root/'legacy-eval.json')
    oldpair=read(root/'legacy-pair.json')
    assert oldpair['point_to_point']['cd_mean_unsquared']==old['cd_mean_unsquared']
    out=dict(order=SAMPLES,gallery=gallery(root),legacy=oldpair,methods={},images={},probe={},timing={})
    if (root/'cd-invariance.json').exists():
        invariant=read(root/'cd-invariance.json')
        assert invariant['means']['prediction']==out['gallery']['means']['ours']['cd100k']
        assert invariant['legacy']['prediction']==old['cd_mean_unsquared']
        assert invariant['means']['unchanged']==invariant['legacy']['unchanged']==0
        out['invariance']=invariant
    rows=[]
    complete=set(MODES)
    for s in SAMPLES:
        work=root/s
        views={}
        center=extent=None
        for key in ['main','ablation','budget','warm','score','split','frozen','bridge','anchor']:
            f=root/'show'/f'{s}-{key}.json'
            if not f.exists() and partial:
                continue
            x=read(f)
            assert x['sample']==s
            if center is not None:
                assert center==x['center'] and extent==x['extent']
            center,extent=x['center'],x['extent']
            for m,v in x['methods'].items():
                assert m not in views or views[m]==v
                views[m]=v
        metrics={}
        ref=None
        for folder in ['refs','pixal','metrics-ctrl','metrics-warm','metrics-score','metrics-split','metrics-bridge']:
            fp=root/folder/(s+'.json')
            if not fp.exists() and partial:
                continue
            z=read(fp)
            assert z['case']==s and z['reference']=='sdpa'
            if ref:
                assert ref==z['files']['sdpa']['sha256']
            ref=z['files']['sdpa']['sha256']
            assert z['scorer_sha256']==out['gallery']['sha256']
            for m,y in z['methods'].items():
                r=metric(y)
                assert m not in metrics or metrics[m]==r
                metrics[m]=r
        if not partial or (work/'equal15.json').exists():
            arms={m:read(work/(m+'.json')) for m in ('cache15-replay','cache50-replay',
                        'fixed15','fixed50','mass15','massnr15','equal15')}
            assert len({a['dense_sha256'] for a in arms.values()})==1
            for pct in ('15','50'):
                cached=arms['cache'+pct+'-replay']
                assert cached['replay_mse']==0 and cached['mask_sha256']==arms['fixed'+pct]['mask_sha256']
                assert cached['mse']==read(work/('cache'+pct+'.json'))['mse']
            assert len({a['quota_sha256'] for k,a in arms.items() if '15' in k})==1
            assert arms['mass15']['mask_sha256']==arms['massnr15']['mask_sha256']
            assert arms['equal15']['empty']==0
            out.setdefault('anchor_checks',{})[s]={k:{f:a[f] for f in
                   ('dense_sha256','mask_sha256','quota_sha256','uses_correction','empty')} for k,a in arms.items()}
        assert read(work/'dense.json')['mse']==0 and views['sdpa']['total']==0
        out['images'][s]=dict(sdpa_sha256=ref,views=views,metrics=metrics,center=center,extent=extent)
        complete.intersection_update(set(metrics)&set(views))
        for m in MODES:
            if partial and (m not in views or m not in metrics):
                continue
            g=views[m]
            v=read(work/(m+'.json'))
            assert v['sample']==s and v['mode']==m
            ratio=v.get('attention_pair_ratio',v.get('mean_token_fraction'))
            # Count token-level QK and PV only. Exclude pooled scoring, PCA and memory traffic.
            qk=ratio+(1 if m=='tg' else 0)
            pv=ratio
            qk+=v.get('calibration_pair_ratio',0)
            pv+=v.get('calibration_pair_ratio',0)
            if m.startswith('cache'):
                assert v['calibrations']==v['residual_entries']==v['score_calls']==60
                assert v['calls']==v['fp16_calls']==630
            if m.startswith(('fixed','mass','equal')):
                assert v['calibrations']==v['score_calls']==60 and v['calls']==v['fp16_calls']==630
                assert v['residual_entries']==(60 if v['uses_correction'] else 0)
                qk+=v.get('extra_score_calls',0)/630
            if 'counts' in v:
                assert v['calls']==630 and v['fallbacks']==0
                assert v['counts']['full']+v['counts']['full_calibrate']+v['counts']['reuse']==630
                qk+=v['extra_score_calls']/630
                qk+=v['extra_sparse_calls']/630*v['selected_fraction']
                pv+=v['extra_sparse_calls']/630*v['selected_fraction']
                if m=='mc15':
                    assert v['counts']==dict(full=21,full_calibrate=58,reuse=551,corrected=551)
            r=dict(sample=s,method=m,n=v['n'],main_pairs=ratio,attention_qk_pairs=qk,
                attention_pv_pairs=pv,kept_on_sparse=v.get('selected_fraction',ratio),mse=v['mse'],
                empty=v.get('empty'),rate=g['rate'],missing=g['total'],restored=g['base_recovered'],
                still_missing=g['still_missing'],elsewhere=g['elsewhere'],bad_depth=g['bad_depth'],
                worst_cluster=max(g['max_connected']),**metrics[m])
            if 'anchor_summary' in v:
                r.update(v['anchor_summary'])
            if m in ('pool15','poolnr15'):
                r.update(v['calibration'])
                assert read(work/'pool15.json')['masks_sha256']==read(work/'poolnr15.json')['masks_sha256']
            assert r['still_missing']+r['elsewhere']==r['missing']
            rows.append(r)
        if (work/'probe.json').exists():
            d=read(work/'probe.json')
            assert d['replay_mse']==0
            out['probe'][s]=dict(reuse=d['reuse'],by_step=d['by_step'])
        if (work/'timing.json').exists():
            out['timing'][s]=read(work/'timing.json')
    if not partial:
        assert set(MODES)==complete and len(out['probe'])==4 and '0_img' in out['timing']
    for m in MODES:
        if m not in complete:
            continue
        values=[r for r in rows if r['method']==m]
        assert len(values)==4
        summ=means(values)
        for k in ('missing','restored','still_missing','elsewhere','empty'):
            if k in summ:
                summ[k]=sum(t[k] for t in values)
        summ['lower_views_vs_bg']=sum(a<b for q in out['images'].values()
           for a,b in zip(q['views'][m]['rates'],q['views']['bg']['rates']))
        out['methods'][m]=summ
    out['rows']=rows
    out['sdpa_seed_control']=means([x['metrics'][SELF] for x in out['images'].values()])
    if len(out['probe'])==4:
        out['probe_means']=dict(reuse=means([x['reuse'] for x in out['probe'].values()]),
             by_step=[means([x['by_step'][i] for x in out['probe'].values()]) for i in range(12)])
    csv_out(root/'pixal.csv',rows)
    write(root/'summary.json',out)
    for m,t in out['methods'].items():
        print(m,'main %.4f, leak %.5f%% (%d), CD %.7f, surface %.7f' % (
           t['main_pairs'],t['rate']*100,t['missing'],t['cd100k'],t['triangle']))
    return out


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('--partial',action='store_true')
    args=ap.parse_args()
    generate(args.root,args.partial)
