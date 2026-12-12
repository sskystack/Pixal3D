"""Check artifacts, negative controls, and all key budgets before reporting."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from summarize import aggregate,CORE

root=Path(sys.argv[1])
report=aggregate(root)
quotas=json.loads((root/'quotas.json').read_text())
assert report['order']==['0_img','1_img','4_img','10_img']
evidence={}
for s,d in report['samples'].items():
    assert set(CORE).issubset(d['geo'])
    for m in (*CORE,'full','self','log','e_bg','e_bu','e_tg','e_tu','native','ntt','flog','tbf'):
        assert m in d['flow'] and m in d['geo'],(s,m)
    f=d['flow']
    assert f['e_sdpa']['mse']==0
    if s=='4_img':
        default_layout=f['native']
        fixed=f['nmin']
        assert default_layout['empty']==15 and fixed['k']==default_layout['k']
        assert len(fixed['floor']['added'])==len(fixed['floor']['removed'])==15
        assert 'nmin' in d['geo']
        assert len({tuple(item[:3]) for item in fixed['floor']['added']})==15
        assert sorted(row[1] for row in fixed['floor']['added'])==sorted(row[1] for row in fixed['floor']['removed'])
    assert quotas[s]['total']['zeros']==0
    assert f['full']['mean_token_fraction']==1. and f['full']['missed_self']==0
    assert f['self']['missed_self']==0
    assert len(quotas[s]['last_counts'])==f['bg']['b']
    errors=[]
    for m,a in f.items():
        if m.startswith('e_'): continue
        assert np.isfinite(a['mse'])
        stats=np.load(root/s/f'{m}-stats.npz')['counts']
        assert stats.shape==(630,8)
        assert not stats[:,0].any() and not stats[:,7].any()
        assert int(stats[:,1].sum())==a['empty']
        if m=='nmin':
            original=np.load(root/s/'native-stats.npz')['counts']
            assert np.array_equal(stats[:570],original[:570])
            assert original[570,1]==15 and stats[570,1]==0
        if m in (*CORE,'log','self','native','safe','tsafe','replay','lg','ntt','flog','tbf'):
            assert a['k']==f['bg']['k']
            assert abs(a['mean_token_fraction']-.5)<.001
        if m in ('bg','tg','tu','tt','tt75','tsafe','ntt','tbf'):
            assert [k for k,e in a['checks']]==[0,300,330,420,450,600]
            errors += [e for k,e in a['checks']]
        if m=='replay': assert a['mse']==f['bg']['mse']
    assert max(errors)<.0005
    for m,g in d['geo'].items():
        assert len(g['rates'])==3 and abs(np.mean(g['rates'])-g['rate'])<1e-10
        assert 0<=g['rate']<=g['bad_depth']<=1.
        if m!='sdpa':
            assert g['still_missing']+g['elsewhere']==g['total']
            assert g['still_missing']+g['base_recovered']<=d['geo']['bg']['total']
        strip=root/'show'/f'{s}-{m}.png'
        with Image.open(strip) as im:
            assert im.size==(1260,420)
            im.verify()
    focus=json.loads((root/'show'/f'{s}-detail.json').read_text())
    assert focus['area']==max(d['geo']['bg']['max_connected'])
    assert focus['arms']['bg']['open']==focus['arms']['sdpa']['near']==focus['area']
    assert d['attention']['last0']['bg']['h5_nmiss']==f['bg']['last_h5']
    evidence[s]=dict(sparse_runs=len([k for k in f if not k.startswith('e_')]),
        actual_quota_calls=f['bg']['fp16_calls'],max_score_error=max(errors),
        selected_rows=quotas[s]['total']['n'],num_strips=len(d['geo']),
        reference_matches=True)
for m in ('safe','tsafe','lg','native','bg75','tt75'):
    assert m in report['samples']['0_img']['geo']
assert report['samples']['0_img']['flow']['replay']['mse']==report['samples']['0_img']['flow']['bg']['mse']
assert report==json.loads((root/'summary.json').read_text())
for p in (root/'show').glob('*.png'):
    with Image.open(p) as im:
        im.verify()
html=(root/'compare.html').read_text()
assert html.count('data:image/png;base64,')==sum(e['num_strips']+1 for e in evidence.values())
(root/'validation.json').write_text(json.dumps(evidence,indent=2)+'\n')
print('VALIDATED',evidence)
